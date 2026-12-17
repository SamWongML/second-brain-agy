//! Phase 1 Two-Level BLAKE3 Merkle CDC Indexer & Deterministic Link Graph Builder.
//!
//! Architecture (ADR-002 / ADR-003):
//! - **Level-1 File Hash Skip:** O(1) `catalog.get_doc_index_state` check skips unchanged files
//!   with 0 SQLite writes, 0 outbox rows, and 0 re-embeds.
//! - **Document & Structure Intelligence:** `pulldown-cmark` AST chunking (`chunk_markdown_ast`)
//!   with ZERO bisected code fences/tables/callouts, exact `(byte_start, byte_end)` ranges,
//!   PageIndex L1 heading trees, and deterministic contextual breadcrumbs.
//! - **Level-2 Chunk-Level Merkle CDC:** Stable section-scoped `chunk_id`s + `chunk_hash`
//!   diffing inside `CatalogSqliteStore::upsert_document_bundle` enqueues ONLY modified/added
//!   chunks and removed tombstones into standalone non-cascading `lance_outbox`.
//! - **100% Deterministic Links & Claims:** Extracts `[[wikilinks]]`, standard Markdown
//!   `[label](path.md#anchor)` links, frontmatter `supersedes`/`depends_on`/`cites`/
//!   `postmortem_of`/`implements_policy`/`contradicts`, and canonical `wiki/claims/*.md`
//!   plus Git-tracked `wiki/_graph_overrides.yaml` (zero heuristic regex extraction).
//! - **Unbounded Reconciler Drain:** Drains `lance_outbox` into `SearchIndex` with zero
//!   5,000-item cap and refreshes O(log E) ANN synonymy + optional privacy-filtered Git co-change.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use chrono::Utc;
use ignore::WalkBuilder;
use kb_core::taxonomy::{normalize_taxonomy_slug, version_range_bounds};
use kb_core::{
    AuthorityTier, ChunkContext, ChunkerConfig, ClaimTriple, DocStatus, FlatYamlValue,
    GraphOverrides, KbConfig, KbError, KbResult, LocalOnlyPrivacyFence, OutboxOp, OutboxTableKind,
    PrivacyLevel, TrustTier, blake3_hex, canonical_vault_rel_path, chunk_markdown_ast,
    estimate_tokens, is_forbidden_config_or_override_path, normalize_vault_path, parse_frontmatter,
    parse_markdown, resolve_vault_path, split_frontmatter,
};
use kb_models::{
    DeterministicLink, DeterministicLinkKind, PolicyRouter, apply_graph_overrides,
    extract_deterministic_links_with_fields, load_graph_overrides, parse_canonical_claims_markdown,
};
use kb_store::{
    CatalogChunkManifest, CatalogDocument, CatalogDocumentBundle, CatalogHeading, CatalogLink,
    CatalogSqliteStore, EdgeKind, GraphEdgeInput, IndexChunkDoc, LiveGraph, NodeKind, SearchIndex,
    StagedCatalogChunk, mine_git_cochange_edges, should_ignore_path,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::reconciler::{
    ReconcileSummary, StagedClaimPayload, reconcile_outbox_all, run_ann_synonymy_refresh,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexSummary {
    pub docs_indexed: usize,
    #[serde(default)]
    pub docs_skipped_unchanged: usize,
    pub docs_removed: usize,
    pub chunks_unchanged: usize,
    pub chunks_embedded: usize,
    pub triples_embedded: usize,
    pub outbox_stale_skipped: usize,
    pub git_cochange_edges: usize,
    pub synonymy_edges: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SingleFileIndexOutcome {
    Indexed { chunks_unchanged: usize },
    SkippedUnchanged,
    RemovedOrIgnored,
}

/// Exact 1-based line-to-byte offset table for slicing canonical vault Markdown files.
struct RawLineByteIndex {
    /// Byte offset where each 1-based line starts (`starts[0]` = line 1).
    starts: Vec<usize>,
    /// Byte offset immediately after each line's content (excluding trailing `\r\n`).
    ends: Vec<usize>,
    total_len: usize,
}

impl RawLineByteIndex {
    fn new(raw: &str) -> Self {
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut offset = 0usize;
        for seg in raw.split_inclusive('\n') {
            let trimmed_len = seg.trim_end_matches(['\r', '\n']).len();
            starts.push(offset);
            ends.push(offset + trimmed_len);
            offset += seg.len();
        }
        if starts.is_empty() {
            starts.push(0);
            ends.push(raw.len());
        }
        Self {
            starts,
            ends,
            total_len: raw.len(),
        }
    }

    /// Return exact UTF-8 byte range `(byte_start, byte_end)` covering 1-based `line_start..=line_end`.
    fn byte_span(&self, line_start: usize, line_end: usize) -> (usize, usize) {
        let s_idx = line_start
            .saturating_sub(1)
            .min(self.starts.len().saturating_sub(1));
        let e_idx = line_end
            .saturating_sub(1)
            .max(s_idx)
            .min(self.ends.len().saturating_sub(1));
        let b_start = self.starts[s_idx].min(self.total_len);
        let b_end = self.ends[e_idx].min(self.total_len).max(b_start);
        (b_start, b_end)
    }
}

/// Index a single file into `CatalogSqliteStore` (atomic WAL commit + `lance_outbox` enqueue)
/// and apply its lock-free CSR delta to `LiveGraph`.
pub async fn index_single_file(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    router: &PolicyRouter,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
    rel_path: &str,
) -> KbResult<bool> {
    let outcome = index_single_file_with_fence(
        config,
        catalog,
        graph,
        router,
        overrides,
        privacy_fence,
        rel_path,
    )?;
    Ok(matches!(outcome, SingleFileIndexOutcome::Indexed { .. }))
}

pub(crate) fn index_single_file_with_fence(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    router: &PolicyRouter,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
    rel_path: &str,
) -> KbResult<SingleFileIndexOutcome> {
    let norm = normalize_vault_path(rel_path)?;
    let abs = resolve_vault_path(&config.vault_root, &norm)?;
    let canon_rel = canonical_vault_rel_path(&config.vault_root, &abs)?;
    if !abs.exists() || !abs.is_file() {
        let removed = catalog.delete_document_by_path(&norm)?;
        if removed {
            graph.apply_doc_delta(&norm, Vec::new());
        }
        return Ok(SingleFileIndexOutcome::RemovedOrIgnored);
    }

    // Skip internal config, override, and steering files.
    if is_forbidden_config_or_override_path(&norm)
        || is_forbidden_config_or_override_path(&canon_rel)
    {
        return Ok(SingleFileIndexOutcome::RemovedOrIgnored);
    }

    let lower = norm.to_ascii_lowercase();
    let is_markdown =
        lower.ends_with(".md") || lower.ends_with(".markdown") || lower.ends_with(".txt");
    if !is_markdown {
        return Ok(SingleFileIndexOutcome::RemovedOrIgnored);
    }

    let raw = match std::fs::read_to_string(&abs) {
        Ok(s) => s,
        Err(_) => return Ok(SingleFileIndexOutcome::RemovedOrIgnored),
    };
    let content_hash = blake3_hex(raw.as_bytes());
    let doc_id = blake3_hex(norm.as_bytes());

    // Level-1 BLAKE3 Merkle CDC: skip immediately with 0 SQLite writes & 0 outbox rows when
    // `(content_hash, privacy, embedding_space_id)` is unchanged for a non-symlinked file.
    if canon_rel == norm
        && let Some((stored_hash, stored_privacy)) = catalog.get_doc_index_state(&norm)?
        && stored_hash == content_hash
    {
        let current_privacy =
            if privacy_fence.is_local_only(&norm) || privacy_fence.is_local_only(&canon_rel) {
                PrivacyLevel::LocalOnly
            } else if stored_privacy == PrivacyLevel::Standard {
                PrivacyLevel::Standard
            } else {
                match parse_frontmatter(&raw) {
                    Ok((fm, _)) => fm.effective_privacy(),
                    Err(_) => PrivacyLevel::LocalOnly,
                }
            };
        if current_privacy == stored_privacy {
            let expected_space = router.embedder().active_embedding_space_id(current_privacy);
            let existing_chunks = catalog.list_doc_chunks(&doc_id)?;
            let space_matches = existing_chunks.is_empty()
                || existing_chunks
                    .iter()
                    .all(|c| c.embedding_space_id.as_deref() == Some(expected_space.as_str()));
            if space_matches {
                return Ok(SingleFileIndexOutcome::SkippedUnchanged);
            }
        }
    }

    let built = build_markdown_catalog_bundle(
        &doc_id,
        &norm,
        &canon_rel,
        &raw,
        &content_hash,
        router,
        overrides,
        privacy_fence,
    )?;

    let outcome = catalog.upsert_document_bundle(&built.bundle)?;

    // Enqueue canonical claims (when present) into standalone `lance_outbox` (`ClaimsVec`).
    if !built.claims.is_empty() {
        let space = built.embedding_space_id.as_deref();
        for cl in &built.claims {
            let payload = StagedClaimPayload {
                claim_id: cl.claim_key.clone(),
                doc_id: doc_id.clone(),
                rel_path: norm.clone(),
                subject: cl.subject.clone(),
                predicate: cl.predicate.as_str().to_string(),
                object: cl.object.clone(),
                evidence_span: cl.evidence_span.clone(),
                privacy: built.bundle.doc.privacy,
                status: built.bundle.doc.status,
                valid_from_epoch: cl.valid_from_epoch,
                valid_until_epoch: cl.valid_until_epoch,
            };
            let json = serde_json::to_string(&payload)
                .map_err(|e| KbError::Storage(format!("serialize staged claim: {e}")))?;
            catalog.enqueue_outbox_entry(
                OutboxTableKind::ClaimsVec,
                space,
                &cl.claim_key,
                &doc_id,
                OutboxOp::Upsert,
                Some(&cl.claim_key),
                Some(&json),
            )?;
        }
    }

    graph.apply_doc_delta(&norm, built.graph_edges);
    Ok(SingleFileIndexOutcome::Indexed {
        chunks_unchanged: outcome.chunks_unchanged,
    })
}

/// Full vault reindex: scans via `.gitignore`-aware `ignore::WalkBuilder`, applies 2-level
/// BLAKE3 Merkle CDC into `CatalogSqliteStore`, drains `lance_outbox` unconditionally (no 5K cap)
/// into `SearchIndex`, refreshes optional Git co-change & O(log E) ANN synonymy, and rebuilds CSR.
pub async fn reindex_vault<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<IndexSummary> {
    reindex_vault_cancellable(config, catalog, search, graph, router, privacy_fence, None).await
}

/// Cancellable full vault reindex used by background `kb_admin(action="reindex")` jobs.
#[allow(clippy::too_many_arguments)]
pub async fn reindex_vault_cancellable<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
    cancel: Option<&CancellationToken>,
) -> KbResult<IndexSummary> {
    let overrides = load_graph_overrides(&config.graph_overrides_path());
    let discovered_paths = walk_vault_files(&config.vault_root, cancel)?;
    let discovered_set: HashSet<String> = discovered_paths.iter().cloned().collect();

    // 1. Prune documents removed from disk (atomic SQLite delete + durable `lance_outbox` tombstones).
    let mut docs_removed = 0usize;
    for existing in catalog.list_all_documents()? {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(KbError::Internal("reindex cancelled".into()));
        }
        if !discovered_set.contains(&existing.rel_path)
            && catalog.delete_document_by_id(&existing.doc_id)?
        {
            graph.apply_doc_delta(&existing.rel_path, Vec::new());
            docs_removed += 1;
        }
    }

    // 2. Tier 1: Parse & commit modified/new Markdown files with 2-level BLAKE3 Merkle CDC.
    let mut docs_indexed = 0usize;
    let mut docs_skipped_unchanged = 0usize;
    let mut chunks_unchanged = 0usize;
    for rel in &discovered_paths {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(KbError::Internal("reindex cancelled".into()));
        }
        match index_single_file_with_fence(
            config,
            catalog,
            graph,
            router,
            &overrides,
            privacy_fence,
            rel,
        )? {
            SingleFileIndexOutcome::Indexed {
                chunks_unchanged: unchanged,
            } => {
                docs_indexed += 1;
                chunks_unchanged += unchanged;
            }
            SingleFileIndexOutcome::SkippedUnchanged => docs_skipped_unchanged += 1,
            SingleFileIndexOutcome::RemovedOrIgnored => {}
        }
    }

    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(KbError::Internal("reindex cancelled".into()));
    }

    // 3. Tier 2: Unbounded `lance_outbox` drain (FTS + privacy-partitioned Vec + Claims + Deletes).
    let reconcile_res: KbResult<ReconcileSummary> =
        reconcile_outbox_all(config, catalog, search, router, privacy_fence, cancel).await;
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(KbError::Internal("reindex cancelled".into()));
    }

    // 4. Rebuild deterministic CSR cleanly from catalog + optional privacy-filtered Git co-change.
    let git_cochange_edges = rebuild_live_graph_with_extras(
        config,
        catalog,
        graph,
        privacy_fence,
        config.storage.enable_git_cochange,
    )
    .await?;

    // 5. O(log E) ANN k-NN synonymy discovery over embedded claims (replaces v1 O(E^2) scan).
    let synonymy_edges =
        match run_ann_synonymy_refresh(config, catalog, search, graph, router, privacy_fence).await
        {
            Ok(n) => n,
            Err(e) => {
                tracing::warn!(error = %e, "ANN synonymy refresh skipped");
                0
            }
        };
    let _ = graph.compact_now();

    let rec = reconcile_res?;
    Ok(IndexSummary {
        docs_indexed,
        docs_skipped_unchanged,
        docs_removed,
        chunks_unchanged,
        chunks_embedded: rec.vec_upserted,
        triples_embedded: rec.claims_upserted,
        outbox_stale_skipped: rec.stale_skipped,
        git_cochange_edges,
        synonymy_edges,
    })
}

/// Walk the vault using the `ignore` crate while honoring `should_ignore_path` exclusions
/// (`.kb`, `.git`, `.obsidian`, `target`, `node_modules`) and never hiding `secrets/` or `proposed/`.
fn walk_vault_files(
    vault_root: &Path,
    cancel: Option<&CancellationToken>,
) -> KbResult<Vec<String>> {
    let root_for_filter = vault_root.to_path_buf();
    let mut paths = Vec::new();
    let walker = WalkBuilder::new(vault_root)
        .standard_filters(false)
        .follow_links(false)
        .filter_entry(move |e| e.depth() == 0 || !should_ignore_path(&root_for_filter, e.path()))
        .build();

    for entry in walker.filter_map(Result::ok) {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(KbError::Internal("reindex cancelled".into()));
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let Ok(rel_os) = entry.path().strip_prefix(vault_root) else {
            continue;
        };
        if let Ok(rel) = normalize_vault_path(&rel_os.to_string_lossy()) {
            paths.push(rel);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Hydrate the lock-free `ArcSwap<GraphSnapshot>` CSR on daemon boot (<20ms) from SQLite catalog
/// `documents`, `links`, `chunks_manifest`, canonical `wiki/claims/*.md`, and `_graph_overrides.yaml`.
pub fn hydrate_live_graph_from_catalog(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<usize> {
    let edges = collect_catalog_graph_edges(config, catalog, privacy_fence)?;
    let count = edges.len();
    graph.rebuild_from_edges(edges);
    Ok(count)
}

/// Rebuild `LiveGraph` from catalog edges plus optional privacy-filtered Git co-change edges.
pub(crate) async fn rebuild_live_graph_with_extras(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    privacy_fence: &LocalOnlyPrivacyFence,
    include_git_cochange: bool,
) -> KbResult<usize> {
    let mut all_edges = collect_catalog_graph_edges(config, catalog, privacy_fence)?;
    let mut git_count = 0usize;

    if include_git_cochange {
        let excluded_paths: HashSet<String> = catalog
            .list_all_documents()?
            .into_iter()
            .filter(|d| {
                d.privacy == PrivacyLevel::LocalOnly
                    || d.status == DocStatus::Proposed
                    || d.rel_path.to_ascii_lowercase().starts_with("proposed/")
            })
            .map(|d| d.rel_path)
            .collect();
        let vault_root = config.vault_root.clone();
        let fence_owned = privacy_fence.clone();
        let mined = tokio::task::spawn_blocking(move || {
            mine_git_cochange_edges(&vault_root, 300, 15, &fence_owned, |p| {
                !p.to_ascii_lowercase().starts_with("proposed/")
                    && !fence_owned.is_local_only(p)
                    && !excluded_paths.contains(p)
            })
        })
        .await
        .map_err(|e| KbError::Internal(format!("git co-change task failed: {e}")))?;

        git_count = mined.len();
        for ge in mined {
            all_edges.push(GraphEdgeInput {
                src_key: format!("doc:{}", ge.path_a),
                src_kind: NodeKind::Document,
                src_label: ge.path_a.clone(),
                src_path: Some(ge.path_a),
                dst_key: format!("doc:{}", ge.path_b),
                dst_kind: NodeKind::Document,
                dst_label: ge.path_b.clone(),
                dst_path: Some(ge.path_b),
                kind: EdgeKind::GitCochange,
                weight: ge.weight,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("_git_cochange".to_string()),
            });
        }
    }

    graph.rebuild_from_edges(all_edges);
    Ok(git_count)
}

fn collect_catalog_graph_edges(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<Vec<GraphEdgeInput>> {
    let docs = catalog.list_all_documents()?;
    let docs_by_id: HashMap<&str, &CatalogDocument> =
        docs.iter().map(|d| (d.doc_id.as_str(), d)).collect();
    let all_links = catalog.list_all_links()?;
    let overrides = load_graph_overrides(&config.graph_overrides_path());

    let mut edges = Vec::with_capacity(all_links.len() + docs.len() * 3);

    for link in &all_links {
        let Some(src_doc) = docs_by_id.get(link.source_doc_id.as_str()) else {
            continue;
        };
        let kind = EdgeKind::parse(&link.edge_kind);
        edges.push(GraphEdgeInput {
            src_key: format!("doc:{}", src_doc.rel_path),
            src_kind: NodeKind::Document,
            src_label: src_doc.title.clone(),
            src_path: Some(src_doc.rel_path.clone()),
            dst_key: normalize_link_target_to_key(&link.target_key, Some(&src_doc.rel_path)),
            dst_kind: NodeKind::Document,
            dst_label: link.target_key.clone(),
            dst_path: infer_path_from_link_target(&link.target_key, Some(&src_doc.rel_path)),
            kind,
            weight: link.weight,
            valid_from_epoch: link.valid_from_epoch,
            valid_until_epoch: link.valid_until_epoch,
            source_doc_path: Some(src_doc.rel_path.clone()),
        });
    }

    for doc in &docs {
        let doc_key = format!("doc:{}", doc.rel_path);
        let eff_priv = privacy_fence.effective_privacy(&doc.rel_path, doc.privacy);
        let rel_lower = doc.rel_path.to_ascii_lowercase();
        let allow_stem_alias = !rel_lower.starts_with("proposed/")
            && !rel_lower.starts_with("raw/")
            && doc.status != DocStatus::Proposed
            && doc.trust_tier != TrustTier::UntrustedExternal
            && eff_priv != PrivacyLevel::LocalOnly;
        if allow_stem_alias
            && let Some(stem) = Path::new(&doc.rel_path)
                .file_stem()
                .and_then(|s| s.to_str())
        {
            let alias_key = format!("doc:{}", stem.to_ascii_lowercase());
            if alias_key != doc_key {
                edges.push(GraphEdgeInput {
                    src_key: alias_key,
                    src_kind: NodeKind::Document,
                    src_label: stem.to_string(),
                    src_path: Some(doc.rel_path.clone()),
                    dst_key: doc_key.clone(),
                    dst_kind: NodeKind::Document,
                    dst_label: doc.title.clone(),
                    dst_path: Some(doc.rel_path.clone()),
                    kind: EdgeKind::Wikilink,
                    weight: 1.0,
                    valid_from_epoch: doc.valid_from_epoch,
                    valid_until_epoch: doc.valid_until_epoch,
                    source_doc_path: Some(doc.rel_path.clone()),
                });
            }
        }

        for ch in catalog.list_doc_chunks(&doc.doc_id)? {
            edges.push(GraphEdgeInput {
                src_key: doc_key.clone(),
                src_kind: NodeKind::Document,
                src_label: doc.title.clone(),
                src_path: Some(doc.rel_path.clone()),
                dst_key: format!("chunk:{}", ch.chunk_id),
                dst_kind: NodeKind::Chunk,
                dst_label: ch.section_breadcrumb,
                dst_path: Some(doc.rel_path.clone()),
                kind: EdgeKind::DocChunk,
                weight: 1.0,
                valid_from_epoch: doc.valid_from_epoch,
                valid_until_epoch: doc.valid_until_epoch,
                source_doc_path: Some(doc.rel_path.clone()),
            });
        }

        // Canonical `wiki/claims/*.md` + human `_graph_overrides.yaml` claims
        if doc.rel_path.starts_with("wiki/claims/")
            && let Ok(raw) = std::fs::read_to_string(config.vault_root.join(&doc.rel_path))
        {
            let (_, body) = split_frontmatter(&raw);
            let parsed_claims = parse_canonical_claims_markdown(
                &doc.rel_path,
                body,
                doc.valid_from_epoch,
                doc.valid_until_epoch,
            );
            let claims = apply_graph_overrides(parsed_claims, &overrides, &doc.rel_path);
            push_claim_edges(&doc_key, &doc.title, &doc.rel_path, &claims, &mut edges);
        }
    }

    Ok(edges)
}

struct BuiltCatalogBundle {
    bundle: CatalogDocumentBundle,
    claims: Vec<ClaimTriple>,
    graph_edges: Vec<GraphEdgeInput>,
    embedding_space_id: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn build_markdown_catalog_bundle(
    doc_id: &str,
    rel_path: &str,
    canon_rel: &str,
    raw: &str,
    content_hash: &str,
    router: &PolicyRouter,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<BuiltCatalogBundle> {
    let parsed = parse_markdown(raw)?;
    let fm = &parsed.frontmatter;
    let extra_fields = parse_extra_flat_yaml_fields(raw);

    let rel_lower = rel_path.to_ascii_lowercase();
    let canon_lower = canon_rel.to_ascii_lowercase();
    let is_proposed_dir =
        rel_lower.starts_with("proposed/") || canon_lower.starts_with("proposed/");
    let is_raw_dir = rel_lower.starts_with("raw/") || canon_lower.starts_with("raw/");

    let status = if fm.effective_status(rel_path) == DocStatus::Proposed
        || fm.effective_status(canon_rel) == DocStatus::Proposed
    {
        DocStatus::Proposed
    } else {
        fm.effective_status(rel_path)
    };
    let trust_tier = if fm.effective_trust(rel_path) == TrustTier::UntrustedExternal
        || fm.effective_trust(canon_rel) == TrustTier::UntrustedExternal
    {
        TrustTier::UntrustedExternal
    } else {
        TrustTier::TrustedLocal
    };
    let privacy = privacy_fence.effective_privacy(
        canon_rel,
        privacy_fence.effective_privacy(rel_path, fm.effective_privacy()),
    );
    let doc_type = fm.doc_type.clone().unwrap_or_else(|| {
        if is_proposed_dir {
            "proposal".to_string()
        } else if is_raw_dir {
            "source".to_string()
        } else {
            "note".to_string()
        }
    });
    let pinned = fm.is_pinned();
    let authority_tier = if trust_tier == TrustTier::UntrustedExternal {
        AuthorityTier::ExternalDoc
    } else if let Some(FlatYamlValue::String(raw_tier)) = extra_fields.get("authority_tier") {
        if raw_tier.trim().is_empty() {
            AuthorityTier::infer(&doc_type, trust_tier, pinned)
        } else {
            AuthorityTier::parse(raw_tier)
        }
    } else {
        AuthorityTier::infer(&doc_type, trust_tier, pinned)
    };

    let title = fm.title.clone().unwrap_or_else(|| {
        parsed
            .headings
            .first()
            .map(|h| h.title.clone())
            .unwrap_or_else(|| {
                Path::new(rel_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(rel_path)
                    .to_string()
            })
    });

    let valid_from = fm.valid_from_epoch();
    let valid_until = fm.valid_until_epoch();
    let version_bounds = fm
        .version_range
        .as_deref()
        .and_then(|raw_vr| version_range_bounds(raw_vr).ok());
    let now = Utc::now().timestamp();

    let superseded_by = extra_fields.get("superseded_by").and_then(|v| match v {
        FlatYamlValue::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        FlatYamlValue::List(items) => items.first().cloned(),
        _ => None,
    });
    let applies_to = extra_fields
        .get("applies_to")
        .map(|v| match v {
            FlatYamlValue::String(s) => vec![s.clone()],
            FlatYamlValue::List(items) => items.clone(),
            FlatYamlValue::Bool(_) => Vec::new(),
        })
        .unwrap_or_default();

    let domain = fm.domain.as_deref().and_then(normalize_taxonomy_slug);
    let scope = fm.scope.as_deref().and_then(normalize_taxonomy_slug);
    let library = fm.library.as_deref().and_then(normalize_taxonomy_slug);

    // 1. Build PageIndex L1 headings tree with exact byte/line ranges.
    let raw_line_idx = RawLineByteIndex::new(raw);
    let mut headings: Vec<CatalogHeading> = Vec::with_capacity(parsed.headings.len());
    let mut heading_by_path: HashMap<String, String> = HashMap::new();
    let mut used_section_ids: HashMap<String, usize> = HashMap::new();
    let mut parent_stack: Vec<(u8, String)> = Vec::new();

    for h in &parsed.headings {
        while let Some((lvl, _)) = parent_stack.last() {
            if *lvl >= h.level {
                parent_stack.pop();
            } else {
                break;
            }
        }
        let parent_section_id = parent_stack.last().map(|(_, id)| id.clone());
        let base_slug = slugify_section(&h.disambiguated_path);
        let occ = used_section_ids.entry(base_slug.clone()).or_insert(0);
        *occ += 1;
        let section_id = if *occ == 1 {
            format!("{doc_id}#{base_slug}")
        } else {
            format!("{doc_id}#{base_slug}-{occ}")
        };
        let (byte_start, byte_end) = raw_line_idx.byte_span(h.line_start, h.line_end);
        heading_by_path
            .entry(h.disambiguated_path.clone())
            .or_insert_with(|| section_id.clone());
        parent_stack.push((h.level, section_id.clone()));

        headings.push(CatalogHeading {
            section_id,
            doc_id: doc_id.to_string(),
            parent_section_id,
            level: h.level,
            title: h.title.clone(),
            breadcrumb: h.disambiguated_path.clone(),
            line_start: h.line_start,
            line_end: h.line_end,
            byte_start,
            byte_end,
            token_count: h.token_estimate,
        });
    }

    // 2. AST-aware `pulldown-cmark` Markdown chunking (ZERO bisected code fences/tables/callouts).
    let chunk_ctx = ChunkContext {
        title: &title,
        doc_type: &doc_type,
        status: status.as_str(),
        domain: domain.as_deref(),
        library: library.as_deref(),
        scope: scope.as_deref(),
        tags: &fm.tags,
    };
    let md_chunks = chunk_markdown_ast(
        &parsed.body,
        parsed.body_start_line,
        &chunk_ctx,
        &ChunkerConfig::default(),
    );

    let target_space = router.embedder().active_embedding_space_id(privacy);
    let mut section_local_counts: HashMap<String, usize> = HashMap::new();
    let mut staged_chunks: Vec<StagedCatalogChunk> = Vec::with_capacity(md_chunks.len());
    let mut merkle_hasher = kb_core::Blake3Hasher::new();

    for (global_idx, mc) in md_chunks.into_iter().enumerate() {
        let is_pinned_callout = mc.is_pinned_callout
            || parsed
                .pin_callouts
                .iter()
                .any(|p| p.line_start <= mc.line_end && p.line_end >= mc.line_start);
        let parent_heading_id = heading_by_path.get(&mc.section_path).cloned().or_else(|| {
            headings
                .iter()
                .rev()
                .find(|h| h.line_start <= mc.line_start && mc.line_end <= h.line_end)
                .map(|h| h.section_id.clone())
        });
        let sec_key = parent_heading_id
            .as_deref()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("{doc_id}#{}", slugify_section(&mc.section_path)));
        let local_idx = {
            let entry = section_local_counts.entry(sec_key.clone()).or_insert(0);
            let cur = *entry;
            *entry += 1;
            cur
        };
        let chunk_id = format!("{sec_key}#c{local_idx}");
        let (byte_start, byte_end) = raw_line_idx.byte_span(mc.line_start, mc.line_end);

        merkle_hasher.update(chunk_id.as_bytes());
        merkle_hasher.update(b":");
        merkle_hasher.update(mc.chunk_hash.as_bytes());
        merkle_hasher.update(b"\n");

        let manifest = CatalogChunkManifest {
            chunk_id: chunk_id.clone(),
            doc_id: doc_id.to_string(),
            parent_heading_id: parent_heading_id.clone(),
            chunk_idx: global_idx,
            section_breadcrumb: mc.section_path.clone(),
            line_start: mc.line_start,
            line_end: mc.line_end,
            byte_start,
            byte_end,
            token_count: mc.token_count,
            is_atomic_block: mc.is_atomic_block,
            is_pinned_callout,
            chunk_hash: mc.chunk_hash.clone(),
            embedding_space_id: Some(target_space.clone()),
            updated_at: now,
        };

        let staged_doc = IndexChunkDoc {
            chunk_id,
            doc_id: doc_id.to_string(),
            rel_path: rel_path.to_string(),
            section_id: parent_heading_id.unwrap_or(sec_key),
            chunk_hash: mc.chunk_hash,
            title_headings_tags: mc.title_headings_tags,
            ident_tokens: mc.ident_tokens,
            body: mc.searchable_text,
            privacy,
            status,
            trust_tier,
            doc_type: doc_type.clone(),
            authority_tier,
            domain: domain.clone(),
            scope: scope.clone(),
            library: library.clone(),
            version_range: fm.version_range.clone(),
            version_min_num: version_bounds.map(|b| b.version_min_num),
            version_max_num: version_bounds.map(|b| b.version_max_num),
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            is_pinned_callout,
        };

        staged_chunks.push(StagedCatalogChunk {
            manifest,
            staged_doc: Some(staged_doc),
        });
    }

    let chunk_merkle_root = merkle_hasher.finalize_hex();

    let catalog_doc = CatalogDocument {
        doc_id: doc_id.to_string(),
        rel_path: rel_path.to_string(),
        title: title.clone(),
        doc_type: doc_type.clone(),
        authority_tier,
        status,
        superseded_by,
        trust_tier,
        privacy,
        pinned,
        domain,
        scope,
        library,
        version_range: fm.version_range.clone(),
        version_min_num: version_bounds.map(|b| b.version_min_num),
        version_max_num: version_bounds.map(|b| b.version_max_num),
        tags: fm.tags.clone(),
        applies_to,
        supersedes: fm.supersedes.clone(),
        source_url: fm.source_url.clone(),
        valid_from_epoch: valid_from,
        valid_until_epoch: valid_until,
        ingested_at_epoch: now,
        content_hash: content_hash.to_string(),
        chunk_merkle_root,
        token_count: estimate_tokens(&parsed.body),
        l0_abstract: parsed.l0_abstract,
        updated_at: now,
    };

    // 3. Deterministic structural links (`[[wikilinks]]`, `[label](path.md)`, frontmatter edges)
    let det_links: Vec<DeterministicLink> = extract_deterministic_links_with_fields(
        rel_path,
        fm,
        (!extra_fields.is_empty()).then_some(&extra_fields),
        &parsed.body,
    );

    let mut catalog_links: Vec<CatalogLink> = Vec::with_capacity(det_links.len());
    let mut graph_edges: Vec<GraphEdgeInput> =
        Vec::with_capacity(det_links.len() + staged_chunks.len() + 2);
    let doc_key = format!("doc:{rel_path}");

    for dl in &det_links {
        let edge_kind = deterministic_kind_to_edge_kind(dl.kind);
        let link_id = blake3_hex(
            format!(
                "{}|{}|{}|{}",
                doc_id,
                edge_kind.as_str(),
                dl.target_key,
                dl.anchor.as_deref().unwrap_or("")
            )
            .as_bytes(),
        );
        catalog_links.push(CatalogLink {
            link_id,
            source_doc_id: doc_id.to_string(),
            target_key: dl.target_key.clone(),
            edge_kind: edge_kind.as_str().to_string(),
            weight: 1.0,
            evidence_span: dl.anchor.clone(),
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            source_privacy: privacy,
            created_at: now,
        });
        graph_edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: normalize_link_target_to_key(&dl.target_key, Some(rel_path)),
            dst_kind: NodeKind::Document,
            dst_label: dl.target_key.clone(),
            dst_path: infer_path_from_link_target(&dl.target_key, Some(rel_path)),
            kind: edge_kind,
            weight: 1.0,
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    // Bare stem alias `doc:<stem> -> doc:<rel_path>` scoped strictly to canonical trusted non-private docs.
    let allow_stem_alias = !is_proposed_dir
        && !is_raw_dir
        && status != DocStatus::Proposed
        && trust_tier != TrustTier::UntrustedExternal
        && privacy != PrivacyLevel::LocalOnly;
    if allow_stem_alias && let Some(stem) = Path::new(rel_path).file_stem().and_then(|s| s.to_str())
    {
        let alias_key = format!("doc:{}", stem.to_ascii_lowercase());
        if alias_key != doc_key {
            graph_edges.push(GraphEdgeInput {
                src_key: alias_key,
                src_kind: NodeKind::Document,
                src_label: stem.to_string(),
                src_path: Some(rel_path.to_string()),
                dst_key: doc_key.clone(),
                dst_kind: NodeKind::Document,
                dst_label: title.clone(),
                dst_path: Some(rel_path.to_string()),
                kind: EdgeKind::Wikilink,
                weight: 1.0,
                valid_from_epoch: valid_from,
                valid_until_epoch: valid_until,
                source_doc_path: Some(rel_path.to_string()),
            });
        }
    }

    // Document -> Chunk edges for sparse push-PPR propagation.
    for ch in &staged_chunks {
        graph_edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: format!("chunk:{}", ch.manifest.chunk_id),
            dst_kind: NodeKind::Chunk,
            dst_label: ch.manifest.section_breadcrumb.clone(),
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::DocChunk,
            weight: 1.0,
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    // 4. Canonical `wiki/claims/*.md` + `_graph_overrides.yaml` (100% deterministic)
    let raw_claims = if rel_path.starts_with("wiki/claims/") {
        parse_canonical_claims_markdown(rel_path, &parsed.body, valid_from, valid_until)
    } else {
        Vec::new()
    };
    let claims = apply_graph_overrides(raw_claims, overrides, rel_path);
    push_claim_edges(&doc_key, &title, rel_path, &claims, &mut graph_edges);

    Ok(BuiltCatalogBundle {
        bundle: CatalogDocumentBundle {
            doc: catalog_doc,
            chunks: staged_chunks,
            headings,
            links: catalog_links,
            embedding_space_id: Some(target_space.clone()),
        },
        claims,
        graph_edges,
        embedding_space_id: Some(target_space),
    })
}

fn push_claim_edges(
    doc_key: &str,
    title: &str,
    rel_path: &str,
    claims: &[ClaimTriple],
    edges: &mut Vec<GraphEdgeInput>,
) {
    for cl in claims {
        let w = if cl.canonical {
            1.0
        } else {
            (0.55 * cl.confidence).clamp(0.1, 0.95)
        };
        let claim_node_key = format!("claim:{}", cl.claim_key);
        let subj_key = format!("ent:{}", cl.subject.to_ascii_lowercase());
        let obj_key = format!("ent:{}", cl.object.to_ascii_lowercase());
        let claim_label = format!("{} {} {}", cl.subject, cl.predicate.as_str(), cl.object);

        edges.push(GraphEdgeInput {
            src_key: subj_key,
            src_kind: NodeKind::Entity,
            src_label: cl.subject.clone(),
            src_path: None,
            dst_key: claim_node_key.clone(),
            dst_kind: NodeKind::BipartiteClaim,
            dst_label: claim_label.clone(),
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::ClaimRole,
            weight: w,
            valid_from_epoch: cl.valid_from_epoch,
            valid_until_epoch: cl.valid_until_epoch,
            source_doc_path: Some(rel_path.to_string()),
        });
        edges.push(GraphEdgeInput {
            src_key: claim_node_key.clone(),
            src_kind: NodeKind::BipartiteClaim,
            src_label: claim_label.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: obj_key,
            dst_kind: NodeKind::Entity,
            dst_label: cl.object.clone(),
            dst_path: None,
            kind: EdgeKind::ExtractedClaim,
            weight: w,
            valid_from_epoch: cl.valid_from_epoch,
            valid_until_epoch: cl.valid_until_epoch,
            source_doc_path: Some(rel_path.to_string()),
        });
        edges.push(GraphEdgeInput {
            src_key: doc_key.to_string(),
            src_kind: NodeKind::Document,
            src_label: title.to_string(),
            src_path: Some(rel_path.to_string()),
            dst_key: claim_node_key,
            dst_kind: NodeKind::BipartiteClaim,
            dst_label: claim_label,
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::ClaimEvidence,
            weight: w,
            valid_from_epoch: cl.valid_from_epoch,
            valid_until_epoch: cl.valid_until_epoch,
            source_doc_path: Some(rel_path.to_string()),
        });
    }
}

fn deterministic_kind_to_edge_kind(kind: DeterministicLinkKind) -> EdgeKind {
    match kind {
        DeterministicLinkKind::Wikilink => EdgeKind::Wikilink,
        DeterministicLinkKind::MarkdownLink => EdgeKind::MarkdownLink,
        DeterministicLinkKind::Supersedes => EdgeKind::Supersedes,
        DeterministicLinkKind::DependsOn => EdgeKind::DependsOn,
        DeterministicLinkKind::Cites => EdgeKind::Cites,
        DeterministicLinkKind::PostmortemOf => EdgeKind::PostmortemOf,
        DeterministicLinkKind::ImplementsPolicy => EdgeKind::ImplementsPolicy,
        DeterministicLinkKind::Contradicts => EdgeKind::Contradicts,
    }
}

/// Extract optional extended flat YAML frontmatter fields (`cites`, `postmortem_of`,
/// `implements_policy`, `contradicts`, `superseded_by`, `applies_to`) without external YAML crates.
fn parse_extra_flat_yaml_fields(raw: &str) -> BTreeMap<String, FlatYamlValue> {
    let mut out = BTreeMap::new();
    let (Some(yaml), _) = split_frontmatter(raw) else {
        return out;
    };

    let mut current_list_key: Option<String> = None;
    let mut current_list: Vec<String> = Vec::new();

    let flush_list = |key: &mut Option<String>,
                      items: &mut Vec<String>,
                      map: &mut BTreeMap<String, FlatYamlValue>| {
        if let Some(k) = key.take() {
            map.insert(k, FlatYamlValue::List(std::mem::take(items)));
        }
    };

    for line in yaml.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if (line.starts_with(' ') || line.starts_with('\t'))
            && let Some(item) = trimmed.strip_prefix('-')
            && current_list_key.is_some()
        {
            let cleaned = unquote_yaml_scalar(item.trim());
            if !cleaned.is_empty() {
                current_list.push(cleaned);
            }
            continue;
        }
        flush_list(&mut current_list_key, &mut current_list, &mut out);
        if let Some((k_raw, v_raw)) = line.split_once(':') {
            let key = k_raw.trim().to_ascii_lowercase();
            if !matches!(
                key.as_str(),
                "authority_tier"
                    | "superseded_by"
                    | "cites"
                    | "postmortem_of"
                    | "implements_policy"
                    | "contradicts"
                    | "applies_to"
            ) {
                continue;
            }
            let val = v_raw.trim();
            if val.is_empty() {
                current_list_key = Some(key);
            } else if val.starts_with('[') && val.ends_with(']') {
                let inner = &val[1..val.len() - 1];
                let items: Vec<String> = inner
                    .split(',')
                    .map(|s| unquote_yaml_scalar(s.trim()))
                    .filter(|s| !s.is_empty())
                    .collect();
                out.insert(key, FlatYamlValue::List(items));
            } else {
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty() {
                    out.insert(key, FlatYamlValue::String(cleaned));
                }
            }
        }
    }
    flush_list(&mut current_list_key, &mut current_list, &mut out);
    out
}

fn unquote_yaml_scalar(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].trim().to_string()
    } else {
        t.to_string()
    }
}

pub(crate) fn slugify_section(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut last_dash = true;
    for ch in raw.chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() {
            slug.push(lc);
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "root".to_string()
    } else {
        slug
    }
}

fn has_recognized_file_extension(path: &str) -> bool {
    let Some(ext) = Path::new(path).extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "md" | "markdown" | "txt" | "json" | "yaml" | "yml" | "toml" | "html" | "pdf" | "csv"
    )
}

fn resolve_relative_target(target: &str, source_rel: Option<&str>) -> String {
    let trimmed = target.trim().replace('\\', "/");
    if let Some(src) = source_rel
        && (trimmed.starts_with("./") || trimmed.starts_with("../"))
    {
        let mut owned_parts: Vec<String> = Path::new(src)
            .parent()
            .map(|p| {
                p.components()
                    .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        for seg in trimmed.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    owned_parts.pop();
                }
                other => owned_parts.push(other.to_string()),
            }
        }
        return owned_parts.join("/");
    }
    trimmed.trim_start_matches("./").to_string()
}

pub(crate) fn normalize_link_target_to_key(target: &str, source_rel: Option<&str>) -> String {
    let resolved = resolve_relative_target(target, source_rel);
    if resolved.contains('/') {
        if has_recognized_file_extension(&resolved) {
            format!("doc:{resolved}")
        } else {
            format!("doc:{resolved}.md")
        }
    } else {
        let lower = resolved.to_ascii_lowercase();
        let stem = lower
            .strip_suffix(".markdown")
            .or_else(|| lower.strip_suffix(".md"))
            .unwrap_or(&lower);
        format!("doc:{stem}")
    }
}

pub(crate) fn infer_path_from_link_target(
    target: &str,
    source_rel: Option<&str>,
) -> Option<String> {
    let resolved = resolve_relative_target(target, source_rel);
    if resolved.contains('/') {
        if has_recognized_file_extension(&resolved) {
            Some(resolved)
        } else {
            Some(format!("{resolved}.md"))
        }
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_normalization_handles_wikilinks_and_relative_markdown_paths() {
        assert_eq!(
            normalize_link_target_to_key("wiki/adr-001", None),
            "doc:wiki/adr-001.md"
        );
        assert_eq!(
            infer_path_from_link_target("wiki/adr-001", None),
            Some("wiki/adr-001.md".to_string())
        );
        assert_eq!(
            normalize_link_target_to_key("./specs/ppr.md", Some("wiki/adr-001.md")),
            "doc:wiki/specs/ppr.md"
        );
        assert_eq!(
            normalize_link_target_to_key("../shared/policy.md", Some("wiki/sub/adr.md")),
            "doc:wiki/shared/policy.md"
        );
        assert_eq!(
            normalize_link_target_to_key("NoteName", None),
            "doc:notename"
        );
        assert_eq!(infer_path_from_link_target("NoteName", None), None);
    }

    #[test]
    fn raw_line_byte_index_slices_exact_utf8_boundaries() {
        let raw = "---\ntitle: Test\n---\n# Heading\nLine five.\nLine six.\n";
        let idx = RawLineByteIndex::new(raw);
        let (s, e) = idx.byte_span(4, 5);
        assert_eq!(&raw[s..e], "# Heading\nLine five.");
    }

    #[test]
    fn extra_frontmatter_parses_authority_tier_override() {
        let raw = "---\ntitle: Custom Standard Note\ntype: note\nauthority_tier: canonical_standard\nsuperseded_by: wiki/adr-2.md\n---\n# Body\nHello.\n";
        let fields = parse_extra_flat_yaml_fields(raw);
        assert_eq!(
            fields.get("authority_tier"),
            Some(&FlatYamlValue::String("canonical_standard".to_string()))
        );
        assert_eq!(
            fields.get("superseded_by"),
            Some(&FlatYamlValue::String("wiki/adr-2.md".to_string()))
        );
    }
}
