//! Two-tier vault indexer:
//! - Tier 1 (<150 ms): AST-aware `pulldown-cmark` Markdown chunking + 2-level BLAKE3 Merkle CDC
//!   + FTS5 + deterministic CSR edges + `_graph_overrides.yaml`
//! - Tier 2 (batched): `EmbeddingGemma 2` `vec_chunks` + `vec_triples` + selective prose extraction
//!   + optional `GIT_OPTIONAL_LOCKS=0` Git co-change + offline entity synonymy (`cos >= 0.85`).

use std::collections::HashSet;
use std::path::Path;

use chrono::Utc;
use kb_core::{
    ChunkContext, ChunkRecord, ChunkerConfig, ClaimTriple, CorpusKind, DocStatus, DocumentRecord,
    GraphOverrides, KbConfig, KbResult, LocalOnlyPrivacyFence, PrivacyLevel, TrustTier, blake3_hex,
    canonical_vault_rel_path, chunk_markdown_ast, estimate_tokens,
    is_forbidden_config_or_override_path, normalize_vault_path, parse_frontmatter, parse_markdown,
    resolve_vault_path,
};
use kb_models::{
    EmbedOutcome, EmbedTask, EmbedderBackend, SelectiveExtractor, apply_graph_overrides,
    load_graph_overrides, parse_canonical_claims_markdown, qualifies_for_selective_extraction,
};
use kb_store::{
    DocumentBundle, EdgeKind, GraphEdgeInput, LiveGraph, NodeKind, RetrievalStore,
    SqliteRetrievalStore, mine_git_cochange_edges, should_ignore_path,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexSummary {
    pub docs_indexed: usize,
    #[serde(default)]
    pub docs_skipped_unchanged: usize,
    pub docs_removed: usize,
    pub chunks_embedded: usize,
    pub triples_embedded: usize,
    pub git_cochange_edges: usize,
    pub synonymy_edges: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleFileIndexOutcome {
    Indexed,
    SkippedUnchanged,
    RemovedOrIgnored,
}

/// Index a single file (Tier 1 lexical/AST/graph commit + lock-free DeltaOverlay swap).
pub async fn index_single_file(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    extractor: &SelectiveExtractor,
    overrides: &GraphOverrides,
    rel_path: &str,
    is_bulk_batch: bool,
) -> KbResult<bool> {
    let fence =
        LocalOnlyPrivacyFence::load_for_vault(&config.vault_root, &config.local_only_ignore_path());
    let outcome = index_single_file_with_fence(
        config,
        store,
        graph,
        extractor,
        overrides,
        &fence,
        rel_path,
        is_bulk_batch,
    )
    .await?;
    Ok(matches!(outcome, SingleFileIndexOutcome::Indexed))
}

#[allow(clippy::too_many_arguments)]
async fn index_single_file_with_fence(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    extractor: &SelectiveExtractor,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
    rel_path: &str,
    is_bulk_batch: bool,
) -> KbResult<SingleFileIndexOutcome> {
    let norm = normalize_vault_path(rel_path)?;
    let abs = resolve_vault_path(&config.vault_root, &norm)?;
    let canon_rel = canonical_vault_rel_path(&config.vault_root, &abs)?;
    if !abs.exists() || !abs.is_file() {
        let removed = store.delete_document(&norm)?;
        if removed {
            graph.apply_doc_delta(&norm, Vec::new());
        }
        return Ok(SingleFileIndexOutcome::RemovedOrIgnored);
    }

    // Skip non-text/binary/internal config, override, and steering files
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

    // Level 1 BLAKE3 Merkle CDC: skip immediately with 0 SQLite writes & 0 re-embeds when
    // `(content_hash, privacy)` is unchanged for a non-symlinked vault file.
    if canon_rel == norm
        && let Some((stored_hash, stored_privacy)) = store.get_doc_index_state(&norm)?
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
            return Ok(SingleFileIndexOutcome::SkippedUnchanged);
        }
    }

    let bundle = build_markdown_bundle(
        &doc_id,
        &norm,
        &canon_rel,
        &raw,
        &content_hash,
        extractor,
        overrides,
        privacy_fence,
        is_bulk_batch,
    )
    .await?;

    store.upsert_document_bundle(&bundle)?;
    graph.apply_doc_delta(&norm, bundle.edges);
    Ok(SingleFileIndexOutcome::Indexed)
}

/// Full vault reindex (`rm .kb/index.db && kb reindex` loses zero human data or overrides).
pub async fn reindex_vault(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    embedder: &EmbedderBackend,
    extractor: &SelectiveExtractor,
) -> KbResult<IndexSummary> {
    reindex_vault_cancellable(config, store, graph, embedder, extractor, None).await
}

/// Cancellable full vault reindex used by background `kb_admin(action="reindex")` jobs.
pub async fn reindex_vault_cancellable(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    embedder: &EmbedderBackend,
    extractor: &SelectiveExtractor,
    cancel: Option<&CancellationToken>,
) -> KbResult<IndexSummary> {
    let overrides = load_graph_overrides(&config.graph_overrides_path());
    let privacy_fence =
        LocalOnlyPrivacyFence::load_for_vault(&config.vault_root, &config.local_only_ignore_path());
    let mut discovered_paths: Vec<String> = Vec::new();

    for entry in WalkDir::new(&config.vault_root)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !should_ignore_path(&config.vault_root, e.path()))
        .filter_map(Result::ok)
    {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("reindex cancelled".into()));
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(rel_os) = entry.path().strip_prefix(&config.vault_root) else {
            continue;
        };
        if let Ok(rel) = normalize_vault_path(&rel_os.to_string_lossy()) {
            discovered_paths.push(rel);
        }
    }

    let is_bulk_batch = discovered_paths.len() > 20;
    let discovered_set: HashSet<String> = discovered_paths.iter().cloned().collect();

    // Prune documents removed from disk
    let mut docs_removed = 0usize;
    for existing in store.list_all_documents()? {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("reindex cancelled".into()));
        }
        if !discovered_set.contains(&existing.rel_path)
            && store.delete_document(&existing.rel_path)?
        {
            docs_removed += 1;
        }
    }

    // Tier 1: Parse & commit modified/new Markdown files (Level 1 BLAKE3 Merkle CDC skips unchanged)
    let mut docs_indexed = 0usize;
    let mut docs_skipped_unchanged = 0usize;
    for rel in &discovered_paths {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("reindex cancelled".into()));
        }
        match index_single_file_with_fence(
            config,
            store,
            graph,
            extractor,
            &overrides,
            &privacy_fence,
            rel,
            is_bulk_batch,
        )
        .await?
        {
            SingleFileIndexOutcome::Indexed => docs_indexed += 1,
            SingleFileIndexOutcome::SkippedUnchanged => docs_skipped_unchanged += 1,
            SingleFileIndexOutcome::RemovedOrIgnored => {}
        }
    }

    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(kb_core::KbError::Internal("reindex cancelled".into()));
    }

    // Tier 2: Drain ALL pending chunks & triples in batches (no silent 5000 cap).
    // Defer non-cancellation error propagation until after persisting deterministic graph edges
    // and rebuilding CSR so Tier 1 stays usable even if Ollama is unavailable.
    let embed_res = embed_pending_vectors(config, store, embedder, None, cancel).await;
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(kb_core::KbError::Internal("reindex cancelled".into()));
    }

    // Optional Git co-change mining gated behind `config.storage.enable_git_cochange` (default false),
    // strictly excluding `proposed/` and `local_only` (both fence-matched and frontmatter-declared).
    let git_edges: Vec<GraphEdgeInput> = if config.storage.enable_git_cochange {
        let excluded_paths: HashSet<String> = store
            .list_all_documents()?
            .into_iter()
            .filter(|d| {
                d.privacy == PrivacyLevel::LocalOnly
                    || d.status == DocStatus::Proposed
                    || d.rel_path.to_ascii_lowercase().starts_with("proposed/")
            })
            .map(|d| d.rel_path)
            .collect();
        let vault_root_for_git = config.vault_root.clone();
        let fence_for_git = privacy_fence.clone();
        let mined_cochange = tokio::task::spawn_blocking(move || {
            mine_git_cochange_edges(&vault_root_for_git, 300, 15, &fence_for_git, |p| {
                !p.to_ascii_lowercase().starts_with("proposed/")
                    && !fence_for_git.is_local_only(p)
                    && !excluded_paths.contains(p)
            })
        })
        .await
        .map_err(|e| kb_core::KbError::Internal(format!("git co-change task failed: {e}")))?;
        mined_cochange
            .into_iter()
            .map(|ge| GraphEdgeInput {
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
            })
            .collect()
    } else {
        Vec::new()
    };
    let git_cochange_edges = git_edges.len();
    store.replace_source_graph_edges("_git_cochange", &git_edges)?;

    let syn_edges =
        store.compute_entity_synonymy_edges(config.storage.synonymy_cosine_threshold)?;
    let synonymy_edges = syn_edges.len();
    store.replace_source_graph_edges("_synonymy", &syn_edges)?;

    let all_edges = store.load_all_graph_edges()?;
    graph.rebuild_from_edges(all_edges);

    let (chunks_embedded, triples_embedded) = embed_res?;

    Ok(IndexSummary {
        docs_indexed,
        docs_skipped_unchanged,
        docs_removed,
        chunks_embedded,
        triples_embedded,
        git_cochange_edges,
        synonymy_edges,
    })
}

/// Tier 2 vector embedding worker: drains pending `vec_chunks` and `vec_triples` in batches
/// using official asymmetric `EmbeddingGemma 2` prompts.
///
/// When `max_items` is `None`, drains ALL pending chunks and triples across arbitrarily many
/// batches until none remain (no silent cap), honoring `cancel` between every batch.
pub async fn embed_pending_vectors(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    embedder: &EmbedderBackend,
    max_items: Option<usize>,
    cancel: Option<&CancellationToken>,
) -> KbResult<(usize, usize)> {
    let stats = store.stats()?;
    let dim = embedder.target_dim(stats.chunk_count);
    let batch_size = config.embedder.batch_size.max(1);
    let mut chunks_done = 0usize;
    let mut triples_done = 0usize;

    loop {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("embedding cancelled".into()));
        }
        let fetch_limit = match max_items {
            Some(cap) => {
                let remaining = cap.saturating_sub(chunks_done);
                if remaining == 0 {
                    break;
                }
                remaining.min(batch_size)
            }
            None => batch_size,
        };
        let batch = store.list_pending_embedding_chunks(fetch_limit)?;
        if batch.is_empty() {
            break;
        }
        let prompts: Vec<String> = batch
            .iter()
            .map(|c| {
                EmbedTask::NoteDocument {
                    title: &c.rel_path,
                    section: &c.section_path,
                    text: &c.prose,
                }
                .format_prompt()
            })
            .collect();

        match embedder
            .embed_prompts(&prompts, dim, config.server.wakeup_budget_ms)
            .await?
        {
            EmbedOutcome::Ready(vecs) => {
                if vecs.len() != batch.len() {
                    return Err(kb_core::KbError::Internal(format!(
                        "embedder returned {} vectors for {} chunks",
                        vecs.len(),
                        batch.len()
                    )));
                }
                let pairs: Vec<(String, CorpusKind, Vec<f32>)> = batch
                    .iter()
                    .zip(vecs)
                    .map(|(c, v)| (c.chunk_id.clone(), c.corpus_kind, v))
                    .collect();
                chunks_done += pairs.len();
                store.upsert_chunk_vectors(&pairs)?;
            }
            EmbedOutcome::WarmingTimeout => {
                tracing::warn!(
                    chunks_done,
                    triples_done,
                    "embedder cold-start timeout; deferring remaining vectors"
                );
                return Ok((chunks_done, triples_done));
            }
            EmbedOutcome::Unavailable { code, detail } => {
                return Err(kb_core::KbError::Internal(format!("{code}: {detail}")));
            }
        }
    }

    loop {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("embedding cancelled".into()));
        }
        let fetch_limit = match max_items {
            Some(cap) => {
                let remaining = cap.saturating_sub(triples_done);
                if remaining == 0 {
                    break;
                }
                remaining.min(batch_size)
            }
            None => batch_size,
        };
        let batch = store.list_pending_embedding_triples(fetch_limit)?;
        if batch.is_empty() {
            break;
        }
        let prompts: Vec<String> = batch
            .iter()
            .map(|t| {
                EmbedTask::Triple {
                    subject: &t.subject,
                    predicate: t.predicate.as_str(),
                    object: &t.object,
                }
                .format_prompt()
            })
            .collect();
        match embedder
            .embed_prompts(&prompts, dim, config.server.wakeup_budget_ms)
            .await?
        {
            EmbedOutcome::Ready(vecs) => {
                if vecs.len() != batch.len() {
                    return Err(kb_core::KbError::Internal(format!(
                        "embedder returned {} vectors for {} triples",
                        vecs.len(),
                        batch.len()
                    )));
                }
                let pairs: Vec<(String, Vec<f32>)> = batch
                    .iter()
                    .zip(vecs)
                    .map(|(t, v)| (t.claim_key.clone(), v))
                    .collect();
                triples_done += pairs.len();
                store.upsert_triple_vectors(&pairs)?;
            }
            EmbedOutcome::WarmingTimeout => {
                tracing::warn!(
                    chunks_done,
                    triples_done,
                    "embedder cold-start timeout; deferring remaining vectors"
                );
                return Ok((chunks_done, triples_done));
            }
            EmbedOutcome::Unavailable { code, detail } => {
                return Err(kb_core::KbError::Internal(format!("{code}: {detail}")));
            }
        }
    }

    Ok((chunks_done, triples_done))
}

#[allow(clippy::too_many_arguments)]
async fn build_markdown_bundle(
    doc_id: &str,
    rel_path: &str,
    canon_rel: &str,
    raw: &str,
    content_hash: &str,
    extractor: &SelectiveExtractor,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
    is_bulk_batch: bool,
) -> KbResult<DocumentBundle> {
    let parsed = parse_markdown(raw)?;
    let fm = &parsed.frontmatter;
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
    // Deterministic `.kb/local_only.ignore` privacy fence forces `PrivacyLevel::LocalOnly`
    // regardless of frontmatter (including missing `privacy:` or explicit `privacy: standard`).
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

    let corpus_kind = if is_raw_dir || matches!(doc_type.as_str(), "paper" | "source" | "research")
    {
        CorpusKind::Paper
    } else {
        CorpusKind::Note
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

    let doc = DocumentRecord {
        doc_id: doc_id.to_string(),
        rel_path: rel_path.to_string(),
        title: title.clone(),
        corpus_kind,
        doc_type: doc_type.clone(),
        status,
        trust_tier,
        pinned: fm.is_pinned(),
        privacy,
        tags: fm.tags.clone(),
        domain: fm.domain.clone(),
        scope: fm.scope.clone(),
        library: fm.library.clone(),
        version_range: fm.version_range.clone(),
        source_url: fm.source_url.clone(),
        valid_from_epoch: valid_from,
        valid_until_epoch: valid_until,
        supersedes: fm.supersedes.clone(),
        content_hash: content_hash.to_string(),
        token_count: estimate_tokens(&parsed.body),
        l0_abstract: parsed.l0_abstract.clone(),
        updated_at: Utc::now(),
    };

    // Build AST-aware structurally intact Markdown chunks via `pulldown-cmark`
    // (zero bisected fenced code blocks/tables/callouts + deterministic breadcrumbs + stable chunk hashes)
    let chunk_ctx = ChunkContext {
        title: &doc.title,
        doc_type: &doc.doc_type,
        status: doc.status.as_str(),
        domain: doc.domain.as_deref(),
        library: doc.library.as_deref(),
        scope: doc.scope.as_deref(),
        tags: &doc.tags,
    };
    let md_chunks = chunk_markdown_ast(
        &parsed.body,
        parsed.body_start_line,
        &chunk_ctx,
        &ChunkerConfig::default(),
    );
    let chunks: Vec<ChunkRecord> = md_chunks
        .into_iter()
        .enumerate()
        .map(|(idx, mc)| {
            let is_pinned_callout = mc.is_pinned_callout
                || parsed
                    .pin_callouts
                    .iter()
                    .any(|p| p.line_start <= mc.line_end && p.line_end >= mc.line_start);
            ChunkRecord {
                chunk_id: format!("{doc_id}#c{idx}"),
                doc_id: doc_id.to_string(),
                rel_path: rel_path.to_string(),
                corpus_kind: doc.corpus_kind,
                section_path: mc.section_path,
                line_start: mc.line_start,
                line_end: mc.line_end,
                title_headings_tags: mc.title_headings_tags,
                ident_tokens: mc.ident_tokens,
                prose: mc.searchable_text,
                content_hash: mc.chunk_hash,
                token_count: mc.token_count,
                status: doc.status,
                trust_tier: doc.trust_tier,
                privacy: doc.privacy,
                valid_from_epoch: doc.valid_from_epoch,
                valid_until_epoch: doc.valid_until_epoch,
                is_atomic_block: mc.is_atomic_block,
                is_pinned_callout,
            }
        })
        .collect();

    // Selective claim extraction ONLY on canonical wiki/claims/*.md OR long unlinked prose (>400 words)
    let word_count = parsed.body.split_whitespace().count();
    let raw_claims: Vec<ClaimTriple> = if rel_path.starts_with("wiki/claims/") {
        parse_canonical_claims_markdown(rel_path, &parsed.body, valid_from, valid_until)
    } else if qualifies_for_selective_extraction(corpus_kind, rel_path, &doc_type, word_count) {
        extractor
            .extract_for_document(
                rel_path,
                content_hash,
                &parsed.body,
                privacy,
                valid_from,
                valid_until,
                is_bulk_batch,
            )
            .await?
    } else {
        Vec::new()
    };
    let claims = apply_graph_overrides(raw_claims, overrides, rel_path);

    // Build deterministic + bipartite claim graph edges
    let mut edges = Vec::new();
    let doc_key = format!("doc:{rel_path}");

    // 1. Wikilinks (weight 1.0)
    for wl in &parsed.wikilinks {
        let target_norm = normalize_wikilink_to_key(&wl.target);
        edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: target_norm.clone(),
            dst_kind: NodeKind::Document,
            dst_label: wl.target.clone(),
            dst_path: infer_path_from_wikilink(&wl.target),
            kind: EdgeKind::Wikilink,
            weight: 1.0,
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    // 2. YAML supersedes / depends_on (weight 1.0)
    for sup in &fm.supersedes {
        let cleaned = sup.trim().trim_start_matches("[[").trim_end_matches("]]");
        if !cleaned.is_empty() {
            edges.push(GraphEdgeInput {
                src_key: doc_key.clone(),
                src_kind: NodeKind::Document,
                src_label: title.clone(),
                src_path: Some(rel_path.to_string()),
                dst_key: normalize_wikilink_to_key(cleaned),
                dst_kind: NodeKind::Document,
                dst_label: cleaned.to_string(),
                dst_path: infer_path_from_wikilink(cleaned),
                kind: EdgeKind::Supersedes,
                weight: 1.0,
                valid_from_epoch: valid_from,
                valid_until_epoch: valid_until,
                source_doc_path: Some(rel_path.to_string()),
            });
        }
    }
    for dep in &fm.depends_on {
        let cleaned = dep.trim().trim_start_matches("[[").trim_end_matches("]]");
        if !cleaned.is_empty() {
            edges.push(GraphEdgeInput {
                src_key: doc_key.clone(),
                src_kind: NodeKind::Document,
                src_label: title.clone(),
                src_path: Some(rel_path.to_string()),
                dst_key: normalize_wikilink_to_key(cleaned),
                dst_kind: NodeKind::Document,
                dst_label: cleaned.to_string(),
                dst_path: infer_path_from_wikilink(cleaned),
                kind: EdgeKind::DependsOn,
                weight: 1.0,
                valid_from_epoch: valid_from,
                valid_until_epoch: valid_until,
                source_doc_path: Some(rel_path.to_string()),
            });
        }
    }

    // 3. Doc -> Chunk edges + alias Doc stem node so [[NoteName]] connects seamlessly to doc:wiki/NoteName.md
    //    Scoped exclusively to canonical non-proposed, trusted_local, non-local_only notes so
    //    `proposed/foo.md`, `raw/foo.md`, and `secrets/foo.md` never collide with `wiki/foo.md` on `doc:foo`.
    let allow_stem_alias = !is_proposed_dir
        && !is_raw_dir
        && status != DocStatus::Proposed
        && trust_tier != TrustTier::UntrustedExternal
        && privacy != PrivacyLevel::LocalOnly;
    if allow_stem_alias && let Some(stem) = Path::new(rel_path).file_stem().and_then(|s| s.to_str())
    {
        let alias_key = format!("doc:{}", stem.to_ascii_lowercase());
        if alias_key != doc_key {
            edges.push(GraphEdgeInput {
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

    for ch in &chunks {
        edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: format!("chunk:{}", ch.chunk_id),
            dst_kind: NodeKind::Chunk,
            dst_label: ch.section_path.clone(),
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::DocChunk,
            weight: 1.0,
            valid_from_epoch: valid_from,
            valid_until_epoch: valid_until,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    // 4. BipartiteClaim nodes: Entity --[ROLE]--> Claim <--[EVIDENCE]-- Document
    //    Canonical claims = weight 1.0; selectively extracted claims = 0.55 * confidence
    for cl in &claims {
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
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: title.clone(),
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

    Ok(DocumentBundle {
        doc,
        chunks,
        headings: parsed.headings,
        edges,
        claims,
    })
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

fn normalize_wikilink_to_key(target: &str) -> String {
    let trimmed = target.trim().trim_start_matches("./");
    if trimmed.contains('/') {
        if has_recognized_file_extension(trimmed) {
            format!("doc:{trimmed}")
        } else {
            format!("doc:{trimmed}.md")
        }
    } else {
        let lower = trimmed.to_ascii_lowercase();
        let stem = lower
            .strip_suffix(".markdown")
            .or_else(|| lower.strip_suffix(".md"))
            .unwrap_or(&lower);
        format!("doc:{stem}")
    }
}

fn infer_path_from_wikilink(target: &str) -> Option<String> {
    let trimmed = target.trim().trim_start_matches("./");
    if trimmed.contains('/') {
        if has_recognized_file_extension(trimmed) {
            Some(trimmed.to_string())
        } else {
            Some(format!("{trimmed}.md"))
        }
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use kb_core::SpendLedger;
    use kb_models::{
        DeterministicHashEmbedder, EmbedTransport, EmbedTransportFuture, EmbedderBackend,
        OllamaEmbedder, SelectiveExtractor,
    };
    use kb_store::{EdgeKind, LiveGraph, RetrievalStore, SqliteRetrievalStore};
    use parking_lot::Mutex;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn wikilink_normalization_preserves_markdown_and_document_extensions() {
        assert_eq!(
            normalize_wikilink_to_key("wiki/adr-001"),
            "doc:wiki/adr-001.md"
        );
        assert_eq!(
            infer_path_from_wikilink("wiki/adr-001"),
            Some("wiki/adr-001.md".to_string())
        );
        assert_eq!(
            normalize_wikilink_to_key("wiki/v1.0-spec"),
            "doc:wiki/v1.0-spec.md"
        );
        assert_eq!(
            infer_path_from_wikilink("wiki/v1.0-spec"),
            Some("wiki/v1.0-spec.md".to_string())
        );
        assert_eq!(
            normalize_wikilink_to_key("wiki/notes.markdown"),
            "doc:wiki/notes.markdown"
        );
        assert_eq!(
            infer_path_from_wikilink("wiki/notes.markdown"),
            Some("wiki/notes.markdown".to_string())
        );
        assert_eq!(
            normalize_wikilink_to_key("raw/paper.txt"),
            "doc:raw/paper.txt"
        );
        assert_eq!(
            infer_path_from_wikilink("raw/paper.txt"),
            Some("raw/paper.txt".to_string())
        );
        assert_eq!(normalize_wikilink_to_key("NoteName"), "doc:notename");
        assert_eq!(infer_path_from_wikilink("NoteName"), None);
    }

    #[tokio::test]
    async fn indexer_connects_markdown_wikilinks_skips_code_files_and_scopes_stem_aliases() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;

        std::fs::create_dir_all(dir.path().join("wiki/specs")).unwrap();
        std::fs::create_dir_all(dir.path().join("raw/clips")).unwrap();
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();

        std::fs::write(
            dir.path().join("wiki/graph-architecture.md"),
            "---\ntitle: Graph Arch\nstatus: active\ndomain: graph\n---\n# Graph\nSee [[wiki/specs/ppr-design]] and [[foo]].\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/specs/ppr-design.md"),
            "---\ntitle: PPR Design\nstatus: active\n---\n# PPR\nDual-node PersonalizedPageRank.\n",
        )
        .unwrap();
        // Source code files MUST be ignored (Code Intelligence removed in Phase 0)
        std::fs::write(
            dir.path().join("wiki/ignored-code.rs"),
            "pub fn should_not_be_indexed() -> usize { 7 }\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("raw/clips/external-note.md"),
            "---\ntitle: External Clip\nstatus: active\n---\n# Clip\nUntrusted external source.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/foo.md"),
            "---\ntitle: Canonical Foo\nstatus: active\n---\n# Foo\nTrusted canonical wiki note.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("proposed/foo.md"),
            "---\ntitle: Proposed Foo\nstatus: proposed\n---\n# Proposed Foo\nDraft proposal.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("raw/foo.md"),
            "---\ntitle: Raw Foo\nstatus: active\ntrust_tier: untrusted_external\n---\n# Raw Foo\nExternal clip.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("secrets/foo.md"),
            "---\ntitle: Secret Foo\nstatus: active\n---\n# Secret Foo\nSecret body.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/_steering.md"),
            "# Steering\nInternal steering instructions.\n",
        )
        .unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                dir.path().join("secrets/foo.md"),
                dir.path().join("wiki/symlink-to-secret.md"),
            )
            .unwrap();
        }

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let embedder =
            EmbedderBackend::DeterministicLocal(Arc::new(DeterministicHashEmbedder::new(512)));
        let extractor =
            SelectiveExtractor::new(cfg.cloud.clone(), spend, cfg.extraction_cache_path());

        reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();

        // 1. [[wiki/specs/ppr-design]] connects graph-architecture.md -> doc:wiki/specs/ppr-design.md
        let snap = graph.snapshot();
        let exp = snap.expand_hops(
            &["doc:wiki/graph-architecture.md".into()],
            "out",
            &[EdgeKind::Wikilink],
            1,
            None,
        );
        assert!(
            exp.edges
                .iter()
                .any(|e| e.dst == "doc:wiki/specs/ppr-design.md"),
            "expected wikilink edge to doc:wiki/specs/ppr-design.md, got {:?}",
            exp.edges
        );

        // 2. Source code `.rs` files MUST NOT be indexed
        assert!(store.get_document("wiki/ignored-code.rs").unwrap().is_none());

        // 3. Bare stem alias `doc:foo` connects ONLY to `wiki/foo.md`, never proposed/raw/secrets
        let foo_exp = snap.expand_hops(&["doc:foo".into()], "out", &[EdgeKind::Wikilink], 1, None);
        let foo_dsts: Vec<&str> = foo_exp.edges.iter().map(|e| e.dst.as_str()).collect();
        assert_eq!(
            foo_dsts,
            vec!["doc:wiki/foo.md"],
            "doc:foo stem alias must not collide with proposed/raw/secrets: {foo_dsts:?}"
        );

        // 4. raw/clips/external-note.md MUST be indexed with TrustTier::UntrustedExternal
        let raw_doc = store
            .get_document("raw/clips/external-note.md")
            .unwrap()
            .expect("raw doc should be indexed");
        assert_eq!(raw_doc.trust_tier, TrustTier::UntrustedExternal);
        let raw_chunks = store.list_doc_chunks(&raw_doc.doc_id).unwrap();
        assert!(!raw_chunks.is_empty());
        assert!(
            raw_chunks
                .iter()
                .all(|c| c.trust_tier == TrustTier::UntrustedExternal)
        );

        // 5. Protected config/override/steering files are skipped during indexing
        assert!(store.get_document("wiki/_steering.md").unwrap().is_none());
        assert!(store.get_document("kb.toml").unwrap().is_none());
        assert!(store.get_document(".gitignore").unwrap().is_none());

        // 6. Vault-aware privacy fence detects symlinks into secrets/ when indexed
        #[cfg(unix)]
        {
            let overrides = load_graph_overrides(&cfg.graph_overrides_path());
            index_single_file(
                &cfg,
                &store,
                &graph,
                &extractor,
                &overrides,
                "wiki/symlink-to-secret.md",
                false,
            )
            .await
            .unwrap();
            let linked = store
                .get_document("wiki/symlink-to-secret.md")
                .unwrap()
                .expect("in-vault symlink indexed");
            assert_eq!(linked.privacy, PrivacyLevel::LocalOnly);
        }
    }

    struct CountingEmbedTransport {
        calls: AtomicUsize,
        items_embedded: AtomicUsize,
        dim: usize,
    }

    impl CountingEmbedTransport {
        fn new(dim: usize) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                items_embedded: AtomicUsize::new(0),
                dim,
            })
        }

        fn reset(&self) {
            self.calls.store(0, Ordering::SeqCst);
            self.items_embedded.store(0, Ordering::SeqCst);
        }
    }

    impl EmbedTransport for CountingEmbedTransport {
        fn post_embed_json<'a>(
            &'a self,
            _url: &'a str,
            body: &'a serde_json::Value,
        ) -> EmbedTransportFuture<'a> {
            let count = body
                .get("input")
                .and_then(|v| v.as_array())
                .map_or(1, Vec::len);
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.items_embedded.fetch_add(count, Ordering::SeqCst);
            let dim = self.dim;
            Box::pin(async move {
                let mut vecs = Vec::with_capacity(count);
                for idx in 0..count {
                    let mut v = vec![0.0f32; dim];
                    v[idx % dim] = 1.0;
                    vecs.push(v);
                }
                Ok((200, serde_json::json!({ "embeddings": vecs }).to_string()))
            })
        }
    }

    #[tokio::test]
    async fn two_level_blake3_merkle_cdc_skips_unchanged_and_reuses_unchanged_chunk_vectors() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        cfg.server.wakeup_budget_ms = 5_000;
        cfg.embedder.mrl_dim_default = 16;

        let sec_a = "Alpha section describes deterministic BLAKE3 Merkle CDC content addressing across stable heading boundaries. ".repeat(6);
        let sec_b_v1 = "Beta section describes original retry backoff policy with exponential jitter and bounded queues. ".repeat(6);
        let sec_c = "Gamma section describes storage durability guarantees with SQLite WAL truncate checkpoints. ".repeat(6);

        let multi_sec_path = dir.path().join("wiki/rfc-cdc.md");
        std::fs::write(
            &multi_sec_path,
            format!(
                "---\ntitle: RFC Merkle CDC\ntype: spec\nstatus: active\ndomain: indexing\nlibrary: kb-engine\n---\n# Overview\n\n{sec_a}\n\n## Retry Policy\n\n{sec_b_v1}\n\n## Storage Durability\n\n{sec_c}\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/unchanged-note.md"),
            "---\ntitle: Unchanged Sibling\nstatus: active\n---\n# Stable\nThis sibling file never changes.\n",
        )
        .unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let counter = CountingEmbedTransport::new(16);
        let embedder = EmbedderBackend::Ollama(Arc::new(
            OllamaEmbedder::new(cfg.embedder.clone())
                .unwrap()
                .with_transport(counter.clone()),
        ));
        let extractor =
            SelectiveExtractor::new(cfg.cloud.clone(), spend, cfg.extraction_cache_path());

        // 1. Cold initial reindex: indexes both files and embeds all 4 chunks (3 in rfc-cdc + 1 in unchanged-note)
        let s1 = reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();
        assert_eq!(s1.docs_indexed, 2);
        assert_eq!(s1.docs_skipped_unchanged, 0);
        let rfc_doc = store.get_document("wiki/rfc-cdc.md").unwrap().unwrap();
        let initial_chunks = store.list_doc_chunks(&rfc_doc.doc_id).unwrap();
        assert_eq!(initial_chunks.len(), 3, "expected 3 heading-aligned chunks");
        assert_eq!(s1.chunks_embedded, initial_chunks.len() + 1);
        assert_eq!(counter.items_embedded.load(Ordering::SeqCst), 4);

        // 2. Level 1 Merkle CDC: unchanged reindex MUST skip both files with 0 re-embeds & 0 embedder calls!
        counter.reset();
        let s2 = reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();
        assert_eq!(s2.docs_indexed, 0, "unchanged files must be skipped at Level 1");
        assert_eq!(s2.docs_skipped_unchanged, 2);
        assert_eq!(s2.chunks_embedded, 0);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 0);
        assert_eq!(counter.items_embedded.load(Ordering::SeqCst), 0);

        // 3. Level 2 Merkle CDC: edit ONLY the middle `## Retry Policy` section of `wiki/rfc-cdc.md`!
        //    `unchanged-note.md` skips at Level 1; in `rfc-cdc.md`, `# Overview` & `## Storage Durability`
        //    keep identical `chunk_hash` so SQLite restores their vectors and ONLY 1 modified chunk re-embeds!
        counter.reset();
        let sec_b_v2 = "Beta section UPDATED retry policy with circuit breaker threshold and adaptive token bucket pacing. ".repeat(6);
        std::fs::write(
            &multi_sec_path,
            format!(
                "---\ntitle: RFC Merkle CDC\ntype: spec\nstatus: active\ndomain: indexing\nlibrary: kb-engine\n---\n# Overview\n\n{sec_a}\n\n## Retry Policy\n\n{sec_b_v2}\n\n## Storage Durability\n\n{sec_c}\n"
            ),
        )
        .unwrap();
        let s3 = reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();
        assert_eq!(s3.docs_indexed, 1, "only modified file should re-index");
        assert_eq!(s3.docs_skipped_unchanged, 1, "sibling file skipped at Level 1");
        assert_eq!(
            s3.chunks_embedded, 1,
            "Level 2 CDC must preserve 2 unchanged chunk vectors and re-embed ONLY the 1 modified chunk"
        );
        assert_eq!(counter.items_embedded.load(Ordering::SeqCst), 1);
        assert_eq!(store.stats().unwrap().vec_pending_docs, 0);
        assert_eq!(store.stats().unwrap().vec_chunk_count, 4);
    }

    #[tokio::test]
    async fn embed_pending_vectors_drains_all_batches_without_cap_and_respects_cancellation() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        cfg.embedder.batch_size = 7; // Force many batches across >50 chunks
        cfg.embedder.mrl_dim_default = 16;
        cfg.server.wakeup_budget_ms = 5_000;

        // Create 60 docs -> 60 chunks -> ceil(60 / 7) = 9 batches
        for i in 0..60 {
            std::fs::write(
                dir.path().join(format!("wiki/drain-{i:03}.md")),
                format!(
                    "---\ntitle: Drain Note {i}\nstatus: active\n---\n# Section {i}\nBatch drain verification document number {i}.\n"
                ),
            )
            .unwrap();
        }

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let counter = CountingEmbedTransport::new(16);
        let embedder = EmbedderBackend::Ollama(Arc::new(
            OllamaEmbedder::new(cfg.embedder.clone())
                .unwrap()
                .with_transport(counter.clone()),
        ));
        let extractor =
            SelectiveExtractor::new(cfg.cloud.clone(), spend, cfg.extraction_cache_path());

        let summary = reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();
        assert_eq!(summary.docs_indexed, 60);
        assert_eq!(summary.chunks_embedded, 60);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 9); // ceil(60/7) = 9 batches
        assert_eq!(store.stats().unwrap().vec_pending_docs, 0);
        assert!(store.list_pending_embedding_chunks(10).unwrap().is_empty());

        // Also verify pre-cancelled token aborts cleanly before embedding pending docs
        std::fs::write(
            dir.path().join("wiki/cancelled-note.md"),
            "---\ntitle: Cancelled\nstatus: active\n---\n# Cancelled\nShould not embed when cancelled.\n",
        )
        .unwrap();
        let overrides = load_graph_overrides(&cfg.graph_overrides_path());
        index_single_file(
            &cfg,
            &store,
            &graph,
            &extractor,
            &overrides,
            "wiki/cancelled-note.md",
            false,
        )
        .await
        .unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let err = embed_pending_vectors(&cfg, &store, &embedder, None, Some(&cancel))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("cancelled"));
    }

    #[tokio::test]
    async fn rfc_markdown_ingestion_preserves_intact_code_blocks_tables_and_breadcrumbs() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;

        let big_code_lines: String = (0..45)
            .map(|i| format!("    let step_{i:02} = compute_merkle_node(state_{i:02}, &ctx);\n"))
            .collect();
        let big_table_rows: String = (0..35)
            .map(|i| format!("| `phase_{i:02}` | `v2.{i}.0` | Active invariant row {i} with detailed throughput notes |\n"))
            .collect();
        let rfc_md = format!(
            "---\n\
             title: RFC-042 Merkle Sync Engine\n\
             type: spec\n\
             status: active\n\
             domain: distributed-systems\n\
             library: merkle-sync\n\
             scope: platform\n\
             version_range: \">=2.0,<3.0\"\n\
             tags:\n\
               - rfc\n\
               - merkle\n\
             ---\n\
             # Architecture Overview\n\n\
             The `MerkleSyncEngine` coordinates incremental index updates using `Blake3ChunkHasher`.\n\n\
             > [!important]\n\
             > Never bisect fenced code blocks or markdown tables during chunking.\n\n\
             ## Reference Implementation\n\n\
             ```rust\n\
             pub fn sync_merkle_tree(state: &mut SyncState) -> Result<(), SyncError> {{\n\
             {big_code_lines}\
                 Ok(())\n\
             }}\n\
             ```\n\n\
             ## Throughput Matrix\n\n\
             | Stage | Version | Notes |\n\
             | --- | --- | --- |\n\
             {big_table_rows}"
        );
        std::fs::write(dir.path().join("wiki/rfc-042-merkle-sync.md"), rfc_md).unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let embedder =
            EmbedderBackend::DeterministicLocal(Arc::new(DeterministicHashEmbedder::new(128)));
        let extractor =
            SelectiveExtractor::new(cfg.cloud.clone(), spend, cfg.extraction_cache_path());

        reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();

        let doc = store
            .get_document("wiki/rfc-042-merkle-sync.md")
            .unwrap()
            .expect("RFC indexed");
        assert_eq!(doc.domain.as_deref(), Some("distributed-systems"));
        assert_eq!(doc.library.as_deref(), Some("merkle-sync"));
        assert_eq!(doc.scope.as_deref(), Some("platform"));
        assert_eq!(doc.version_range.as_deref(), Some(">=2.0,<3.0"));

        let chunks = store.list_doc_chunks(&doc.doc_id).unwrap();
        assert!(chunks.len() >= 3, "expected >=3 chunks, got {}", chunks.len());

        // 1. Every chunk carries deterministic contextual breadcrumb in `prose` AND populated `title_headings_tags`
        for ch in &chunks {
            assert!(
                ch.prose
                    .starts_with("[spec | active | distributed-systems/merkle-sync/platform] RFC-042 Merkle Sync Engine"),
                "missing contextual breadcrumb in chunk {}: {:?}",
                ch.chunk_id,
                ch.prose
            );
            assert!(
                ch.title_headings_tags.contains("RFC-042 Merkle Sync Engine"),
                "missing title in title_headings_tags: {}",
                ch.title_headings_tags
            );
            // Every fenced code block in any chunk MUST have balanced opening & closing ``` fences (0 bisections!)
            let fence_count = ch
                .prose
                .lines()
                .filter(|l| l.trim_start().starts_with("```"))
                .count();
            assert_eq!(
                fence_count % 2,
                0,
                "BISECTED FENCED CODE BLOCK in chunk {}: {}",
                ch.chunk_id,
                ch.prose
            );
        }

        // 2. Oversized Rust code block is stored intact as a single standalone atomic chunk
        let code_chunks: Vec<_> = chunks
            .iter()
            .filter(|c| c.prose.contains("pub fn sync_merkle_tree"))
            .collect();
        assert_eq!(code_chunks.len(), 1);
        assert!(code_chunks[0].is_atomic_block);
        assert!(code_chunks[0].prose.contains("step_00"));
        assert!(code_chunks[0].prose.contains("step_44"));
        assert!(code_chunks[0].prose.contains("Ok(())"));

        // 3. Oversized GFM table is stored intact as a single standalone atomic chunk (0 bisected tables!)
        let table_chunks: Vec<_> = chunks
            .iter()
            .filter(|c| c.prose.contains("| Stage | Version | Notes |"))
            .collect();
        assert_eq!(table_chunks.len(), 1);
        assert!(table_chunks[0].is_atomic_block);
        assert!(table_chunks[0].prose.contains("phase_00"));
        assert!(table_chunks[0].prose.contains("phase_34"));

        // 4. Important callout marked `is_pinned_callout == true` and compound identifiers extracted into `ident_tokens`
        assert!(chunks.iter().any(|c| c.is_pinned_callout));
        assert!(
            chunks
                .iter()
                .any(|c| c.ident_tokens.contains("merklesyncengine") || c.ident_tokens.contains("merkle")),
            "expected compound identifier tokens in ident_tokens: {:?}",
            chunks.iter().map(|c| &c.ident_tokens).collect::<Vec<_>>()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlink_to_raw_or_proposed_markdown_fails_closed_without_stem_alias() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.cloud.enabled = false;
        std::fs::create_dir_all(dir.path().join(".kb")).unwrap();
        std::fs::create_dir_all(dir.path().join("wiki")).unwrap();
        std::fs::create_dir_all(dir.path().join("raw")).unwrap();
        std::fs::create_dir_all(dir.path().join("proposed")).unwrap();

        std::fs::write(
            dir.path().join("raw/untrusted.md"),
            "---\ntitle: Raw Clip\n---\nUntrusted body without explicit trust_tier.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("proposed/draft.md"),
            "---\ntitle: Draft Note\n---\nProposed draft without explicit status.\n",
        )
        .unwrap();
        symlink(
            dir.path().join("raw/untrusted.md"),
            dir.path().join("wiki/raw-alias.md"),
        )
        .unwrap();
        symlink(
            dir.path().join("proposed/draft.md"),
            dir.path().join("wiki/prop-alias.md"),
        )
        .unwrap();

        let store = SqliteRetrievalStore::open_in_memory().unwrap();
        let graph = LiveGraph::new(64);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join(".kb/spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let extractor =
            SelectiveExtractor::new(cfg.cloud.clone(), spend, cfg.extraction_cache_path())
                .with_vault_privacy_fence(dir.path().to_path_buf(), cfg.local_only_ignore_path());
        let overrides = load_graph_overrides(&cfg.graph_overrides_path());

        index_single_file(
            &cfg,
            &store,
            &graph,
            &extractor,
            &overrides,
            "wiki/raw-alias.md",
            false,
        )
        .await
        .unwrap();
        index_single_file(
            &cfg,
            &store,
            &graph,
            &extractor,
            &overrides,
            "wiki/prop-alias.md",
            false,
        )
        .await
        .unwrap();

        let raw_alias_doc = store
            .get_document("wiki/raw-alias.md")
            .unwrap()
            .expect("raw alias indexed");
        assert_eq!(raw_alias_doc.trust_tier, TrustTier::UntrustedExternal);

        let prop_alias_doc = store
            .get_document("wiki/prop-alias.md")
            .unwrap()
            .expect("prop alias indexed");
        assert_eq!(prop_alias_doc.status, DocStatus::Proposed);

        let snap = graph.snapshot();
        assert!(snap.get_node_id("doc:raw-alias").is_none());
        assert!(snap.get_node_id("doc:prop-alias").is_none());
    }
}
