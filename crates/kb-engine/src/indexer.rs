//! Two-tier vault indexer:
//! - Tier 1 (<150 ms): Markdown + Tree-sitter cAST + FTS5 + deterministic CSR edges + `_graph_overrides.yaml`
//! - Tier 2 (batched): `EmbeddingGemma 2` `vec_chunks` + `vec_triples` + selective prose extraction
//!   + `GIT_OPTIONAL_LOCKS=0` Git co-change + offline entity synonymy (`cos >= 0.85`).

use std::collections::HashSet;
use std::path::Path;

use chrono::Utc;
use kb_core::{
    ChunkRecord, ClaimTriple, CorpusKind, DocStatus, DocumentRecord, GraphOverrides, KbConfig,
    KbResult, LocalOnlyPrivacyFence, PrivacyLevel, TrustTier, blake3_hex, canonical_vault_rel_path,
    estimate_tokens, is_forbidden_config_or_override_path, normalize_vault_path, parse_markdown,
    pretokenize_code, resolve_vault_path,
};
use kb_models::{
    EmbedOutcome, EmbedTask, EmbedderBackend, SelectiveExtractor, apply_graph_overrides,
    load_graph_overrides, parse_canonical_claims_markdown, qualifies_for_selective_extraction,
};
use kb_store::{
    CodeLanguage, DocumentBundle, EdgeKind, GraphEdgeInput, LiveGraph, NodeKind, RetrievalStore,
    SqliteRetrievalStore, mine_git_cochange_edges, parse_code_cast, should_ignore_path,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexSummary {
    pub docs_indexed: usize,
    pub docs_removed: usize,
    pub chunks_embedded: usize,
    pub triples_embedded: usize,
    pub git_cochange_edges: usize,
    pub synonymy_edges: usize,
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
    index_single_file_with_fence(
        config,
        store,
        graph,
        extractor,
        overrides,
        &fence,
        rel_path,
        is_bulk_batch,
    )
    .await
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
) -> KbResult<bool> {
    let norm = normalize_vault_path(rel_path)?;
    let abs = resolve_vault_path(&config.vault_root, &norm)?;
    let canon_rel = canonical_vault_rel_path(&config.vault_root, &abs)?;
    if !abs.exists() || !abs.is_file() {
        let removed = store.delete_document(&norm)?;
        if removed {
            graph.apply_doc_delta(&norm, Vec::new());
        }
        return Ok(false);
    }

    // Skip non-text/binary/internal config, override, and steering files
    if is_forbidden_config_or_override_path(&norm)
        || is_forbidden_config_or_override_path(&canon_rel)
    {
        return Ok(false);
    }

    let is_markdown =
        norm.ends_with(".md") || norm.ends_with(".markdown") || norm.ends_with(".txt");
    let code_lang = CodeLanguage::from_path(&norm);
    if !is_markdown && code_lang.is_none() {
        return Ok(false);
    }

    let raw = match std::fs::read_to_string(&abs) {
        Ok(s) => s,
        Err(_) => return Ok(false),
    };
    let content_hash = blake3_hex(raw.as_bytes());
    let doc_id = blake3_hex(norm.as_bytes());

    let bundle = if let Some(lang) = code_lang {
        let privacy = privacy_fence.effective_privacy(
            &canon_rel,
            privacy_fence.effective_privacy(&norm, PrivacyLevel::Standard),
        );
        let trust_tier = if norm.to_ascii_lowercase().starts_with("raw/")
            || canon_rel.to_ascii_lowercase().starts_with("raw/")
        {
            TrustTier::UntrustedExternal
        } else {
            TrustTier::TrustedLocal
        };
        build_code_bundle(
            &doc_id,
            &norm,
            &raw,
            &content_hash,
            lang,
            trust_tier,
            privacy,
        )?
    } else {
        build_markdown_bundle(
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
        .await?
    };

    store.upsert_document_bundle(&bundle)?;
    graph.apply_doc_delta(&norm, bundle.edges);
    Ok(true)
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

    // Tier 1: Parse & commit every file
    let mut docs_indexed = 0usize;
    for rel in &discovered_paths {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(kb_core::KbError::Internal("reindex cancelled".into()));
        }
        if index_single_file_with_fence(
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
            docs_indexed += 1;
        }
    }

    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(kb_core::KbError::Internal("reindex cancelled".into()));
    }

    // Tier 2: Embed pending chunks and triples (defer error propagation until after
    // persisting deterministic git co-change edges and rebuilding CSR so Tier 1 stays usable)
    let embed_res = embed_pending_vectors(config, store, embedder, 5000).await;

    // Persist mined Git co-change + offline entity synonymy edges to SQLite before rebuilding CSR
    // so subsequent processes hydrate identical edges from SQLite without duplication.
    // Offload synchronous `git log` subprocess to `spawn_blocking` so Tokio workers never stall.
    let vault_root_for_git = config.vault_root.clone();
    let mined_cochange =
        tokio::task::spawn_blocking(move || mine_git_cochange_edges(&vault_root_for_git, 300, 15))
            .await
            .map_err(|e| kb_core::KbError::Internal(format!("git co-change task failed: {e}")))?;
    let git_edges: Vec<GraphEdgeInput> = mined_cochange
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
        .collect();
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
        docs_removed,
        chunks_embedded,
        triples_embedded,
        git_cochange_edges,
        synonymy_edges,
    })
}

/// Tier 2 vector embedding worker: embeds pending `vec_chunks` and `vec_triples` in batches
/// using official asymmetric `EmbeddingGemma 2` prompts.
pub async fn embed_pending_vectors(
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    embedder: &EmbedderBackend,
    max_items: usize,
) -> KbResult<(usize, usize)> {
    let stats = store.stats()?;
    let dim = embedder.target_dim(stats.chunk_count);
    let batch_size = config.embedder.batch_size.max(1);
    let mut chunks_done = 0usize;
    let mut triples_done = 0usize;

    let pending_chunks = store.list_pending_embedding_chunks(max_items)?;
    for batch in pending_chunks.chunks(batch_size) {
        let prompts: Vec<String> = batch
            .iter()
            .map(|c| match c.corpus_kind {
                CorpusKind::Code => EmbedTask::CodeDocument {
                    filepath: &c.rel_path,
                    symbol: c.symbols.split_whitespace().next().unwrap_or("module"),
                    code: &c.prose,
                }
                .format_prompt(),
                _ => EmbedTask::NoteDocument {
                    title: &c.rel_path,
                    section: &c.section_path,
                    text: &c.prose,
                }
                .format_prompt(),
            })
            .collect();

        match embedder
            .embed_prompts(&prompts, dim, config.server.wakeup_budget_ms)
            .await?
        {
            EmbedOutcome::Ready(vecs) => {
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

    let pending_triples = store.list_pending_embedding_triples(max_items)?;
    for batch in pending_triples.chunks(batch_size) {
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

fn build_code_bundle(
    doc_id: &str,
    rel_path: &str,
    source: &str,
    content_hash: &str,
    lang: CodeLanguage,
    trust_tier: TrustTier,
    privacy: PrivacyLevel,
) -> KbResult<DocumentBundle> {
    let cast = parse_code_cast(
        doc_id,
        rel_path,
        source,
        lang,
        DocStatus::Active,
        trust_tier,
        privacy,
    )?;

    let repo = rel_path
        .strip_prefix("repos/")
        .or_else(|| rel_path.strip_prefix("raw/repos/"))
        .and_then(|rest| rest.split('/').next())
        .map(str::to_string);

    let sym_names: Vec<&str> = cast
        .symbols
        .iter()
        .take(6)
        .map(|s| s.name.as_str())
        .collect();
    let l0 = if sym_names.is_empty() {
        format!("{} source file ({})", lang.as_str(), rel_path)
    } else {
        format!(
            "{} ({}): defines {}",
            rel_path,
            lang.as_str(),
            sym_names.join(", ")
        )
    };

    let doc = DocumentRecord {
        doc_id: doc_id.to_string(),
        rel_path: rel_path.to_string(),
        title: Path::new(rel_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(rel_path)
            .to_string(),
        corpus_kind: CorpusKind::Code,
        doc_type: "code".to_string(),
        status: DocStatus::Active,
        trust_tier,
        pinned: false,
        privacy,
        tags: vec![lang.as_str().to_string()],
        repo,
        source_url: None,
        valid_from_epoch: None,
        valid_until_epoch: None,
        supersedes: Vec::new(),
        content_hash: content_hash.to_string(),
        token_count: estimate_tokens(source),
        l0_abstract: l0,
        updated_at: Utc::now(),
    };

    let mut edges = Vec::new();
    let doc_key = format!("doc:{rel_path}");

    for imp in &cast.file_imports {
        edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: doc.title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: format!("ent:{}", imp.to_ascii_lowercase()),
            dst_kind: NodeKind::Entity,
            dst_label: imp.clone(),
            dst_path: None,
            kind: EdgeKind::Imports,
            weight: 1.0,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    for sym in &cast.symbols {
        let sym_key = format!("sym:{}", sym.name);
        edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: doc.title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: sym_key.clone(),
            dst_kind: NodeKind::Symbol,
            dst_label: sym.name.clone(),
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::Defines,
            weight: 1.0,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_doc_path: Some(rel_path.to_string()),
        });
        for callee in &sym.calls {
            edges.push(GraphEdgeInput {
                src_key: sym_key.clone(),
                src_kind: NodeKind::Symbol,
                src_label: sym.name.clone(),
                src_path: Some(rel_path.to_string()),
                dst_key: format!("sym:{callee}"),
                dst_kind: NodeKind::Symbol,
                dst_label: callee.clone(),
                dst_path: None,
                kind: EdgeKind::Calls,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some(rel_path.to_string()),
            });
        }
    }

    for ch in &cast.chunks {
        edges.push(GraphEdgeInput {
            src_key: doc_key.clone(),
            src_kind: NodeKind::Document,
            src_label: doc.title.clone(),
            src_path: Some(rel_path.to_string()),
            dst_key: format!("chunk:{}", ch.chunk_id),
            dst_kind: NodeKind::Chunk,
            dst_label: ch.section_path.clone(),
            dst_path: Some(rel_path.to_string()),
            kind: EdgeKind::DocChunk,
            weight: 1.0,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_doc_path: Some(rel_path.to_string()),
        });
    }

    Ok(DocumentBundle {
        doc,
        chunks: cast.chunks,
        headings: Vec::new(),
        symbols: cast.symbols,
        edges,
        claims: Vec::new(), // Code NEVER undergoes LLM extraction
    })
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
        repo: fm.repo.clone(),
        source_url: fm.source_url.clone(),
        valid_from_epoch: valid_from,
        valid_until_epoch: valid_until,
        supersedes: fm.supersedes.clone(),
        content_hash: content_hash.to_string(),
        token_count: estimate_tokens(&parsed.body),
        l0_abstract: parsed.l0_abstract.clone(),
        updated_at: Utc::now(),
    };

    // Build section-aligned Markdown chunks (preserving line spans & callout pin metadata)
    let chunks = chunk_markdown_document(doc_id, rel_path, raw, &parsed, &doc);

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
        symbols: Vec::new(),
        edges,
        claims,
    })
}

fn has_recognized_file_extension(path: &str) -> bool {
    if CodeLanguage::from_path(path).is_some() {
        return true;
    }
    let Some(ext) = Path::new(path).extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "md" | "markdown"
            | "txt"
            | "rs"
            | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "py"
            | "go"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "sh"
            | "sql"
            | "html"
            | "css"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "java"
            | "rb"
            | "swift"
            | "kt"
            | "zig"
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

fn chunk_markdown_document(
    doc_id: &str,
    rel_path: &str,
    raw: &str,
    parsed: &kb_core::ParsedMarkdown,
    doc: &DocumentRecord,
) -> Vec<ChunkRecord> {
    let all_lines: Vec<&str> = raw.lines().collect();
    if all_lines.is_empty() {
        return Vec::new();
    }

    let mut sections: Vec<(String, usize, usize)> = Vec::new();
    if parsed.headings.is_empty() {
        sections.push((
            doc.title.clone(),
            parsed.body_start_line.min(all_lines.len()),
            all_lines.len(),
        ));
    } else {
        // Optional intro before first heading
        let first_h = parsed.headings[0].line_start;
        if first_h > parsed.body_start_line {
            sections.push((
                format!("{} (Intro)", doc.title),
                parsed.body_start_line,
                first_h - 1,
            ));
        }
        // Leaf-level spans between consecutive headings
        for idx in 0..parsed.headings.len() {
            let start = parsed.headings[idx].line_start;
            let end = if idx + 1 < parsed.headings.len() {
                parsed.headings[idx + 1]
                    .line_start
                    .saturating_sub(1)
                    .max(start)
            } else {
                all_lines.len()
            };
            sections.push((parsed.headings[idx].disambiguated_path.clone(), start, end));
        }
    }

    let max_chunk_chars = 2200usize;
    let mut chunks = Vec::new();
    for (sec_path, l_start, l_end) in sections {
        let s_idx = l_start.saturating_sub(1).min(all_lines.len());
        let e_idx = l_end.min(all_lines.len());
        if s_idx >= e_idx {
            continue;
        }
        let sec_lines = &all_lines[s_idx..e_idx];
        let mut cur_start = l_start;
        let mut buf = String::new();
        let mut cur_end = l_start;

        for (offset, line) in sec_lines.iter().enumerate() {
            let abs_l = l_start + offset;
            if !buf.is_empty() && buf.len() + line.len() + 1 > max_chunk_chars {
                push_md_chunk(
                    &mut chunks,
                    doc_id,
                    rel_path,
                    &sec_path,
                    cur_start,
                    cur_end,
                    &buf,
                    parsed,
                    doc,
                );
                buf.clear();
                cur_start = abs_l;
            }
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(line);
            cur_end = abs_l;
        }
        if !buf.trim().is_empty() {
            push_md_chunk(
                &mut chunks,
                doc_id,
                rel_path,
                &sec_path,
                cur_start,
                cur_end,
                &buf,
                parsed,
                doc,
            );
        }
    }
    chunks
}

#[allow(clippy::too_many_arguments)]
fn push_md_chunk(
    chunks: &mut Vec<ChunkRecord>,
    doc_id: &str,
    rel_path: &str,
    sec_path: &str,
    line_start: usize,
    line_end: usize,
    text: &str,
    parsed: &kb_core::ParsedMarkdown,
    doc: &DocumentRecord,
) {
    let idx = chunks.len();
    let is_pinned_callout = parsed
        .pin_callouts
        .iter()
        .any(|p| p.line_start <= line_end && p.line_end >= line_start);
    let symbols = doc.tags.join(" ");
    chunks.push(ChunkRecord {
        chunk_id: format!("{doc_id}#c{idx}"),
        doc_id: doc_id.to_string(),
        rel_path: rel_path.to_string(),
        corpus_kind: doc.corpus_kind,
        section_path: sec_path.to_string(),
        line_start,
        line_end,
        symbols,
        code_tokens: pretokenize_code(text),
        prose: text.to_string(),
        content_hash: blake3_hex(text.as_bytes()),
        token_count: estimate_tokens(text),
        status: doc.status,
        trust_tier: doc.trust_tier,
        privacy: doc.privacy,
        valid_from_epoch: doc.valid_from_epoch,
        valid_until_epoch: doc.valid_until_epoch,
        is_pinned_callout,
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use kb_core::SpendLedger;
    use kb_models::{DeterministicHashEmbedder, EmbedderBackend, SelectiveExtractor};
    use kb_store::{EdgeKind, LiveGraph, RetrievalStore, SqliteRetrievalStore};
    use parking_lot::Mutex;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn wikilink_normalization_preserves_code_and_markdown_extensions() {
        assert_eq!(
            normalize_wikilink_to_key("repos/core/ppr.rs"),
            "doc:repos/core/ppr.rs"
        );
        assert_eq!(
            infer_path_from_wikilink("repos/core/ppr.rs"),
            Some("repos/core/ppr.rs".to_string())
        );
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
        assert_eq!(normalize_wikilink_to_key("NoteName"), "doc:notename");
        assert_eq!(infer_path_from_wikilink("NoteName"), None);
    }

    #[tokio::test]
    async fn indexer_connects_code_wikilinks_scopes_stem_aliases_and_tags_raw_code_untrusted() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;

        std::fs::create_dir_all(dir.path().join("repos/core")).unwrap();
        std::fs::create_dir_all(dir.path().join("raw/repos/ext")).unwrap();
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();

        std::fs::write(
            dir.path().join("wiki/graph-architecture.md"),
            "---\ntitle: Graph Arch\nstatus: active\n---\n# Graph\nSee [[repos/core/ppr.rs]] and [[foo]].\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("repos/core/ppr.rs"),
            "pub fn run_ppr() -> f32 { 1.0 }\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("raw/repos/ext/untrusted.rs"),
            "pub fn external_snippet() -> usize { 7 }\n",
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

        // 1. [[repos/core/ppr.rs]] connects graph-architecture.md -> doc:repos/core/ppr.rs (NOT .rs.md)
        let snap = graph.snapshot();
        let exp = snap.expand_hops(
            &["doc:wiki/graph-architecture.md".into()],
            "out",
            &[EdgeKind::Wikilink],
            1,
            None,
        );
        assert!(
            exp.edges.iter().any(|e| e.dst == "doc:repos/core/ppr.rs"),
            "expected wikilink edge to doc:repos/core/ppr.rs, got {:?}",
            exp.edges
        );
        assert!(
            !exp.edges
                .iter()
                .any(|e| e.dst == "doc:repos/core/ppr.rs.md"),
            "must NOT emit bogus .rs.md edge: {:?}",
            exp.edges
        );

        // 2. Bare stem alias `doc:foo` connects ONLY to `wiki/foo.md`, never proposed/raw/secrets
        let foo_exp = snap.expand_hops(&["doc:foo".into()], "out", &[EdgeKind::Wikilink], 1, None);
        let foo_dsts: Vec<&str> = foo_exp.edges.iter().map(|e| e.dst.as_str()).collect();
        assert_eq!(
            foo_dsts,
            vec!["doc:wiki/foo.md"],
            "doc:foo stem alias must not collide with proposed/raw/secrets: {foo_dsts:?}"
        );

        // 3. raw/repos/ext/untrusted.rs MUST be indexed with TrustTier::UntrustedExternal
        let raw_code = store
            .get_document("raw/repos/ext/untrusted.rs")
            .unwrap()
            .expect("raw code doc should be indexed");
        assert_eq!(raw_code.trust_tier, TrustTier::UntrustedExternal);
        let raw_chunks = store.list_doc_chunks(&raw_code.doc_id).unwrap();
        assert!(!raw_chunks.is_empty());
        assert!(
            raw_chunks
                .iter()
                .all(|c| c.trust_tier == TrustTier::UntrustedExternal)
        );
        let trusted_code = store
            .get_document("repos/core/ppr.rs")
            .unwrap()
            .expect("trusted code doc should be indexed");
        assert_eq!(trusted_code.trust_tier, TrustTier::TrustedLocal);

        // 4. Protected config/override/steering files are skipped during indexing
        assert!(store.get_document("wiki/_steering.md").unwrap().is_none());
        assert!(store.get_document("kb.toml").unwrap().is_none());
        assert!(store.get_document(".gitignore").unwrap().is_none());

        // 5. Vault-aware privacy fence detects symlinks into secrets/ when indexed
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
