//! Two-tier vault indexer:
//! - Tier 1 (<150 ms): Markdown + Tree-sitter cAST + FTS5 + deterministic CSR edges + `_graph_overrides.yaml`
//! - Tier 2 (batched): `EmbeddingGemma 2` `vec_chunks` + `vec_triples` + selective prose extraction
//!   + `GIT_OPTIONAL_LOCKS=0` Git co-change + offline entity synonymy (`cos >= 0.85`).

use std::collections::HashSet;
use std::path::Path;

use chrono::Utc;
use kb_core::{
    ChunkRecord, ClaimTriple, CorpusKind, DocStatus, DocumentRecord, GraphOverrides, KbConfig,
    KbResult, LocalOnlyPrivacyFence, PrivacyLevel, TrustTier, blake3_hex, estimate_tokens,
    normalize_vault_path, parse_markdown, pretokenize_code, resolve_vault_path,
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
    let fence = LocalOnlyPrivacyFence::load_or_default(&config.local_only_ignore_path());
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
    if !abs.exists() || !abs.is_file() {
        let removed = store.delete_document(&norm)?;
        if removed {
            graph.apply_doc_delta(&norm, Vec::new());
        }
        return Ok(false);
    }

    // Skip non-text/binary/internal override metadata files
    if norm == "wiki/_graph_overrides.yaml" || norm == "kb.toml" {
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
        let privacy = privacy_fence.effective_privacy(&norm, PrivacyLevel::Standard);
        build_code_bundle(&doc_id, &norm, &raw, &content_hash, lang, privacy)?
    } else {
        build_markdown_bundle(
            &doc_id,
            &norm,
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
    let privacy_fence = LocalOnlyPrivacyFence::load_or_default(&config.local_only_ignore_path());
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
    let git_edges: Vec<GraphEdgeInput> = mine_git_cochange_edges(&config.vault_root, 300, 15)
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
    privacy: PrivacyLevel,
) -> KbResult<DocumentBundle> {
    let cast = parse_code_cast(
        doc_id,
        rel_path,
        source,
        lang,
        DocStatus::Active,
        TrustTier::TrustedLocal,
        privacy,
    )?;

    let repo = rel_path
        .strip_prefix("repos/")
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
        trust_tier: TrustTier::TrustedLocal,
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
    raw: &str,
    content_hash: &str,
    extractor: &SelectiveExtractor,
    overrides: &GraphOverrides,
    privacy_fence: &LocalOnlyPrivacyFence,
    is_bulk_batch: bool,
) -> KbResult<DocumentBundle> {
    let parsed = parse_markdown(raw)?;
    let fm = &parsed.frontmatter;
    let status = fm.effective_status(rel_path);
    let trust_tier = fm.effective_trust(rel_path);
    // Deterministic `.kb/local_only.ignore` privacy fence forces `PrivacyLevel::LocalOnly`
    // regardless of frontmatter (including missing `privacy:` or explicit `privacy: standard`).
    let privacy = privacy_fence.effective_privacy(rel_path, fm.effective_privacy());
    let doc_type = fm.doc_type.clone().unwrap_or_else(|| {
        if rel_path.starts_with("proposed/") {
            "proposal".to_string()
        } else if rel_path.starts_with("raw/") {
            "source".to_string()
        } else {
            "note".to_string()
        }
    });

    let corpus_kind = if rel_path.starts_with("raw/")
        || matches!(doc_type.as_str(), "paper" | "source" | "research")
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
    if let Some(stem) = Path::new(rel_path).file_stem().and_then(|s| s.to_str()) {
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

fn normalize_wikilink_to_key(target: &str) -> String {
    let trimmed = target.trim().trim_end_matches(".md");
    if trimmed.contains('/') {
        format!("doc:{trimmed}.md")
    } else {
        format!("doc:{}", trimmed.to_ascii_lowercase())
    }
}

fn infer_path_from_wikilink(target: &str) -> Option<String> {
    let trimmed = target.trim();
    if trimmed.contains('/') {
        if trimmed.ends_with(".md") {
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
