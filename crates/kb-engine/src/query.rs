//! End-to-End >2-Hop Retrieval Engine & Query State Machine (Hard Ceiling: 0–3 Cloud RTTs).
//!
//! - **Stage 0 Deterministic Pre-Router (0 ms):** exact path/symbol/wikilink OR `mode="lexical"`
//!   OR `local_only` OR `$9.50` cap -> Tier 0 (`<40 ms`) without waking Ollama on exact/lexical queries.
//! - **PageIndex L1 Tree (`mode="tree"`):** hierarchical heading ToC + 1-RTT section scoring.
//! - **Tier 1 Hybrid + `vec_triples` `Query-to-Triple` + Dual-Node CSR PPR (`<3 ms`) + 1-RTT Rerank:**
//!   evaluates corrected upper/lower-tail early-exit gate.
//! - **Tier 2 Deep Multi-Hop (<=2 extra RTTs, <=3 total):** packed Recognition Memory (30–50 triples)
//!   -> Hop-2 CSR PPR -> Hop Rerank -> conditional Phase 2b gate.
//! - **Progressive Disclosure (`L0`/`L1`/`L2`)** within `token_budget` + bounded frontier handles
//!   (`<=5 ppr_next`, `<=5 l1_toc`, `<=4 lsp_hints` — never on `untrusted_external`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use chrono::Utc;
use kb_core::{
    ChunkRecord, CorpusKind, DocStatus, DocumentRecord, FrontierHandles, FrontierLspHint,
    FrontierPprNode, FrontierTocStub, KbConfig, KbError, KbResult, LocalOnlyPrivacyFence,
    PrivacyLevel, QueryHit, QueryMeta, QueryMode, QueryResponse, QueryTelemetryEvent, SpendLedger,
    TelemetryStore, TemporalConflict, TrustTier, blake3_bytes, blake3_hex, estimate_tokens,
    parse_atx_heading, parse_date_to_epoch, truncate_to_token_budget,
};
use kb_models::{
    EmbedOutcome, EmbedTask, EmbedderBackend, GeminiDecisionClient, LocalCandidate,
    LogisticCalibrator, RerankCandidate, RerankScore, passes_cloud_early_exit,
};
use kb_store::{LiveGraph, NodeId, NodeKind, RetrievalStore, SearchFilter, SqliteRetrievalStore};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub query: String,
    #[serde(default)]
    pub subqueries: Vec<String>,
    #[serde(default)]
    pub mode: QueryMode,
    #[serde(default = "default_max_hops")]
    pub max_hops: usize,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
    pub trust_filter: Option<String>,
    pub as_of: Option<String>,
    pub repo: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub include_proposed: bool,
    #[serde(default)]
    pub local_only: bool,
}

fn default_max_hops() -> usize {
    2
}
fn default_limit() -> usize {
    8
}
fn default_token_budget() -> usize {
    2500
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            subqueries: Vec::new(),
            mode: QueryMode::Auto,
            max_hops: 2,
            limit: 8,
            token_budget: 2500,
            trust_filter: None,
            as_of: None,
            repo: None,
            tags: Vec::new(),
            include_proposed: false,
            local_only: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_query(
    req: &QueryRequest,
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    embedder: &EmbedderBackend,
    decisions: &GeminiDecisionClient,
    spend: &Mutex<SpendLedger>,
    telemetry: &Mutex<TelemetryStore>,
) -> KbResult<QueryResponse> {
    let start = Instant::now();
    let max_hops = req.max_hops.min(2);
    let limit = req.limit.clamp(1, 20);
    let token_budget = req.token_budget.clamp(256, 32_000);
    let as_of_epoch = match req.as_of.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(parse_date_to_epoch(raw).ok_or_else(|| {
            KbError::BadRequest(format!(
                "invalid `as_of` date `{raw}`: expected ISO-8601 YYYY-MM-DD or RFC3339"
            ))
        })?),
        _ => None,
    };

    let filter = SearchFilter {
        corpus_kind: None,
        trust_tier: req.trust_filter.as_deref().map(TrustTier::parse),
        // `local_only` forces zero cloud egress (no Gemini API calls),
        // while still searching all local vault docs (both `standard` and `local_only`).
        privacy_only: None,
        include_proposed: req.include_proposed,
        include_deprecated: true,
        as_of_epoch,
        repo: req.repo.clone(),
        tags: req.tags.clone(),
    };

    let stats = store.stats()?;
    let all_conflicts = store.list_temporal_conflicts(as_of_epoch)?;
    // Defense-in-depth deterministic `.kb/local_only.ignore` privacy fence evaluated live at query time.
    let privacy_fence = LocalOnlyPrivacyFence::load_or_default(&config.local_only_ignore_path());

    // =========================================================================
    // Special Mode: PageIndex L1 Heading Tree (`mode = "tree"`)
    // =========================================================================
    if req.mode == QueryMode::Tree {
        return execute_tree_mode(
            req,
            store,
            graph,
            decisions,
            spend,
            telemetry,
            &privacy_fence,
            &filter,
            limit,
            token_budget,
            stats.vec_pending_docs,
            &all_conflicts,
            start,
        )
        .await;
    }

    // =========================================================================
    // Stage 0: Deterministic Pre-Router (0 ms)
    // =========================================================================
    let exact_hit_chunks = detect_stage0_exact_match(req.query.trim(), store, &filter)?;
    let spend_blocked = spend
        .lock()
        .status()
        .map(|s| s.cloud_rerank_blocked())
        .unwrap_or(false);

    if !exact_hit_chunks.is_empty() && req.mode == QueryMode::Auto {
        let scores: Vec<RerankScore> = exact_hit_chunks
            .iter()
            .enumerate()
            .map(|(i, c)| RerankScore {
                chunk_id: c.chunk_id.clone(),
                normalized_score: (1.0 - (i as f32) * 0.03).max(0.5),
                p_ge_3: 1.0,
                p_le_1: 0.0,
                bimodal_variance: None,
                quarantined: false,
                from_cloud: false,
            })
            .collect();
        let resp = assemble_response(
            store,
            graph,
            &exact_hit_chunks,
            &scores,
            &[],
            &all_conflicts,
            &filter,
            limit,
            token_budget,
            QueryMeta {
                tier: "tier0_exact".to_string(),
                reranker: "deterministic_exact".to_string(),
                cloud_rtts: 0,
                confidence_calibrated: true,
                vec_pending_docs: stats.vec_pending_docs,
                degraded: None,
                latency_ms: start.elapsed().as_millis() as u64,
                token_budget_used: 0,
            },
        )?;
        log_query_telemetry(telemetry, req, &resp);
        return Ok(resp);
    }

    // Lexical-only mode runs <20 ms WITHOUT waking Ollama or hitting cloud
    if req.mode == QueryMode::Lexical {
        let mut fts_hits = store.search_fts(&req.query, &filter, limit * 2)?;
        for sub in req.subqueries.iter().take(4) {
            fts_hits.extend(store.search_fts(sub, &filter, limit)?);
        }
        let (dedup_chunks, rrf_map) = fuse_ranked_chunks(vec![fts_hits], &HashMap::new());
        let scores: Vec<RerankScore> = dedup_chunks
            .iter()
            .map(|c| {
                let s = rrf_map.get(&c.chunk_id).copied().unwrap_or(0.0);
                RerankScore {
                    chunk_id: c.chunk_id.clone(),
                    normalized_score: s,
                    p_ge_3: s,
                    p_le_1: 1.0 - s,
                    bimodal_variance: None,
                    quarantined: false,
                    from_cloud: false,
                }
            })
            .collect();
        let resp = assemble_response(
            store,
            graph,
            &dedup_chunks,
            &scores,
            &[],
            &all_conflicts,
            &filter,
            limit,
            token_budget,
            QueryMeta {
                tier: "tier0_lexical".to_string(),
                reranker: "fts5_bm25".to_string(),
                cloud_rtts: 0,
                confidence_calibrated: false,
                vec_pending_docs: stats.vec_pending_docs,
                degraded: None,
                latency_ms: start.elapsed().as_millis() as u64,
                token_budget_used: 0,
            },
        )?;
        log_query_telemetry(telemetry, req, &resp);
        return Ok(resp);
    }

    // =========================================================================
    // Tier 1: Local Recall (<40 ms) = FTS5 + vec_chunks + vec_triples + CSR PPR
    // =========================================================================
    let mut queries = vec![req.query.clone()];
    for sq in req.subqueries.iter().take(4) {
        if !sq.trim().is_empty() {
            queries.push(sq.clone());
        }
    }

    let mut ranked_lists = Vec::new();
    for q in &queries {
        ranked_lists.push(store.search_fts(q, &filter, 24)?);
    }

    // Embed queries using official EmbeddingGemma 2 asymmetric task prompt within wakeup_budget_ms
    let is_code_query = looks_like_code_query(&req.query) || req.repo.is_some();
    let prompts: Vec<String> = queries
        .iter()
        .map(|q| {
            if is_code_query {
                EmbedTask::CodeQuery { query: q }.format_prompt()
            } else {
                EmbedTask::NoteQuery { query: q }.format_prompt()
            }
        })
        .collect();

    let dim = embedder.target_dim(stats.chunk_count);
    let mut degraded_embed: Option<String> = None;
    let mut candidate_triples = Vec::new();

    match embedder
        .embed_prompts(&prompts, dim, config.server.wakeup_budget_ms)
        .await?
    {
        EmbedOutcome::Ready(vecs) => {
            for qv in &vecs {
                ranked_lists.push(store.search_chunks_vector(qv, &filter, 24)?);
                let mut tr = store.search_triples_vector(qv, &filter, 30)?;
                candidate_triples.append(&mut tr);
            }
        }
        EmbedOutcome::WarmingTimeout => {
            degraded_embed = Some("embedder_warming".to_string());
        }
        EmbedOutcome::Unavailable { code, detail } => {
            tracing::warn!(
                code,
                detail = %detail,
                "embedder unavailable during query; falling back to lexical + graph"
            );
            degraded_embed = Some(code.to_string());
        }
    }

    // Deduplicate candidate triples by claim_key
    let mut seen_triples = HashSet::new();
    candidate_triples.retain(|st| seen_triples.insert(st.triple.claim_key.clone()));

    // Seed Dual-Node CSR PPR (<3 ms) from top lexical/vector docs AND Query-to-Triple entities!
    let snap = graph.snapshot();
    let mut ppr_seeds: Vec<(NodeId, f32)> = Vec::new();
    for list in &ranked_lists {
        for (rank, sc) in list.iter().take(6).enumerate() {
            let w = 1.0 / ((rank + 1) as f32);
            if let Some(id) = snap.get_node_id(&format!("doc:{}", sc.chunk.rel_path)) {
                ppr_seeds.push((id, w));
            }
            if let Some(id) = snap.get_node_id(&format!("chunk:{}", sc.chunk.chunk_id)) {
                ppr_seeds.push((id, w * 0.7));
            }
        }
    }
    for st in candidate_triples.iter().take(12) {
        let w = st.score.max(0.2);
        if let Some(id) = snap.get_node_id(&format!("claim:{}", st.triple.claim_key)) {
            ppr_seeds.push((id, w * 1.1));
        }
        if let Some(id) =
            snap.get_node_id(&format!("ent:{}", st.triple.subject.to_ascii_lowercase()))
        {
            ppr_seeds.push((id, w * 0.9));
        }
        if let Some(id) =
            snap.get_node_id(&format!("ent:{}", st.triple.object.to_ascii_lowercase()))
        {
            ppr_seeds.push((id, w * 0.9));
        }
    }

    let ppr_hop1 = if max_hops > 0 && !ppr_seeds.is_empty() {
        snap.personalized_pagerank(&ppr_seeds, as_of_epoch, 0.15, 20, 40)
    } else {
        Vec::new()
    };

    // Map PPR mass onto chunks (strictly enforcing SearchFilter so proposed/untrusted/expired docs never leak!)
    let mut ppr_chunk_scores: HashMap<String, f32> = HashMap::new();
    let mut ppr_injected_chunks = Vec::new();
    let mut doc_filter_cache: HashMap<String, Option<DocumentRecord>> = HashMap::new();
    for (node, mass) in &ppr_hop1 {
        if node.kind == NodeKind::Chunk {
            let cid = node.key.trim_start_matches("chunk:");
            if let Some(ch) = store.get_chunk(cid)? {
                let doc = doc_filter_cache
                    .entry(ch.rel_path.clone())
                    .or_insert_with(|| store.get_document(&ch.rel_path).ok().flatten());
                if chunk_matches_filter(&ch, doc.as_ref(), &filter) {
                    *ppr_chunk_scores.entry(cid.to_string()).or_insert(0.0) += *mass;
                    ppr_injected_chunks.push(kb_store::ScoredChunk {
                        chunk: ch,
                        score: *mass,
                    });
                }
            }
        } else if node.kind == NodeKind::Document
            && let Some(ref rel) = node.path
        {
            let doc_opt = doc_filter_cache
                .entry(rel.clone())
                .or_insert_with(|| store.get_document(rel).ok().flatten())
                .clone();
            if let Some(doc) = doc_opt
                && doc_matches_filter(&doc, &filter)
            {
                for ch in store.list_doc_chunks(&doc.doc_id)?.into_iter().take(2) {
                    if chunk_matches_filter(&ch, Some(&doc), &filter) {
                        *ppr_chunk_scores.entry(ch.chunk_id.clone()).or_insert(0.0) += *mass * 0.85;
                        ppr_injected_chunks.push(kb_store::ScoredChunk {
                            chunk: ch,
                            score: *mass * 0.85,
                        });
                    }
                }
            }
        }
    }
    if !ppr_injected_chunks.is_empty() {
        ranked_lists.push(ppr_injected_chunks);
    }

    let (mut fused_chunks, rrf_scores) = fuse_ranked_chunks(ranked_lists, &ppr_chunk_scores);

    // Adaptive K: K=8 code / K=12 standard / K=16 deep multi-hop
    let adaptive_k = if is_code_query {
        8
    } else if req.mode == QueryMode::Hybrid && max_hops >= 2 && !req.subqueries.is_empty() {
        16
    } else {
        12
    };
    fused_chunks.truncate(adaptive_k.max(limit));

    // Build RerankCandidate list with Rust-computed temporal buckets and defense-in-depth privacy fence
    let rerank_cands =
        build_rerank_candidates(&fused_chunks, &rrf_scores, &all_conflicts, &privacy_fence);

    // Pass `req.local_only` so `rerank_candidates` surfaces exact fail-closed degraded reasons
    // (`cloud_disabled`, `cloud_unverified_paid_tier`, `cloud_billing_paused`, `cloud_quota_or_cap`, `local_only`).
    let rtt1 = decisions
        .rerank_candidates(&req.query, &rerank_cands, req.local_only)
        .await?;
    let force_local =
        req.local_only || spend_blocked || decisions.cloud_gate_degraded_reason().is_some();

    // 5% Paid Shadow Calibration Sampler (Blueprint §5.3):
    // When cloud reranking succeeds, sample a deterministic fraction of queries to align
    // `S_local = sigmoid(a * z + b)` against continuous `S_cloud` via BCE in `.kb/telemetry.sqlite`.
    if rtt1.cloud_rtts > 0 && should_shadow_sample(&req.query, config.cloud.shadow_calibration_rate)
    {
        run_shadow_calibration_sample(
            &req.query,
            &rerank_cands,
            &rtt1.scores,
            decisions,
            telemetry,
        )
        .await;
    }

    let mut total_cloud_rtts = rtt1.cloud_rtts;
    let mut final_scores = rtt1.scores;
    let mut final_chunks = fused_chunks;
    let mut final_ppr = ppr_hop1;
    let mut tier_label = if force_local || rtt1.cloud_rtts == 0 {
        "tier0_local_hybrid".to_string()
    } else {
        "tier1_cloud_early_exit".to_string()
    };
    let mut degraded = degraded_embed.or(rtt1.degraded);
    let reranker_name = rtt1.reranker;
    let confidence_calibrated = rtt1.confidence_calibrated;

    // Check top-5 YAML conflict presence
    let top5_paths: HashSet<&str> = final_scores
        .iter()
        .take(5)
        .filter_map(|s| {
            final_chunks
                .iter()
                .find(|c| c.chunk_id == s.chunk_id)
                .map(|c| c.rel_path.as_str())
        })
        .collect();
    let has_top5_conflict = all_conflicts
        .iter()
        .any(|cf| top5_paths.contains(cf.path.as_str()));

    let early_exit_ok = if rtt1.cloud_rtts > 0 {
        passes_cloud_early_exit(&final_scores, has_top5_conflict, max_hops)
    } else {
        let top1 = final_scores
            .first()
            .map(|s| s.normalized_score)
            .unwrap_or(0.0);
        let top2 = final_scores.get(1).map(|s| s.normalized_score);
        LogisticCalibrator::passes_local_early_exit(top1, top2)
    };

    // =========================================================================
    // Tier 2: Conditional Deep Multi-Hop (Hard Ceiling: <= 3 Cloud RTTs total)
    // =========================================================================
    if !early_exit_ok && max_hops >= 2 && total_cloud_rtts < 3 {
        tier_label = "tier2_multihop".to_string();
        let mut hop2_seeds = ppr_seeds;

        // RTT 2 (optional): Packed Recognition Memory over 30–50 candidate triples
        // ZERO-EGRESS GUARD: strictly strip any triple originating from a `privacy: local_only`
        // OR `.kb/local_only.ignore`-fenced doc!
        let cloud_safe_triples: Vec<kb_core::ClaimTriple> = candidate_triples
            .iter()
            .filter(|st| {
                st.source_privacy != PrivacyLevel::LocalOnly
                    && !privacy_fence.is_local_only(&st.triple.source_path)
            })
            .map(|st| st.triple.clone())
            .collect();
        if !force_local && !cloud_safe_triples.is_empty() && total_cloud_rtts < 3 {
            let (selected_keys, rtts_used) = decisions
                .evaluate_recognition_memory(&req.query, &cloud_safe_triples, force_local)
                .await?;
            total_cloud_rtts = (total_cloud_rtts + rtts_used).min(3);
            for ck in selected_keys {
                if let Some(id) = snap.get_node_id(&format!("claim:{ck}")) {
                    hop2_seeds.push((id, 2.0));
                }
            }
        }

        // Reinforce seeds with top-3 Tier-1 reranked hits
        for s in final_scores.iter().take(3) {
            if let Some(ch) = final_chunks.iter().find(|c| c.chunk_id == s.chunk_id)
                && let Some(id) = snap.get_node_id(&format!("doc:{}", ch.rel_path))
            {
                hop2_seeds.push((id, 1.5 * s.normalized_score.max(0.2)));
            }
        }

        // Hop-2/3 CSR PPR (<3 ms), strictly filtered by SearchFilter
        let mut ppr_hop2 = snap.personalized_pagerank(&hop2_seeds, as_of_epoch, 0.12, 25, 50);
        let mut existing_ids: HashSet<String> =
            final_chunks.iter().map(|c| c.chunk_id.clone()).collect();
        let mut hop2_new_chunks = Vec::new();
        for (node, _mass) in &ppr_hop2 {
            if node.kind == NodeKind::Document
                && let Some(ref rel) = node.path
            {
                let doc_opt = doc_filter_cache
                    .entry(rel.clone())
                    .or_insert_with(|| store.get_document(rel).ok().flatten())
                    .clone();
                if let Some(doc) = doc_opt
                    && doc_matches_filter(&doc, &filter)
                {
                    for ch in store.list_doc_chunks(&doc.doc_id)?.into_iter().take(2) {
                        if chunk_matches_filter(&ch, Some(&doc), &filter)
                            && existing_ids.insert(ch.chunk_id.clone())
                        {
                            hop2_new_chunks.push(ch);
                        }
                    }
                }
            }
            if hop2_new_chunks.len() >= 8 {
                break;
            }
        }

        if !hop2_new_chunks.is_empty() && total_cloud_rtts < 3 {
            let hop2_rrf: HashMap<String, f32> = hop2_new_chunks
                .iter()
                .map(|c| (c.chunk_id.clone(), 0.5))
                .collect();
            let hop2_cands = build_rerank_candidates(
                &hop2_new_chunks,
                &hop2_rrf,
                &all_conflicts,
                &privacy_fence,
            );
            let hop2_res = decisions
                .rerank_candidates(&req.query, &hop2_cands, req.local_only)
                .await?;
            total_cloud_rtts = (total_cloud_rtts + hop2_res.cloud_rtts).min(3);
            if degraded.is_none() {
                degraded = hop2_res.degraded;
            }
            final_chunks.extend(hop2_new_chunks);
            final_scores.extend(hop2_res.scores);
            final_scores.sort_by(|a, b| {
                b.normalized_score
                    .partial_cmp(&a.normalized_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // Optional Phase 2b gate ONLY if cloud active, <=2 RTTs used so far, and below $8.00 soft brake
        // (Interactive local failover explicitly SKIPS local Phase 2b per blueprint!)
        // ZERO-EGRESS GUARD: NEVER send `privacy: local_only` or `.kb/local_only.ignore` chunk text to Phase 2b cloud gate!
        if !force_local && degraded.is_none() && total_cloud_rtts < 3 {
            let top_snips: Vec<String> = final_scores
                .iter()
                .take(4)
                .filter_map(|s| {
                    final_chunks
                        .iter()
                        .find(|c| {
                            c.chunk_id == s.chunk_id
                                && c.privacy != PrivacyLevel::LocalOnly
                                && !privacy_fence.is_local_only(&c.rel_path)
                        })
                        .map(|c| truncate_to_token_budget(&c.prose, 200))
                })
                .collect();
            if !top_snips.is_empty() {
                let (verdict, gate_rtts) = decisions
                    .evaluate_sufficiency_gate(&req.query, &top_snips)
                    .await?;
                total_cloud_rtts = (total_cloud_rtts + gate_rtts).min(3);
                if verdict == "b_needs_graph_hop" {
                    // Enrich compact frontier via one extra zero-RTT local CSR hop (<3 ms)
                    let extra_seeds: Vec<(NodeId, f32)> = final_scores
                        .iter()
                        .take(3)
                        .filter_map(|s| {
                            final_chunks
                                .iter()
                                .find(|c| c.chunk_id == s.chunk_id)
                                .and_then(|c| snap.get_node_id(&format!("doc:{}", c.rel_path)))
                                .map(|id| (id, s.normalized_score.max(0.3)))
                        })
                        .collect();
                    if !extra_seeds.is_empty() {
                        ppr_hop2 =
                            snap.personalized_pagerank(&extra_seeds, as_of_epoch, 0.10, 30, 50);
                    }
                }
            }
        }

        final_ppr = ppr_hop2;
    }

    let resp = assemble_response(
        store,
        graph,
        &final_chunks,
        &final_scores,
        &final_ppr,
        &all_conflicts,
        &filter,
        limit,
        token_budget,
        QueryMeta {
            tier: tier_label,
            reranker: reranker_name,
            cloud_rtts: total_cloud_rtts.min(3),
            confidence_calibrated,
            vec_pending_docs: stats.vec_pending_docs,
            degraded,
            latency_ms: start.elapsed().as_millis() as u64,
            token_budget_used: 0,
        },
    )?;

    log_query_telemetry(telemetry, req, &resp);
    Ok(resp)
}

/// Pure pre-rerank hybrid RRF recall (FTS5 + `vec_chunks` + `vec_triples` + CSR PPR)
/// used by the Phase-0 `kb bench --rerank-ab` harness to measure genuine reranker NDCG@10 lift.
pub async fn recall_hybrid_rrf(
    req: &QueryRequest,
    config: &KbConfig,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    embedder: &EmbedderBackend,
) -> KbResult<Vec<(ChunkRecord, f32)>> {
    let as_of_epoch = match req.as_of.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(
            parse_date_to_epoch(raw)
                .ok_or_else(|| KbError::BadRequest(format!("invalid `as_of` date `{raw}`")))?,
        ),
        _ => None,
    };
    let filter = SearchFilter {
        corpus_kind: None,
        trust_tier: req.trust_filter.as_deref().map(TrustTier::parse),
        privacy_only: None,
        include_proposed: req.include_proposed,
        include_deprecated: true,
        as_of_epoch,
        repo: req.repo.clone(),
        tags: req.tags.clone(),
    };
    let stats = store.stats()?;
    let dim = embedder.target_dim(stats.chunk_count);
    let mut ranked_lists = vec![store.search_fts(&req.query, &filter, 24)?];
    let is_code_query = looks_like_code_query(&req.query) || req.repo.is_some();
    let prompt = if is_code_query {
        EmbedTask::CodeQuery { query: &req.query }.format_prompt()
    } else {
        EmbedTask::NoteQuery { query: &req.query }.format_prompt()
    };
    match embedder
        .embed_prompts(&[prompt], dim, config.server.wakeup_budget_ms)
        .await?
    {
        EmbedOutcome::Ready(vecs) => {
            if let Some(qv) = vecs.first() {
                ranked_lists.push(store.search_chunks_vector(qv, &filter, 24)?);
            }
        }
        EmbedOutcome::WarmingTimeout => {}
        EmbedOutcome::Unavailable { code, detail } => {
            tracing::warn!(
                code,
                detail = %detail,
                "embedder unavailable during hybrid RRF recall; using lexical + graph only"
            );
        }
    }
    let snap = graph.snapshot();
    let mut seeds = Vec::new();
    for list in &ranked_lists {
        for (rank, sc) in list.iter().take(6).enumerate() {
            if let Some(id) = snap.get_node_id(&format!("doc:{}", sc.chunk.rel_path)) {
                seeds.push((id, 1.0 / ((rank + 1) as f32)));
            }
        }
    }
    let mut ppr_scores = HashMap::new();
    if req.max_hops > 0 && !seeds.is_empty() {
        for (node, mass) in snap.personalized_pagerank(&seeds, as_of_epoch, 0.15, 20, 25) {
            if node.kind == NodeKind::Chunk {
                ppr_scores.insert(node.key.trim_start_matches("chunk:").to_string(), mass);
            }
        }
    }
    let (chunks, rrf_map) = fuse_ranked_chunks(ranked_lists, &ppr_scores);
    let limit = req.limit.clamp(1, 20);
    Ok(chunks
        .into_iter()
        .take(limit)
        .map(|c| {
            let s = rrf_map.get(&c.chunk_id).copied().unwrap_or(0.0);
            (c, s)
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
async fn execute_tree_mode(
    req: &QueryRequest,
    store: &SqliteRetrievalStore,
    graph: &LiveGraph,
    decisions: &GeminiDecisionClient,
    spend: &Mutex<SpendLedger>,
    telemetry: &Mutex<TelemetryStore>,
    privacy_fence: &LocalOnlyPrivacyFence,
    filter: &SearchFilter,
    limit: usize,
    token_budget: usize,
    vec_pending_docs: usize,
    all_conflicts: &[TemporalConflict],
    start: Instant,
) -> KbResult<QueryResponse> {
    // Select up to 2 long docs (>= 4K tokens) matching SearchFilter, or fallback to filtered docs with headings
    let mut long_docs = store.list_long_docs_toc(4000, filter, 2)?;
    if long_docs.is_empty() {
        long_docs = store.list_long_docs_toc(1, filter, 2)?;
    }

    let mut chosen_chunks = Vec::new();
    let mut chosen_scores = Vec::new();
    let mut total_rtts = 0u8;
    let mut evaluated_docs = 0usize;
    let mut evaluated_local_only = 0usize;

    for (doc, headings) in &long_docs {
        evaluated_docs += 1;
        // ZERO-EGRESS GUARD: never send `privacy: local_only` or `.kb/local_only.ignore` doc ToC to cloud!
        let doc_local_only = req.local_only
            || doc.privacy == PrivacyLevel::LocalOnly
            || privacy_fence.is_local_only(&doc.rel_path);
        if doc_local_only {
            evaluated_local_only += 1;
        }
        let (scored_secs, rtts) = decisions
            .score_toc_sections(&req.query, &doc.rel_path, headings, doc_local_only)
            .await?;
        total_rtts = (total_rtts + rtts).min(3);

        let doc_chunks = store.list_doc_chunks(&doc.doc_id)?;
        for (h, sc) in scored_secs
            .into_iter()
            .filter(|(_, sc)| sc.is_finite() && *sc > 0.0)
            .take(limit)
        {
            if let Some(ch) = doc_chunks
                .iter()
                .find(|c| c.line_start <= h.line_end && c.line_end >= h.line_start)
                && !chosen_chunks
                    .iter()
                    .any(|x: &ChunkRecord| x.chunk_id == ch.chunk_id)
            {
                chosen_chunks.push(ch.clone());
                chosen_scores.push(RerankScore {
                    chunk_id: ch.chunk_id.clone(),
                    normalized_score: sc,
                    p_ge_3: sc,
                    p_le_1: 1.0 - sc,
                    bimodal_variance: None,
                    quarantined: false,
                    from_cloud: rtts > 0,
                });
            }
        }
    }

    chosen_scores.sort_by(|a, b| {
        b.normalized_score
            .partial_cmp(&a.normalized_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let tree_degraded = if total_rtts > 0 || evaluated_docs == 0 {
        None
    } else if req.local_only || evaluated_local_only == evaluated_docs {
        Some("local_only".to_string())
    } else if let Some(reason) = decisions.cloud_gate_degraded_reason() {
        Some(reason.to_string())
    } else if let Ok(st) = spend.lock().status() {
        if st.billing_paused {
            Some("cloud_billing_paused".to_string())
        } else if st.cloud_rerank_blocked() {
            Some("cloud_quota_or_cap".to_string())
        } else {
            None
        }
    } else {
        None
    };

    let resp = assemble_response(
        store,
        graph,
        &chosen_chunks,
        &chosen_scores,
        &[],
        all_conflicts,
        filter,
        limit,
        token_budget,
        QueryMeta {
            tier: "tier1_pageindex_tree".to_string(),
            reranker: if total_rtts > 0 {
                "gemini-decision-1:pageindex".to_string()
            } else {
                "local:pageindex_toc".to_string()
            },
            cloud_rtts: total_rtts,
            confidence_calibrated: total_rtts > 0,
            vec_pending_docs,
            degraded: tree_degraded,
            latency_ms: start.elapsed().as_millis() as u64,
            token_budget_used: 0,
        },
    )?;
    log_query_telemetry(telemetry, req, &resp);
    Ok(resp)
}

fn doc_matches_filter(doc: &DocumentRecord, filter: &SearchFilter) -> bool {
    if let Some(ck) = filter.corpus_kind
        && doc.corpus_kind != ck
    {
        return false;
    }
    if let Some(tt) = filter.trust_tier
        && doc.trust_tier != tt
    {
        return false;
    }
    if let Some(pr) = filter.privacy_only
        && doc.privacy != pr
    {
        return false;
    }
    if !filter.include_proposed && doc.status == DocStatus::Proposed {
        return false;
    }
    if !filter.include_deprecated
        && matches!(doc.status, DocStatus::Deprecated | DocStatus::Superseded)
    {
        return false;
    }
    if let Some(as_of) = filter.as_of_epoch {
        if let Some(until) = doc.valid_until_epoch
            && until < as_of
        {
            return false;
        }
        if let Some(from) = doc.valid_from_epoch
            && from > as_of
        {
            return false;
        }
    }
    if let Some(ref want_repo) = filter.repo
        && doc.repo.as_deref() != Some(want_repo.as_str())
    {
        return false;
    }
    if !filter.tags.is_empty()
        && !filter
            .tags
            .iter()
            .all(|req_t| doc.tags.iter().any(|t| t.eq_ignore_ascii_case(req_t)))
    {
        return false;
    }
    true
}

fn chunk_matches_filter(
    chunk: &ChunkRecord,
    doc: Option<&DocumentRecord>,
    filter: &SearchFilter,
) -> bool {
    if let Some(d) = doc
        && !doc_matches_filter(d, filter)
    {
        return false;
    }
    if let Some(ck) = filter.corpus_kind
        && chunk.corpus_kind != ck
    {
        return false;
    }
    if let Some(tt) = filter.trust_tier
        && chunk.trust_tier != tt
    {
        return false;
    }
    if let Some(pr) = filter.privacy_only
        && chunk.privacy != pr
    {
        return false;
    }
    if !filter.include_proposed && chunk.status == DocStatus::Proposed {
        return false;
    }
    if !filter.include_deprecated
        && matches!(chunk.status, DocStatus::Deprecated | DocStatus::Superseded)
    {
        return false;
    }
    if let Some(as_of) = filter.as_of_epoch {
        if let Some(until) = chunk.valid_until_epoch
            && until < as_of
        {
            return false;
        }
        if let Some(from) = chunk.valid_from_epoch
            && from > as_of
        {
            return false;
        }
    }
    true
}

fn should_shadow_sample(query: &str, rate: f32) -> bool {
    if rate <= 0.0 {
        return false;
    }
    if rate >= 1.0 {
        return true;
    }
    let h = blake3_bytes(query.as_bytes());
    let bucket = (u16::from_le_bytes([h[0], h[1]]) as f32) / 65535.0;
    bucket < rate
}

async fn run_shadow_calibration_sample(
    query: &str,
    rerank_cands: &[RerankCandidate],
    cloud_scores: &[RerankScore],
    decisions: &GeminiDecisionClient,
    telemetry: &Mutex<TelemetryStore>,
) {
    let cloud_by_id: HashMap<&str, f32> = cloud_scores
        .iter()
        .filter(|s| s.from_cloud && !s.quarantined)
        .map(|s| (s.chunk_id.as_str(), s.normalized_score))
        .collect();
    if cloud_by_id.is_empty() {
        return;
    }
    let local_cands: Vec<LocalCandidate> = rerank_cands
        .iter()
        .filter(|c| cloud_by_id.contains_key(c.chunk_id.as_str()))
        .map(|c| LocalCandidate {
            chunk_id: c.chunk_id.clone(),
            text: c.text.clone(),
            prior_score: c.prior_score,
        })
        .collect();
    if local_cands.is_empty() {
        return;
    }
    if let Ok(local_scores) = decisions
        .local_fallback()
        .score_candidates(query, &local_cands)
        .await
    {
        let mut recorded = false;
        {
            let guard = telemetry.lock();
            for ls in &local_scores {
                if let Some(&cloud_s) = cloud_by_id.get(ls.chunk_id.as_str()) {
                    let _ = guard.record_calibration_sample(ls.raw_score, cloud_s);
                    recorded = true;
                }
            }
            if recorded
                && let Ok(samples) = guard.load_calibration_samples(256)
                && samples.len() >= 10
            {
                let cal = LogisticCalibrator::fit(&samples);
                decisions.local_fallback().update_calibrator(cal);
            }
        }
    }
}

fn detect_stage0_exact_match(
    query: &str,
    store: &SqliteRetrievalStore,
    filter: &SearchFilter,
) -> KbResult<Vec<ChunkRecord>> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    // 1. Exact [[wikilink]]
    if q.starts_with("[[") && q.ends_with("]]") {
        let inner = q.trim_start_matches("[[").trim_end_matches("]]").trim();
        for cand in [
            inner.to_string(),
            format!("{inner}.md"),
            format!("wiki/{inner}.md"),
            format!("wiki/{inner}"),
        ] {
            if let Some(doc) = store.get_document(&cand)?
                && doc_matches_filter(&doc, filter)
            {
                return store.list_doc_chunks(&doc.doc_id);
            }
        }
    }
    // 2. Exact file path
    if (q.contains('/')
        || q.ends_with(".md")
        || q.ends_with(".rs")
        || q.ends_with(".ts")
        || q.ends_with(".py")
        || q.ends_with(".go"))
        && !q.contains(' ')
        && let Some(doc) = store.get_document(q)?
        && doc_matches_filter(&doc, filter)
    {
        return store.list_doc_chunks(&doc.doc_id);
    }
    // 3. Exact single-token code symbol
    if !q.contains(' ')
        && q.len() >= 3
        && q.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':')
    {
        let sym_name = q.rsplit("::").next().unwrap_or(q);
        let syms = store.find_exact_symbol(sym_name, 5)?;
        if !syms.is_empty() {
            let mut out = Vec::new();
            for s in syms {
                if let Some(doc) = store.get_document(&s.rel_path)? {
                    if !doc_matches_filter(&doc, filter) {
                        continue;
                    }
                    let chunks = store.list_doc_chunks(&doc.doc_id)?;
                    if let Some(ch) = chunks
                        .into_iter()
                        .find(|c| c.line_start <= s.line_end && c.line_end >= s.line_start)
                    {
                        out.push(ch);
                    }
                }
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }
    }
    Ok(Vec::new())
}

fn looks_like_code_query(q: &str) -> bool {
    q.contains("::")
        || q.contains("->")
        || q.contains("fn ")
        || q.contains("struct ")
        || q.contains("impl ")
        || q.contains("function ")
        || q.contains(".rs")
        || q.contains(".ts")
        || q.contains(".py")
        || q.contains(".go")
        || q.split_whitespace().any(|w| {
            w.contains('_')
                || (w.chars().any(|c| c.is_lowercase()) && w.chars().any(|c| c.is_uppercase()))
        })
}

fn fuse_ranked_chunks(
    lists: Vec<Vec<kb_store::ScoredChunk>>,
    ppr_boosts: &HashMap<String, f32>,
) -> (Vec<ChunkRecord>, HashMap<String, f32>) {
    let k = 60.0f32;
    let mut rrf: HashMap<String, f32> = HashMap::new();
    let mut chunks_by_id: HashMap<String, ChunkRecord> = HashMap::new();

    for list in lists {
        for (rank, sc) in list.into_iter().enumerate() {
            let add = 1.0 / (k + (rank as f32) + 1.0);
            *rrf.entry(sc.chunk.chunk_id.clone()).or_insert(0.0) += add;
            chunks_by_id
                .entry(sc.chunk.chunk_id.clone())
                .or_insert(sc.chunk);
        }
    }
    for (cid, mass) in ppr_boosts {
        if chunks_by_id.contains_key(cid) {
            *rrf.entry(cid.clone()).or_insert(0.0) += mass * 0.15;
        }
    }

    let max_rrf = rrf.values().copied().fold(0.0f32, f32::max).max(1e-6);
    for v in rrf.values_mut() {
        *v = (*v / max_rrf).clamp(0.0, 1.0);
    }

    let mut ordered: Vec<(String, f32)> = rrf.iter().map(|(k, &v)| (k.clone(), v)).collect();
    ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let chunks = ordered
        .into_iter()
        .filter_map(|(id, _)| chunks_by_id.remove(&id))
        .collect();
    (chunks, rrf)
}

fn build_rerank_candidates(
    chunks: &[ChunkRecord],
    rrf_scores: &HashMap<String, f32>,
    conflicts: &[TemporalConflict],
    privacy_fence: &LocalOnlyPrivacyFence,
) -> Vec<RerankCandidate> {
    let now_ts = Utc::now().timestamp();
    let conflict_paths: HashSet<&str> = conflicts.iter().map(|c| c.path.as_str()).collect();
    chunks
        .iter()
        .map(|c| {
            let temporal_bucket = if c.status == DocStatus::Superseded
                || conflict_paths.contains(c.rel_path.as_str())
            {
                "SUPERSEDED".to_string()
            } else if c.status == DocStatus::Deprecated {
                "DEPRECATED".to_string()
            } else if c.valid_until_epoch.is_some_and(|u| u < now_ts) {
                "EXPIRED".to_string()
            } else if let Some(from) = c.valid_from_epoch {
                let age_days = (now_ts - from) / 86_400;
                if age_days <= 90 {
                    "NEWER_BY_90D".to_string()
                } else {
                    "ACTIVE".to_string()
                }
            } else {
                "ACTIVE".to_string()
            };
            let effective_privacy = privacy_fence.effective_privacy(&c.rel_path, c.privacy);
            RerankCandidate {
                chunk_id: c.chunk_id.clone(),
                doc_id: c.doc_id.clone(),
                rel_path: c.rel_path.clone(),
                section_path: c.section_path.clone(),
                text: c.prose.clone(),
                prior_score: rrf_scores.get(&c.chunk_id).copied().unwrap_or(0.5),
                status: c.status,
                trust_tier: c.trust_tier,
                privacy: effective_privacy,
                temporal_bucket,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn assemble_response(
    store: &SqliteRetrievalStore,
    _graph: &LiveGraph,
    chunks: &[ChunkRecord],
    scores: &[RerankScore],
    ppr_nodes: &[(kb_store::NodeMeta, f32)],
    all_conflicts: &[TemporalConflict],
    filter: &SearchFilter,
    limit: usize,
    token_budget: usize,
    mut meta: QueryMeta,
) -> KbResult<QueryResponse> {
    let chunk_map: HashMap<&str, &ChunkRecord> =
        chunks.iter().map(|c| (c.chunk_id.as_str(), c)).collect();
    let mut doc_cache: HashMap<String, Option<DocumentRecord>> = HashMap::new();

    let mut hits = Vec::new();
    let mut returned_paths: HashSet<String> = HashSet::new();
    let mut used_tokens = 0usize;

    for (idx, sc) in scores.iter().take(limit).enumerate() {
        let Some(&ch) = chunk_map.get(sc.chunk_id.as_str()) else {
            continue;
        };
        let doc_opt = doc_cache
            .entry(ch.rel_path.clone())
            .or_insert_with(|| store.get_document(&ch.rel_path).ok().flatten())
            .clone();
        let l0 = doc_opt
            .as_ref()
            .map(|d| d.l0_abstract.clone())
            .unwrap_or_else(|| truncate_to_token_budget(&ch.prose, 40));

        // Progressive L0 -> L1 -> L2 disclosure bounded strictly by `token_budget`
        let remaining = token_budget.saturating_sub(used_tokens);
        let (level, content) = if idx < 3 && remaining >= 120 {
            let max_t = (remaining / (3 - idx).max(1)).max(120);
            ("L2", truncate_to_token_budget(&ch.prose, max_t))
        } else if idx < 7 && remaining >= 60 {
            (
                "L1",
                format_l1_snippet(&ch.section_path, &ch.prose, 120.min(remaining)),
            )
        } else {
            (
                "L0",
                truncate_to_token_budget(&l0, 60.min(remaining.max(30))),
            )
        };
        used_tokens += estimate_tokens(&content);
        returned_paths.insert(ch.rel_path.clone());

        hits.push(QueryHit {
            chunk_id: ch.chunk_id.clone(),
            doc_id: ch.doc_id.clone(),
            path: ch.rel_path.clone(),
            section: ch.section_path.clone(),
            line_start: ch.line_start,
            line_end: ch.line_end,
            score: sc.normalized_score,
            disclosure_level: level.to_string(),
            l0_abstract: l0,
            content,
            trust_tier: ch.trust_tier.as_str().to_string(),
            status: ch.status.as_str().to_string(),
            hash: doc_opt
                .as_ref()
                .map(|d| d.content_hash.clone())
                .unwrap_or_else(|| ch.content_hash.clone()),
            bimodal_variance: sc.bimodal_variance,
            quarantined: sc.quarantined,
        });
    }

    // Relevant temporal conflicts for returned paths
    let conflicts: Vec<TemporalConflict> = all_conflicts
        .iter()
        .filter(|cf| returned_paths.contains(&cf.path))
        .cloned()
        .collect();

    // Compact Frontier Handles: <=5 ppr_next, <=5 l1_toc (>4K tokens), <=4 lsp_hints (NEVER untrusted_external!)
    let mut ppr_next = Vec::new();
    for (node, score) in ppr_nodes {
        if let Some(ref p) = node.path
            && returned_paths.contains(p)
        {
            continue;
        }
        ppr_next.push(FrontierPprNode {
            node_id: node.key.clone(),
            label: node.label.clone(),
            path: node.path.clone(),
            score: *score,
        });
        if ppr_next.len() >= 5 {
            break;
        }
    }

    let mut l1_toc = Vec::new();
    for (doc, headings) in store.list_long_docs_toc(4000, filter, 5)? {
        let mut top_headings: Vec<String> = headings
            .iter()
            .filter(|h| h.level <= 2)
            .take(6)
            .map(|h| h.disambiguated_path.clone())
            .collect();
        if top_headings.is_empty() {
            top_headings = headings
                .into_iter()
                .take(6)
                .map(|h| h.disambiguated_path)
                .collect();
        }
        l1_toc.push(FrontierTocStub {
            path: doc.rel_path,
            token_count: doc.token_count,
            top_headings,
        });
    }

    let mut lsp_hints = Vec::new();
    for h in &hits {
        if h.trust_tier == TrustTier::UntrustedExternal.as_str() {
            // Blueprint security rule: untrusted_external notes are BARRED from generating lsp_hints!
            continue;
        }
        if let Some(ch) = chunk_map.get(h.chunk_id.as_str())
            && ch.corpus_kind == CorpusKind::Code
        {
            for sym in store.list_doc_symbols(&ch.rel_path)? {
                if sym.line_start <= ch.line_end && sym.line_end >= ch.line_start {
                    lsp_hints.push(FrontierLspHint {
                        path: ch.rel_path.clone(),
                        symbol: sym.name,
                        line: sym.line_start,
                        suggested_op: "callHierarchy/incomingCalls+references".to_string(),
                    });
                    if lsp_hints.len() >= 4 {
                        break;
                    }
                }
            }
        }
        if lsp_hints.len() >= 4 {
            break;
        }
    }

    meta.token_budget_used = used_tokens;
    Ok(QueryResponse {
        hits,
        conflicts,
        frontier: FrontierHandles {
            ppr_next,
            l1_toc,
            lsp_hints,
        },
        meta,
    })
}

fn format_l1_snippet(section_path: &str, prose: &str, max_tokens: usize) -> String {
    let section = section_path.trim();
    if section.is_empty() {
        return truncate_to_token_budget(prose, max_tokens);
    }
    let trimmed = prose.trim_start();
    let (first_line, rest) = match trimmed.split_once('\n') {
        Some((first, rest)) => (first.trim(), rest),
        None => (trimmed.trim(), ""),
    };
    let norm = parse_atx_heading(first_line)
        .map(|(level, title)| format!("{} {title}", "#".repeat(level as usize)));

    if first_line == section || norm.as_deref() == Some(section) {
        return truncate_to_token_budget(trimmed, max_tokens);
    }
    if let Some(ref heading) = norm
        && section
            .strip_suffix(heading.as_str())
            .is_some_and(|prefix| prefix.ends_with(" > "))
    {
        let body = rest.trim_start_matches(['\r', '\n']);
        if body.trim().is_empty() {
            return truncate_to_token_budget(section, max_tokens);
        }
        return truncate_to_token_budget(&format!("{section}\n{body}"), max_tokens);
    }

    truncate_to_token_budget(&format!("{section}\n{prose}"), max_tokens)
}

fn log_query_telemetry(
    telemetry: &Mutex<TelemetryStore>,
    req: &QueryRequest,
    resp: &QueryResponse,
) {
    let ev = QueryTelemetryEvent {
        query_hash: blake3_hex(req.query.as_bytes()),
        mode: format!("{:?}", req.mode).to_ascii_lowercase(),
        tier: resp.meta.tier.clone(),
        reranker: resp.meta.reranker.clone(),
        cloud_rtts: resp.meta.cloud_rtts,
        degraded: resp.meta.degraded.clone(),
        hit_count: resp.hits.len(),
        latency_ms: resp.meta.latency_ms,
        top_paths: resp.hits.iter().take(5).map(|h| h.path.clone()).collect(),
    };
    let _ = telemetry.lock().log_query(&ev);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use kb_core::{KbConfig, QueryMode, SpendLedger, TelemetryStore};
    use kb_models::{
        CreateDecisionRequest, DecisionTransport, DeterministicHashEmbedder, EmbedderBackend,
        ExtractionTransport, ExtractionTransportFuture, GeminiDecisionClient,
        LexicalFallbackReranker, LocalRerankerEngine, LogisticCalibrator, SelectiveExtractor,
        TransportFuture,
    };
    use kb_store::{LiveGraph, SqliteRetrievalStore};
    use parking_lot::Mutex;
    use tempfile::TempDir;

    use super::*;
    use crate::indexer::reindex_vault;

    struct RecordingMockTransport {
        seen: Mutex<Vec<CreateDecisionRequest>>,
    }

    impl RecordingMockTransport {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl DecisionTransport for RecordingMockTransport {
        fn post_decision_json<'a>(
            &'a self,
            _url: &'a str,
            _api_key: &'a str,
            body: &'a CreateDecisionRequest,
            _timeout: Duration,
        ) -> TransportFuture<'a> {
            self.seen.lock().push(body.clone());
            // Reply with valid answers for whatever questions were asked
            let mut answers = serde_json::Map::new();
            for (k, q) in &body.questions {
                match q {
                    kb_models::DecisionQuestion::Score { .. } => {
                        // Return score 2.2 so early-exit misses and forces Tier 2 (Recognition Memory + Phase 2b)!
                        answers.insert(
                            k.clone(),
                            serde_json::json!({
                                "type": "score",
                                "score": 2.2,
                                "confidence": 0.55,
                                "probabilities": {"0": 0.05, "1": 0.15, "2": 0.55, "3": 0.20, "4": 0.05}
                            }),
                        );
                    }
                    kb_models::DecisionQuestion::Noul { .. } => {
                        answers.insert(
                            k.clone(),
                            serde_json::json!({"type": "noul", "noul": 0.80, "confidence": 0.80}),
                        );
                    }
                    kb_models::DecisionQuestion::Choice { .. } => {
                        answers.insert(
                            k.clone(),
                            serde_json::json!({
                                "type": "choice",
                                "choice": "b_needs_graph_hop",
                                "confidence": 0.78,
                                "probabilities": {"a_sufficient": 0.15, "b_needs_graph_hop": 0.78, "c_conflict_unresolved": 0.07}
                            }),
                        );
                    }
                }
            }
            let payload = serde_json::json!({
                "answers": answers,
                "usage": {"total_input_tokens": 500}
            })
            .to_string();
            Box::pin(async move { Ok((200, payload)) })
        }
    }

    #[tokio::test]
    async fn local_only_docs_never_egress_in_tier2_or_tree_and_shadow_calibration_runs() {
        let dir = TempDir::new().unwrap();
        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.cloud.enabled = true;
        cfg.cloud.paid_tier_verified = true;
        cfg.cloud.api_key_keychain_service = None;
        cfg.cloud.shadow_calibration_rate = 1.0; // Force shadow calibration in test

        std::fs::create_dir_all(dir.path().join("wiki")).unwrap();
        // Long (>400 words) local_only secret doc with extractable triple and unique secret markers!
        let secret_filler = "distributed graph storage blueprint notes ".repeat(110);
        std::fs::write(
            dir.path().join("wiki/top-secret.md"),
            format!(
                "---\ntitle: Secret Project\ntype: adr\nstatus: active\nprivacy: local_only\n---\n# Secret Vault Blueprint\nSecretAlpha uses SecretCipherPayload.\nTOP_SECRET_PAYLOAD_999\n{secret_filler}\n"
            ),
        )
        .unwrap();
        // Standard public doc so cloud calls DO execute and can be inspected
        let pub_filler = "public distributed graph storage notes ".repeat(110);
        std::fs::write(
            dir.path().join("wiki/public-arch.md"),
            format!(
                "---\ntitle: Public Architecture\ntype: adr\nstatus: active\nprivacy: standard\n---\n# Public Graph Storage\nPublicEngine uses SqliteWal.\nSee [[top-secret]] for appendix.\n{pub_filler}\n"
            ),
        )
        .unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let telemetry = Mutex::new(TelemetryStore::open(&cfg.telemetry_db_path()).unwrap());
        let embedder =
            EmbedderBackend::DeterministicLocal(Arc::new(DeterministicHashEmbedder::new(512)));
        let extractor = SelectiveExtractor::new(
            cfg.cloud.clone(),
            spend.clone(),
            cfg.extraction_cache_path(),
        );
        reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();

        let transport = RecordingMockTransport::new();
        let decisions = GeminiDecisionClient::new(
            cfg.cloud.clone(),
            spend.clone(),
            LocalRerankerEngine::LexicalFallback(Arc::new(LexicalFallbackReranker::new(
                LogisticCalibrator::default(),
            ))),
        )
        .with_transport(transport.clone())
        .with_api_key("test-paid-key".into());

        // 1. Standard hybrid multi-hop query matching both docs (triggers Tier 1 + Tier 2 Recognition Memory + Phase 2b)
        let resp = execute_query(
            &QueryRequest {
                query: "distributed graph storage PublicEngine SqliteWal".into(),
                mode: QueryMode::Hybrid,
                max_hops: 2,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert!(resp.meta.cloud_rtts >= 1 && resp.meta.cloud_rtts <= 3);
        assert!(
            resp.hits.iter().any(|h| h.path == "wiki/top-secret.md"),
            "local_only doc should still be retrieved via local fallback"
        );

        // 2. Tree mode query across both docs
        let _tree = execute_query(
            &QueryRequest {
                query: "Graph Storage Blueprint".into(),
                mode: QueryMode::Tree,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();

        // CRITICAL INVARIANT: ZERO requests sent to cloud transport may EVER contain `TOP_SECRET_PAYLOAD_999`,
        // `SecretCipherPayload`, `Secret Vault Blueprint`, or `top-secret.md`!
        let requests = transport.seen.lock().clone();
        assert!(
            !requests.is_empty(),
            "expected cloud requests on standard doc"
        );
        for req in &requests {
            assert!(
                !req.input.contains("TOP_SECRET_PAYLOAD_999"),
                "PRIVACY LEAK: local_only body leaked to cloud: {}",
                req.input
            );
            assert!(
                !req.input.contains("SecretCipherPayload"),
                "PRIVACY LEAK: local_only triple leaked to cloud: {}",
                req.input
            );
            assert!(
                !req.input.contains("Secret Vault Blueprint"),
                "PRIVACY LEAK: local_only ToC leaked to cloud: {}",
                req.input
            );
            assert!(
                !req.input.contains("top-secret.md"),
                "PRIVACY LEAK: local_only path leaked to cloud: {}",
                req.input
            );
        }

        // Shadow calibration sampler MUST have persisted samples into telemetry.sqlite!
        let cal_samples = telemetry.lock().load_calibration_samples(100).unwrap();
        assert!(!cal_samples.is_empty());
    }

    struct RecordingExtractionTransport {
        seen_bodies: Mutex<Vec<String>>,
    }

    impl RecordingExtractionTransport {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen_bodies: Mutex::new(Vec::new()),
            })
        }
    }

    impl ExtractionTransport for RecordingExtractionTransport {
        fn post_generate_content<'a>(
            &'a self,
            _url: &'a str,
            _api_key: &'a str,
            body: &'a serde_json::Value,
        ) -> ExtractionTransportFuture<'a> {
            self.seen_bodies.lock().push(body.to_string());
            let resp = serde_json::json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"[{"subject":"PublicEngine","predicate":"uses","object":"SqliteWal","confidence":0.92}]"#
                        }]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 420,
                    "candidatesTokenCount": 32
                }
            })
            .to_string();
            Box::pin(async move { Ok((200, resp)) })
        }
    }

    #[tokio::test]
    async fn local_only_ignore_fence_blocks_secrets_and_custom_patterns_from_cloud_egress() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        assert!(
            cfg.local_only_ignore_path().is_file(),
            "BrainEngine::init_vault must seed .kb/local_only.ignore"
        );
        let seeded = std::fs::read_to_string(cfg.local_only_ignore_path()).unwrap();
        for pat in ["secrets/**", "private/**", ".env*", "*.key", "*.pem"] {
            assert!(seeded.contains(pat), "missing default pattern `{pat}`");
        }

        cfg.cloud.enabled = true;
        cfg.cloud.paid_tier_verified = true;
        cfg.cloud.api_key_keychain_service = None;

        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::create_dir_all(dir.path().join("private")).unwrap();

        // 1. Adversarial note at `secrets/api-notes.md` with NO `privacy:` frontmatter (>400 words, type: adr)
        //    Largest token count so `execute_tree_mode` (`take(2)`) is guaranteed to evaluate it alongside `wiki/public-arch.md`.
        let biggest_secret_filler = "credential gateway rotation blueprint notes ".repeat(140);
        let secret_filler = "credential gateway rotation blueprint notes ".repeat(100);
        std::fs::write(
            dir.path().join("secrets/api-notes.md"),
            format!(
                "---\ntitle: API Notes\ntype: adr\nstatus: active\n---\n# Secret Rotation Vault Heading\nSecretGateway uses VaultMasterKey.\nSECRET_API_TOKEN_XYZ_999\n{biggest_secret_filler}\n"
            ),
        )
        .unwrap();

        // 2. Note at `private/override-attempt.md` explicitly declaring `privacy: standard` — MUST STILL be forced LocalOnly!
        std::fs::write(
            dir.path().join("private/override-attempt.md"),
            format!(
                "---\ntitle: Private Override\ntype: adr\nstatus: active\nprivacy: standard\n---\n# Private Journal\nPrivateVault uses HiddenPassphrase.\nPRIVATE_OVERRIDE_SECRET_777\n{secret_filler}\n"
            ),
        )
        .unwrap();

        // 3. Code file inside `secrets/creds.rs` — MUST ALSO be forced LocalOnly!
        std::fs::write(
            dir.path().join("secrets/creds.rs"),
            "pub fn load_secret_key() -> &'static str { \"SECRET_RUST_KEY_555\" }\n",
        )
        .unwrap();

        // 4. Note initially standard, later fenced via `.kb/local_only.ignore` WITHOUT reindexing (defense-in-depth!)
        std::fs::write(
            dir.path().join("wiki/post-index-fenced.md"),
            format!(
                "---\ntitle: Post Index Fenced\ntype: adr\nstatus: active\nprivacy: standard\n---\n# Post Index Secret\nPOST_INDEX_FENCED_SECRET_444\n{secret_filler}\n"
            ),
        )
        .unwrap();

        // 5. Public note so cloud extraction and cloud reranking DO execute and prove mocks are active
        let pub_filler = "public credential gateway architecture blueprint ".repeat(120);
        std::fs::write(
            dir.path().join("wiki/public-arch.md"),
            format!(
                "---\ntitle: Public Architecture\ntype: adr\nstatus: active\nprivacy: standard\n---\n# Public Gateway\nPublicEngine uses SqliteWal.\nSee [[secrets/api-notes]] and [[private/override-attempt]].\n{pub_filler}\n"
            ),
        )
        .unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let telemetry = Mutex::new(TelemetryStore::open(&cfg.telemetry_db_path()).unwrap());
        let embedder =
            EmbedderBackend::DeterministicLocal(Arc::new(DeterministicHashEmbedder::new(512)));

        let ext_transport = RecordingExtractionTransport::new();
        let extractor = SelectiveExtractor::new(
            cfg.cloud.clone(),
            spend.clone(),
            cfg.extraction_cache_path(),
        )
        .with_transport(ext_transport.clone())
        .with_api_key("verified-paid-key".into())
        .with_privacy_fence_path(cfg.local_only_ignore_path());

        reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();

        // Indexing MUST force PrivacyLevel::LocalOnly on secrets/api-notes.md, private/override-attempt.md, secrets/creds.rs
        assert_eq!(
            store
                .get_document("secrets/api-notes.md")
                .unwrap()
                .unwrap()
                .privacy,
            PrivacyLevel::LocalOnly
        );
        assert_eq!(
            store
                .get_document("private/override-attempt.md")
                .unwrap()
                .unwrap()
                .privacy,
            PrivacyLevel::LocalOnly
        );
        assert_eq!(
            store
                .get_document("secrets/creds.rs")
                .unwrap()
                .unwrap()
                .privacy,
            PrivacyLevel::LocalOnly
        );
        assert_eq!(
            store
                .get_document("wiki/public-arch.md")
                .unwrap()
                .unwrap()
                .privacy,
            PrivacyLevel::Standard
        );

        // Extraction transport MUST have fired for public docs, NEVER for secrets/ or private/!
        let ext_calls = ext_transport.seen_bodies.lock().clone();
        assert!(
            !ext_calls.is_empty(),
            "expected cloud extraction on public docs"
        );
        for payload in &ext_calls {
            assert!(!payload.contains("SECRET_API_TOKEN_XYZ_999"));
            assert!(!payload.contains("VaultMasterKey"));
            assert!(!payload.contains("PRIVATE_OVERRIDE_SECRET_777"));
            assert!(!payload.contains("HiddenPassphrase"));
        }

        // Now add `wiki/post-index-fenced.md` to `.kb/local_only.ignore` WITHOUT reindexing!
        // Defense-in-depth at query time MUST still prevent it from egressing!
        std::fs::write(
            cfg.local_only_ignore_path(),
            format!("{seeded}wiki/post-index-fenced.md\n"),
        )
        .unwrap();

        let dec_transport = RecordingMockTransport::new();
        let decisions = GeminiDecisionClient::new(
            cfg.cloud.clone(),
            spend.clone(),
            LocalRerankerEngine::LexicalFallback(Arc::new(LexicalFallbackReranker::new(
                LogisticCalibrator::default(),
            ))),
        )
        .with_transport(dec_transport.clone())
        .with_api_key("verified-paid-key".into())
        .with_privacy_fence_path(cfg.local_only_ignore_path());

        let hybrid = execute_query(
            &QueryRequest {
                query: "credential gateway rotation blueprint PublicEngine".into(),
                mode: QueryMode::Hybrid,
                max_hops: 2,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert!(hybrid.meta.cloud_rtts >= 1);
        assert!(
            hybrid.hits.iter().any(|h| h.path == "secrets/api-notes.md"),
            "secrets/api-notes.md should still be searchable locally"
        );

        let _tree = execute_query(
            &QueryRequest {
                query: "Gateway Rotation Blueprint".into(),
                mode: QueryMode::Tree,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();

        let dec_reqs = dec_transport.seen.lock().clone();
        assert!(
            !dec_reqs.is_empty(),
            "expected cloud requests on public doc"
        );
        for req in &dec_reqs {
            for forbidden in [
                "SECRET_API_TOKEN_XYZ_999",
                "VaultMasterKey",
                "Secret Rotation Vault Heading",
                "secrets/api-notes.md",
                "PRIVATE_OVERRIDE_SECRET_777",
                "HiddenPassphrase",
                "private/override-attempt.md",
                "SECRET_RUST_KEY_555",
                "secrets/creds.rs",
                "POST_INDEX_FENCED_SECRET_444",
                "wiki/post-index-fenced.md",
            ] {
                assert!(
                    !req.input.contains(forbidden),
                    "PRIVACY FENCE LEAK (`{forbidden}`) sent to Google Cloud: {}",
                    req.input
                );
            }
        }
    }

    #[tokio::test]
    async fn unverified_paid_tier_in_execute_query_fails_closed_with_zero_egress() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = true;
        cfg.cloud.paid_tier_verified = false;
        cfg.cloud.api_key_keychain_service = None;

        std::fs::write(
            dir.path().join("wiki/public.md"),
            "---\ntitle: Public Doc\ntype: note\nstatus: active\n---\n# Architecture\nUnified SQLite WAL architecture.\n",
        )
        .unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let telemetry = Mutex::new(TelemetryStore::open(&cfg.telemetry_db_path()).unwrap());
        let embedder =
            EmbedderBackend::DeterministicLocal(Arc::new(DeterministicHashEmbedder::new(512)));
        let extractor = SelectiveExtractor::new(
            cfg.cloud.clone(),
            spend.clone(),
            cfg.extraction_cache_path(),
        );
        reindex_vault(&cfg, &store, &graph, &embedder, &extractor)
            .await
            .unwrap();

        let transport = RecordingMockTransport::new();
        let decisions = GeminiDecisionClient::new(
            cfg.cloud.clone(),
            spend.clone(),
            LocalRerankerEngine::LexicalFallback(Arc::new(LexicalFallbackReranker::new(
                LogisticCalibrator::default(),
            ))),
        )
        .with_transport(transport.clone())
        .with_api_key("unverified-key".into());

        let hybrid = execute_query(
            &QueryRequest {
                query: "Unified SQLite WAL".into(),
                mode: QueryMode::Hybrid,
                max_hops: 2,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert_eq!(hybrid.meta.cloud_rtts, 0);
        assert_eq!(
            hybrid.meta.degraded.as_deref(),
            Some("cloud_unverified_paid_tier")
        );

        let tree = execute_query(
            &QueryRequest {
                query: "Architecture".into(),
                mode: QueryMode::Tree,
                local_only: false,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert_eq!(tree.meta.cloud_rtts, 0);
        assert_eq!(
            tree.meta.degraded.as_deref(),
            Some("cloud_unverified_paid_tier")
        );
        assert_eq!(transport.seen.lock().len(), 0);
    }

    #[test]
    fn l1_snippet_formatting_avoids_duplicate_headings() {
        // 1. Top-level heading already starts prose -> no duplication
        assert_eq!(
            format_l1_snippet("# Recovery", "# Recovery\n\nRun `kb reindex`.", 120),
            "# Recovery\n\nRun `kb reindex`."
        );
        // 2. Top-level heading with extra whitespace / closing hashes
        assert_eq!(
            format_l1_snippet("# Recovery", "#  Recovery ##\nSteps here.", 120),
            "#  Recovery ##\nSteps here."
        );
        // 3. Nested heading path -> keeps disambiguated path once without repeating leaf heading
        assert_eq!(
            format_l1_snippet(
                "# Operations > ## Recovery",
                "## Recovery\n\nRestore from SQLite.",
                120
            ),
            "# Operations > ## Recovery\nRestore from SQLite."
        );
        // 4. Nested heading-only chunk -> emits section path once
        assert_eq!(
            format_l1_snippet("# Operations > ## Recovery", "## Recovery", 120),
            "# Operations > ## Recovery"
        );
        // 5. Continuation chunk without leading heading -> prepends section path
        assert_eq!(
            format_l1_snippet("# Recovery", "Continuation paragraph.", 120),
            "# Recovery\nContinuation paragraph."
        );
        // 6. Code chunk -> prepends symbol section path
        assert_eq!(
            format_l1_snippet("repos/core/csr.rs::run", "pub fn run() {}", 120),
            "repos/core/csr.rs::run\npub fn run() {}"
        );
        // 7. Empty section path -> returns prose directly without leading newline
        assert_eq!(
            format_l1_snippet("", "Plain body text.", 120),
            "Plain body text."
        );
        // 8. Heading containing ` > ` must NOT strip matching plain body line on continuation chunk
        assert_eq!(
            format_l1_snippet("# Compare A > B", "B\nMore comparison text.", 120),
            "# Compare A > B\nB\nMore comparison text."
        );
        // 9. Nested heading whose own title contains ` > ` must NOT duplicate the leaf heading
        assert_eq!(
            format_l1_snippet(
                "# Section > ## Compare A > B",
                "## Compare A > B\nDetails here.",
                120
            ),
            "# Section > ## Compare A > B\nDetails here."
        );
        // 10. Top-level heading containing ` > ` preserves prose verbatim
        assert_eq!(
            format_l1_snippet("# Compare A > B", "# Compare A > B\n\nBody text.", 120),
            "# Compare A > B\n\nBody text."
        );
        // 11. CRLF heading deduplication
        assert_eq!(
            format_l1_snippet(
                "# Operations > ## Recovery",
                "## Recovery\r\n\r\nRestore steps.",
                120
            ),
            "# Operations > ## Recovery\nRestore steps."
        );
        // 12. Nested heading followed only by whitespace lines -> no trailing blank line
        assert_eq!(
            format_l1_snippet("# Operations > ## Recovery", "## Recovery\n   \n\t  ", 120),
            "# Operations > ## Recovery"
        );
        // 13. Nested heading followed by indented body -> preserves indentation
        assert_eq!(
            format_l1_snippet(
                "# Operations > ## Recovery",
                "## Recovery\n  indented step",
                120
            ),
            "# Operations > ## Recovery\n  indented step"
        );
    }

    #[tokio::test]
    async fn l1_disclosure_hits_do_not_duplicate_heading_and_tree_mode_omits_zero_score_siblings() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        let engine = crate::BrainEngine::open(cfg, true).unwrap();

        // Create 5 notes sharing "Recovery" so query returns >=4 hits and exercises L1 disclosure (idx=3..4)
        for i in 1..=5 {
            std::fs::write(
                dir.path().join(format!("wiki/recovery-{i}.md")),
                format!(
                    "---\ntitle: Recovery Guide {i}\nstatus: active\n---\n# Recovery\n\nRecovery procedure step {i} for SQLite WAL.\n"
                ),
            )
            .unwrap();
        }
        // Multi-section doc for PageIndex tree mode: only 1 of 3 sections matches "Circuit Breaker"
        std::fs::write(
            dir.path().join("wiki/runbook.md"),
            "---\ntitle: Ops Runbook\nstatus: active\n---\n# Overview\nGeneral overview sibling section.\n\n## Circuit Breaker\nPrepay HTTP 402 pauses credits.\n\n## Unrelated Appendix\nUnrelated appendix sibling section.\n",
        )
        .unwrap();
        // Add 18 (> LIMIT 15) large heading-less code files AND 18 large `status: proposed`
        // Markdown docs so `mode="tree"` MUST exclude both in SQL rather than starving `wiki/runbook.md`.
        for i in 1..=18 {
            let padding = "pub fn helper_padding_symbol() -> usize { 42 }\n".repeat(40);
            std::fs::write(dir.path().join(format!("repos/big_{i}.rs")), padding).unwrap();
            let proposed = format!(
                "---\ntitle: Proposed Draft {i}\nstatus: proposed\n---\n# Proposed Draft {i}\n\n{}\n",
                "Large proposed design draft content awaiting human review. ".repeat(350)
            );
            std::fs::write(dir.path().join(format!("proposed/draft_{i}.md")), proposed).unwrap();
        }

        engine.reindex_all().await.unwrap();

        // 1. L1 disclosure check (hits at idx >= 3)
        let q = engine
            .kb_query(&QueryRequest {
                query: "Recovery procedure SQLite WAL".into(),
                mode: QueryMode::Lexical,
                limit: 6,
                local_only: true,
                ..Default::default()
            })
            .await
            .unwrap();
        let l1_hits: Vec<_> = q
            .hits
            .iter()
            .filter(|h| h.disclosure_level == "L1")
            .collect();
        assert!(!l1_hits.is_empty(), "expected at least one L1 hit");
        for hit in l1_hits {
            assert!(
                !hit.content.starts_with("# Recovery\n# Recovery"),
                "duplicated heading in L1 snippet: {:?}",
                hit.content
            );
            assert!(hit.content.starts_with("# Recovery\n"));
        }

        // 2. PageIndex tree mode must omit 0.0-scoring unmatched sibling sections
        //    (including natural-language queries with 1-char words like "a" that previously
        //    substring-matched "## Unrelated Appendix").
        let tree = engine
            .kb_query(&QueryRequest {
                query: "How does a circuit breaker work?".into(),
                mode: QueryMode::Tree,
                limit: 8,
                local_only: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            tree.hits.len(),
            1,
            "only matching section should be returned, got {:?}",
            tree.hits
        );
        assert!(tree.hits[0].section.contains("Circuit Breaker"));
        assert!(tree.hits[0].score > 0.0);

        // 3. Completely unmatched query in tree mode returns 0 hits (no 0.0 sibling dumps)
        let empty_tree = engine
            .kb_query(&QueryRequest {
                query: "quantum_xylophone_unmatched".into(),
                mode: QueryMode::Tree,
                limit: 8,
                local_only: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(empty_tree.hits.is_empty());

        // 4. Cloud PageIndex ToC scoring also omits 0.0-scoring siblings (`score == 0`) while keeping >0
        struct CloudTocZeroSiblingTransport;
        impl DecisionTransport for CloudTocZeroSiblingTransport {
            fn post_decision_json<'a>(
                &'a self,
                _url: &'a str,
                _api_key: &'a str,
                body: &'a CreateDecisionRequest,
                _timeout: Duration,
            ) -> TransportFuture<'a> {
                let mut answers = serde_json::Map::new();
                for k in body.questions.keys() {
                    let score = if k == "sec_1" { 4.0 } else { 0.0 };
                    answers.insert(
                        k.clone(),
                        serde_json::json!({
                            "type": "score",
                            "score": score,
                            "confidence": 0.95,
                        }),
                    );
                }
                let payload = serde_json::json!({
                    "answers": answers,
                    "usage": {"total_input_tokens": 120}
                })
                .to_string();
                Box::pin(async move { Ok((200, payload)) })
            }
        }
        let mut cloud_cfg = engine.config.clone();
        cloud_cfg.cloud.enabled = true;
        cloud_cfg.cloud.paid_tier_verified = true;
        cloud_cfg.cloud.api_key_keychain_service = None;
        let cloud_decisions = GeminiDecisionClient::new(
            cloud_cfg.cloud.clone(),
            engine.spend.clone(),
            LocalRerankerEngine::LexicalFallback(Arc::new(LexicalFallbackReranker::new(
                LogisticCalibrator::default(),
            ))),
        )
        .with_transport(Arc::new(CloudTocZeroSiblingTransport))
        .with_api_key("test-paid-key".into());
        let cloud_tree = execute_query(
            &QueryRequest {
                query: "Circuit Breaker".into(),
                mode: QueryMode::Tree,
                limit: 8,
                local_only: false,
                ..Default::default()
            },
            &cloud_cfg,
            &engine.store,
            &engine.graph,
            &engine.embedder,
            &cloud_decisions,
            &engine.spend,
            &engine.telemetry,
        )
        .await
        .unwrap();
        // Two markdown docs (`runbook.md` and `recovery-1.md`) are evaluated (skipping all 18 larger
        // heading-less Rust files); `sec_0`/`sec_2` on `runbook.md` and `sec_0` on `recovery-1.md`
        // all score 0.0 and must be omitted, leaving only `Circuit Breaker`.
        assert_eq!(cloud_tree.meta.cloud_rtts, 2);
        assert_eq!(
            cloud_tree.hits.len(),
            1,
            "cloud tree mode must filter out score=0 sibling sections"
        );
        assert!(cloud_tree.hits[0].section.contains("Circuit Breaker"));
        assert!((cloud_tree.hits[0].score - 1.0).abs() < 1e-5);
    }

    #[tokio::test]
    async fn l1_toc_frontier_skips_headingless_long_code_files() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        let engine = crate::BrainEngine::open(cfg, true).unwrap();

        // Write a >4K-token heading-less code file and 18 >4K-token `status: proposed` docs
        // larger than the active >4K-token Markdown docs (including one with only `###` headings).
        let big_code = "pub fn long_code_padding_fn(x: usize) -> usize { x + 1 }\n".repeat(420);
        std::fs::write(dir.path().join("repos/huge.rs"), big_code).unwrap();
        for i in 1..=18 {
            let proposed = format!(
                "---\ntitle: Proposed Long Spec {i}\nstatus: proposed\n---\n# Proposed\n\n{}\n",
                "Detailed proposed specification excluded by default SearchFilter. ".repeat(400)
            );
            std::fs::write(
                dir.path().join(format!("proposed/long-draft-{i}.md")),
                proposed,
            )
            .unwrap();
        }

        let long_md = format!(
            "---\ntitle: Long Spec\nstatus: active\n---\n# Architecture\n\n{}\n## Storage Engine\nDetails about SQLite WAL.\n",
            "Detailed architectural design rationale for retrieval indexing. ".repeat(350)
        );
        std::fs::write(dir.path().join("wiki/long-spec.md"), long_md).unwrap();

        let h3_only_md = format!(
            "---\ntitle: Deep Heading Spec\nstatus: active\n---\n### Deep Section One\n\n{}\n### Deep Section Two\nMore SQLite WAL details.\n",
            "Detailed subsection design rationale with only level-3 headings. ".repeat(340)
        );
        std::fs::write(dir.path().join("wiki/h3-only-spec.md"), h3_only_md).unwrap();

        engine.reindex_all().await.unwrap();

        let resp = engine
            .kb_query(&QueryRequest {
                query: "SQLite WAL storage engine".into(),
                mode: QueryMode::Lexical,
                limit: 5,
                local_only: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(resp.frontier.l1_toc.len(), 2);
        let toc_paths: Vec<&str> = resp
            .frontier
            .l1_toc
            .iter()
            .map(|s| s.path.as_str())
            .collect();
        assert!(toc_paths.contains(&"wiki/long-spec.md"));
        assert!(toc_paths.contains(&"wiki/h3-only-spec.md"));
        for stub in &resp.frontier.l1_toc {
            assert!(
                !stub.top_headings.is_empty(),
                "l1_toc must never emit empty top_headings stubs: {:?}",
                stub
            );
        }
    }

    struct MockEmbedTransport {
        result: Result<(u16, String), String>,
        delay: Duration,
    }

    impl kb_models::EmbedTransport for MockEmbedTransport {
        fn post_embed_json<'a>(
            &'a self,
            _url: &'a str,
            _body: &'a serde_json::Value,
        ) -> kb_models::EmbedTransportFuture<'a> {
            let res = self.result.clone();
            let delay = self.delay;
            Box::pin(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                res
            })
        }
    }

    #[tokio::test]
    async fn missing_ollama_model_fails_reindex_and_surfaces_accurate_query_degraded_reason() {
        let dir = TempDir::new().unwrap();
        let mut cfg = crate::BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        cfg.server.wakeup_budget_ms = 500;

        std::fs::write(
            dir.path().join("wiki/recovery.md"),
            "---\ntitle: Recovery\nstatus: active\n---\n# Recovery\nSQLite WAL recovery checklist.\n",
        )
        .unwrap();

        let store = SqliteRetrievalStore::open(&cfg.index_db_path(), None).unwrap();
        let graph = LiveGraph::new(256);
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&cfg.spend_db_path(), 8.0, 9.5, 2.0).unwrap(),
        ));
        let telemetry = Mutex::new(TelemetryStore::open(&cfg.telemetry_db_path()).unwrap());
        let extractor = SelectiveExtractor::new(
            cfg.cloud.clone(),
            spend.clone(),
            cfg.extraction_cache_path(),
        );
        let decisions = GeminiDecisionClient::new(
            cfg.cloud.clone(),
            spend.clone(),
            LocalRerankerEngine::LexicalFallback(Arc::new(LexicalFallbackReranker::new(
                LogisticCalibrator::default(),
            ))),
        );

        let embedder_404 = EmbedderBackend::Ollama(Arc::new(
            kb_models::OllamaEmbedder::new(cfg.embedder.clone())
                .unwrap()
                .with_transport(Arc::new(MockEmbedTransport {
                    result: Ok((
                        404,
                        r#"{"error":"model \"embeddinggemma-2:270m-q8_0-text\" not found, try pulling it first"}"#.into(),
                    )),
                    delay: Duration::ZERO,
                })),
        ));

        // 1. reindex MUST return Err (not silent exit 0 with 0 embedded chunks)
        let err = reindex_vault(&cfg, &store, &graph, &embedder_404, &extractor)
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("embedder_model_not_found") && msg.contains("404"),
            "unexpected reindex error: {msg}"
        );

        // 2. Tier-1 docs are still committed & queryable, and execute_query surfaces
        //    `embedder_model_not_found` instead of falsely claiming `embedder_warming`!
        let q = execute_query(
            &QueryRequest {
                query: "SQLite WAL recovery".into(),
                mode: QueryMode::Hybrid,
                local_only: true,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder_404,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert!(!q.hits.is_empty());
        assert_eq!(q.meta.degraded.as_deref(), Some("embedder_model_not_found"));

        // 3. Genuine slow cold-start timeout STILL reports `embedder_warming`
        cfg.server.wakeup_budget_ms = 40;
        let embedder_slow = EmbedderBackend::Ollama(Arc::new(
            kb_models::OllamaEmbedder::new(cfg.embedder.clone())
                .unwrap()
                .with_transport(Arc::new(MockEmbedTransport {
                    result: Ok((200, r#"{"embeddings":[[1.0,0.0,0.0,0.0]]}"#.into())),
                    delay: Duration::from_millis(250),
                })),
        ));
        let slow_q = execute_query(
            &QueryRequest {
                query: "SQLite WAL recovery".into(),
                mode: QueryMode::Hybrid,
                local_only: true,
                ..Default::default()
            },
            &cfg,
            &store,
            &graph,
            &embedder_slow,
            &decisions,
            &spend,
            &telemetry,
        )
        .await
        .unwrap();
        assert_eq!(slow_q.meta.degraded.as_deref(), Some("embedder_warming"));
    }
}
