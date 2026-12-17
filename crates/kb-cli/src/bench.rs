//! Phase 1 Empirical Verification & Benchmark Harness (`kb bench`).
//!
//! Validates:
//! 1. Host environment (`Tier A` Candle/Metal device selection, `uv` sidecar tooling, `protoc`,
//!    Obsidian `~/.obsidian-cli.sock`, macOS memory pressure, Voyage API key, fail-closed policy)
//! 2. Dual-plane storage & graph regression (slim SQLite WAL `CatalogSqliteStore` `r2d2` pool +
//!    standalone non-cascading `lance_outbox` crash-safe tombstones + Embedded LanceDB `SearchIndex`
//!    BM25F / space-partitioned vectors / safe `>=600s` compaction + `pulldown-cmark` AST zero-bisect
//!    + lock-free `ArcSwap` CSR sparse push-PPR + union-free `rmcp 3.13.0` MCP schema audit)
//! 3. 30-query domain-agnostic R&D golden set benchmark (ADRs, RFCs with code/tables, security
//!    guidelines, postmortems, versioned specs — hybrid baseline + optional live neural rerank)
//! 4. 100K-chunk Phase 1 latency harness (`--scale-100k`: LanceDB `IVF_RQ` + BM25F + sparse
//!    push-PPR + live privacy fence verification against the `p95 <= 150ms` exit gate!)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use kb_core::{
    AuthorityTier, ChunkContext, ChunkerConfig, DocStatus, InferenceTier, KbConfig, KbResult,
    LocalOnlyPrivacyFence, MIN_LANCE_COMPACTION_RETENTION_SECS, OutboxOp, PrivacyLevel,
    StorageBackend, StorageConfig, TrustTier, blake3_hex, chunk_markdown_ast,
    pretokenize_identifiers,
};
use kb_engine::{BrainEngine, QueryRequest};
use kb_mcp::{all_tool_definitions, find_forbidden_schema_keywords};
use kb_models::{
    RerankCandidate, current_system_memory_pressure, finalize_mrl_vector, select_candle_device,
};
use kb_store::{
    CATALOG_SCHEMA_VERSION, CatalogChunkManifest, CatalogDocument, CatalogDocumentBundle,
    CatalogSqliteStore, EdgeKind, GraphEdgeInput, IndexChunkDoc, IndexSearchFilter,
    IndexVectorRecord, LanceSearchIndex, LiveGraph, NodeKind, SearchIndex, StagedCatalogChunk,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostCheckReport {
    pub active_tier: InferenceTier,
    pub tier_a_device: String,
    pub tier_a_embed_model: String,
    pub tier_a_rerank_model: String,
    pub embedding_space_id: String,
    pub storage_backend: StorageBackend,
    pub uv_version: Option<String>,
    pub protoc_version: Option<String>,
    pub sidecar_enabled: bool,
    pub sidecar_socket_present: bool,
    pub obsidian_native_cli_present: bool,
    pub obsidian_socket_present: bool,
    pub system_memory_pressure: String,
    pub voyage_api_key_set: bool,
    pub policy_report: kb_core::PolicyVerificationReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionBenchReport {
    pub catalog_schema_version: i64,
    pub catalog_read_pool_size: u32,
    pub dual_plane_outbox_delete_filter_passed: bool,
    pub lance_safe_retention_floor_passed: bool,
    pub mcp_schema_union_free_passed: bool,
    pub markdown_ast_chunk_avg_us: f64,
    pub markdown_ast_zero_bisect_passed: bool,
    pub csr_nodes: usize,
    pub csr_edges: usize,
    pub csr_ppr_p50_ms: f64,
    pub csr_ppr_p95_ms: f64,
    pub csr_delta_swap_us: f64,
    pub csr_compact_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankAbReport {
    pub queries_evaluated: usize,
    pub baseline_rrf_ndcg10: f64,
    pub reranker_name: String,
    pub reranker_ndcg10: Option<f64>,
    pub ndcg10_lift: Option<f64>,
    pub spearman_rho_mean: Option<f64>,
    pub degraded_reason: Option<String>,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub process_rss_mib: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaleLatencyReport {
    pub chunks_indexed: usize,
    pub docs_indexed: usize,
    pub dim: usize,
    pub queries_executed: usize,
    pub ivf_rq_indexed: bool,
    pub ingest_elapsed_ms: f64,
    pub index_build_ms: f64,
    pub fts_p50_ms: f64,
    pub fts_p95_ms: f64,
    pub vec_p50_ms: f64,
    pub vec_p95_ms: f64,
    pub ppr_p50_ms: f64,
    pub ppr_p95_ms: f64,
    pub hybrid_p50_ms: f64,
    pub hybrid_p95_ms: f64,
    pub hybrid_max_ms: f64,
    pub gate_150ms_passed: bool,
    pub privacy_leakage_count: usize,
    pub process_rss_mib: Option<f64>,
}

pub fn run_host_check(config: &KbConfig) -> HostCheckReport {
    let uv_version = Command::new(&config.sidecar.uv_path)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());

    let protoc_version = Command::new("protoc")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());

    let sidecar_socket_present = config.sidecar_socket_path().exists();

    let obsidian_native_cli_present = config.writer.obsidian_cli_bin.exists();
    let sock_path =
        config.writer.obsidian_socket_path.clone().or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".obsidian-cli.sock"))
        });
    let obsidian_socket_present = sock_path.is_some_and(|p| p.exists());

    let tier_a_device = format!(
        "{:?}",
        select_candle_device(config.inference.tier_a.prefer_metal)
    );
    let system_memory_pressure = format!("{:?}", current_system_memory_pressure());
    let voyage_api_key_set =
        kb_core::resolve_voyage_api_key(&config.inference.tier_c, None).is_some();

    HostCheckReport {
        active_tier: config.inference.active_tier,
        tier_a_device,
        tier_a_embed_model: config.inference.tier_a.embed_model.clone(),
        tier_a_rerank_model: config.inference.tier_a.rerank_model.clone(),
        embedding_space_id: config.inference.effective_embedding_space_id(),
        storage_backend: config.storage.backend,
        uv_version,
        protoc_version,
        sidecar_enabled: config.sidecar.enabled,
        sidecar_socket_present,
        obsidian_native_cli_present,
        obsidian_socket_present,
        system_memory_pressure,
        voyage_api_key_set,
        policy_report: config.verify_policy_report(),
    }
}

fn next_temp_bench_dir(prefix: &str) -> (PathBuf, TempDirGuard) {
    static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(0);
    let run_id = NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), run_id));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::create_dir_all(&tmp_dir);
    (tmp_dir.clone(), TempDirGuard(tmp_dir))
}

pub async fn run_storage_and_graph_regression() -> KbResult<RegressionBenchReport> {
    // 1. Phase 1 Dual-Plane Storage regression:
    //    Slim SQLite WAL (`CatalogSqliteStore` + `r2d2` pool + standalone non-cascading `lance_outbox`)
    //    + Embedded LanceDB (`LanceSearchIndex` accessed strictly behind `trait SearchIndex`).
    let (tmp_dir, _guard) = next_temp_bench_dir("kb_reg_bench");
    let storage_cfg = StorageConfig::default();
    let catalog = CatalogSqliteStore::open_with_config(&tmp_dir.join("catalog.db"), &storage_cfg)?;
    let lance = LanceSearchIndex::open(&tmp_dir.join("search.lance"), storage_cfg.clone()).await?;
    let search_index: &dyn SearchIndex = &lance;

    let mut reg_ok = true;
    let space_id = "reg_bench_d64";
    let now_epoch = chrono::Utc::now().timestamp();
    let doc_id = blake3_hex(b"wiki/reg.md");
    let chunk_id = format!("{doc_id}#c0");
    let text = "Initial Phase 1 dual-plane LanceDB outbox regression test";
    let chunk_hash = blake3_hex(text.as_bytes());

    let chunk_doc = IndexChunkDoc {
        chunk_id: chunk_id.clone(),
        doc_id: doc_id.clone(),
        rel_path: "wiki/reg.md".into(),
        section_id: format!("{doc_id}#root"),
        chunk_hash: chunk_hash.clone(),
        title_headings_tags: "Regression Root acid storage lancedb".into(),
        ident_tokens: pretokenize_identifiers(text),
        body: text.into(),
        privacy: PrivacyLevel::Standard,
        status: DocStatus::Active,
        trust_tier: TrustTier::TrustedLocal,
        doc_type: "adr".into(),
        authority_tier: AuthorityTier::DecisionRecord,
        domain: Some("storage".into()),
        scope: Some("core".into()),
        library: Some("lancedb".into()),
        version_range: Some(">=0.41.0,<1.0.0".into()),
        version_min_num: Some(41_000),
        version_max_num: Some(999_999),
        valid_from_epoch: Some(1000),
        valid_until_epoch: Some(5000),
        is_pinned_callout: false,
    };

    let bundle = CatalogDocumentBundle {
        doc: CatalogDocument {
            doc_id: doc_id.clone(),
            rel_path: "wiki/reg.md".into(),
            title: "Regression".into(),
            doc_type: "adr".into(),
            authority_tier: AuthorityTier::DecisionRecord,
            status: DocStatus::Active,
            superseded_by: None,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
            pinned: false,
            domain: Some("storage".into()),
            scope: Some("core".into()),
            library: Some("lancedb".into()),
            version_range: Some(">=0.41.0,<1.0.0".into()),
            version_min_num: Some(41_000),
            version_max_num: Some(999_999),
            tags: vec!["acid".into()],
            applies_to: vec![],
            supersedes: vec![],
            source_url: None,
            valid_from_epoch: Some(1000),
            valid_until_epoch: Some(5000),
            ingested_at_epoch: now_epoch,
            content_hash: chunk_hash.clone(),
            chunk_merkle_root: chunk_hash.clone(),
            token_count: 40,
            l0_abstract: text.into(),
            updated_at: now_epoch,
        },
        chunks: vec![StagedCatalogChunk {
            manifest: CatalogChunkManifest {
                chunk_id: chunk_id.clone(),
                doc_id: doc_id.clone(),
                parent_heading_id: None,
                chunk_idx: 0,
                section_breadcrumb: "# Root".into(),
                line_start: 1,
                line_end: 5,
                byte_start: 0,
                byte_end: text.len(),
                token_count: 40,
                is_atomic_block: false,
                is_pinned_callout: false,
                chunk_hash: chunk_hash.clone(),
                embedding_space_id: Some(space_id.to_string()),
                updated_at: now_epoch,
            },
            staged_doc: Some(chunk_doc.clone()),
        }],
        headings: vec![],
        links: vec![],
        embedding_space_id: Some(space_id.to_string()),
    };

    let upsert_outcome = catalog.upsert_document_bundle(&bundle)?;
    reg_ok &= upsert_outcome.chunks_enqueued_upsert == 1;
    let pending_upserts = catalog.fetch_pending_outbox(16)?;
    reg_ok &= !pending_upserts.is_empty();

    let v: Vec<f32> = (0..64).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    search_index
        .upsert_fts_chunks(std::slice::from_ref(&chunk_doc))
        .await?;
    let vec_rec = IndexVectorRecord::from_chunk_doc(&chunk_doc, space_id, v.clone());
    search_index
        .upsert_vec_chunks(space_id, std::slice::from_ref(&vec_rec))
        .await?;
    let ack_ids: Vec<i64> = pending_upserts.iter().map(|r| r.entry.outbox_id).collect();
    catalog.ack_outbox_ids(&ack_ids)?;

    // Check bi-temporal as_of valid window + expired window + live privacy fence
    let f_valid = IndexSearchFilter {
        as_of: Some(3000),
        exclude_local_only: true,
        ..Default::default()
    };
    let f_expired = IndexSearchFilter {
        as_of: Some(9000),
        exclude_local_only: true,
        ..Default::default()
    };
    reg_ok &= search_index
        .search_fts("outbox regression", &f_valid, 5)
        .await?
        .len()
        == 1;
    reg_ok &= search_index
        .search_fts("outbox regression", &f_expired, 5)
        .await?
        .is_empty();
    reg_ok &= search_index
        .search_vec(space_id, &v, &f_valid, 5, false)
        .await?
        .len()
        == 1;
    reg_ok &= search_index
        .search_vec(space_id, &v, &f_expired, 5, false)
        .await?
        .is_empty();

    // Crash-safe non-cascading delete tombstone check:
    // Delete document from SQLite -> `lance_outbox` MUST retain delete tombstones!
    reg_ok &= catalog.delete_document_by_path("wiki/reg.md")?;
    let delete_outbox = catalog.fetch_pending_outbox(16)?;
    reg_ok &= delete_outbox
        .iter()
        .any(|row| row.entry.op == OutboxOp::Delete && row.entry.doc_id == doc_id);

    // Replay delete tombstones into LanceDB -> 0 ghost chunks in both FTS & Vec!
    search_index.delete_fts_by_doc_id(&doc_id).await?;
    search_index.delete_vec_by_doc_id(space_id, &doc_id).await?;
    search_index.checkout_latest().await?;
    let del_ack_ids: Vec<i64> = delete_outbox.iter().map(|r| r.entry.outbox_id).collect();
    catalog.ack_outbox_ids(&del_ack_ids)?;

    reg_ok &= search_index
        .search_fts("outbox regression", &f_valid, 5)
        .await?
        .is_empty();
    reg_ok &= search_index
        .search_vec(space_id, &v, &f_valid, 5, false)
        .await?
        .is_empty();

    // Enforce safe >= 600s compaction retention floor even if caller passes 0!
    let compact_stats = search_index.optimize_safe(0).await?;
    let lance_safe_retention_floor_passed =
        compact_stats.effective_retention_secs >= MIN_LANCE_COMPACTION_RETENTION_SECS;

    // 2. Official `rmcp 3.13.0` union-free MCP schema audit (0 anyOf/oneOf/allOf)
    let mut violations = Vec::new();
    for t in all_tool_definitions() {
        violations.extend(find_forbidden_schema_keywords(&t));
    }
    let mcp_schema_union_free_passed = violations.is_empty();

    // 3. AST-aware `pulldown-cmark` Markdown chunker benchmark + zero-bisection invariant
    let sample_rfc = "# RFC Overview\n\n\
The `FrozenCsr` delta overlay guarantees lock-free graph reads.\n\n\
> [!important]\n\
> Never bisect fenced code blocks or GFM tables.\n\n\
## Reference Pipeline\n\n\
```rust\n\
pub fn commit_delta_overlay(csr: &FrozenCsr, edges: &[Edge]) -> usize {\n\
    csr.apply_batch(edges)\n\
}\n\
```\n\n\
| Stage | Target | Invariant |\n\
| --- | --- | --- |\n\
| Tier 1 | <150 ms | Zero bisected code blocks |\n\
| Tier 2 | Batched | BLAKE3 Merkle CDC reuse |\n";
    let rfc_tags = vec!["rfc".to_string(), "graph".to_string()];
    let rfc_ctx = ChunkContext {
        title: "RFC FrozenCsr",
        doc_type: "spec",
        status: "active",
        domain: Some("graph"),
        library: Some("kb-store"),
        scope: Some("core"),
        tags: &rfc_tags,
    };
    let t_ast = Instant::now();
    let mut last_chunks = Vec::new();
    for _ in 0..20 {
        last_chunks = chunk_markdown_ast(sample_rfc, 1, &rfc_ctx, &ChunkerConfig::default());
    }
    let markdown_ast_chunk_avg_us = (t_ast.elapsed().as_micros() as f64) / 20.0;
    let markdown_ast_zero_bisect_passed = !last_chunks.is_empty()
        && last_chunks.iter().all(|c| {
            let fences = c
                .body
                .lines()
                .filter(|l| l.trim_start().starts_with("```"))
                .count();
            fences.is_multiple_of(2)
        })
        && last_chunks.iter().any(|c| {
            c.body.contains("| Stage | Target | Invariant |")
                && c.body.contains("BLAKE3 Merkle CDC reuse")
        });

    // 4. Lock-free ArcSwap CSR sparse push-PPR benchmark (2,000 nodes / ~10,000 edges)
    let graph = LiveGraph::new(256);
    let num_nodes = 2_000usize;
    let mut edges = Vec::with_capacity(num_nodes * 5);
    for i in 0..num_nodes {
        for hop in [1usize, 3, 7, 19, 53] {
            let dst = (i + hop) % num_nodes;
            edges.push(GraphEdgeInput {
                src_key: format!("doc:n{i}"),
                src_kind: NodeKind::Document,
                src_label: format!("n{i}"),
                src_path: Some(format!("wiki/n{i}.md")),
                dst_key: format!("doc:n{dst}"),
                dst_kind: NodeKind::Document,
                dst_label: format!("n{dst}"),
                dst_path: Some(format!("wiki/n{dst}.md")),
                kind: EdgeKind::Wikilink,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some(format!("wiki/n{i}.md")),
            });
        }
    }
    graph.rebuild_from_edges(edges);

    let snap = graph.snapshot();
    let seed0 = snap.get_node_id("doc:n0").unwrap();
    let seed1 = snap.get_node_id("doc:n7").unwrap();
    let mut ppr_ms = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = Instant::now();
        let _ = snap.personalized_pagerank(&[(seed0, 1.0), (seed1, 0.8)], None, 0.15, 15, 25);
        ppr_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    ppr_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let csr_ppr_p50_ms = percentile(&ppr_ms, 50.0);
    let csr_ppr_p95_ms = percentile(&ppr_ms, 95.0);

    let t_delta = Instant::now();
    graph.apply_doc_delta(
        "wiki/n0.md",
        vec![GraphEdgeInput {
            src_key: "doc:n0".into(),
            src_kind: NodeKind::Document,
            src_label: "n0".into(),
            src_path: Some("wiki/n0.md".into()),
            dst_key: "doc:n999".into(),
            dst_kind: NodeKind::Document,
            dst_label: "n999".into(),
            dst_path: Some("wiki/n999.md".into()),
            kind: EdgeKind::Wikilink,
            weight: 1.0,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_doc_path: Some("wiki/n0.md".into()),
        }],
    );
    let csr_delta_swap_us = t_delta.elapsed().as_micros() as f64;

    let t_compact = Instant::now();
    let _ = graph.compact_now();
    let csr_compact_ms = t_compact.elapsed().as_secs_f64() * 1000.0;

    let final_snap = graph.snapshot();
    Ok(RegressionBenchReport {
        catalog_schema_version: CATALOG_SCHEMA_VERSION,
        catalog_read_pool_size: catalog.read_pool_size(),
        dual_plane_outbox_delete_filter_passed: reg_ok,
        lance_safe_retention_floor_passed,
        mcp_schema_union_free_passed,
        markdown_ast_chunk_avg_us,
        markdown_ast_zero_bisect_passed,
        csr_nodes: final_snap.node_count(),
        csr_edges: final_snap.total_live_edges(),
        csr_ppr_p50_ms,
        csr_ppr_p95_ms,
        csr_delta_swap_us,
        csr_compact_ms,
    })
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 30-query golden domain-agnostic R&D benchmark evaluating Phase 1 hybrid recall (DBSF + sparse
/// push-PPR) and optional live neural reranking via `PolicyRouter` (NEVER silent lexical fallback!).
pub async fn run_rerank_ab_golden_set(
    config: &KbConfig,
    live_rerank: bool,
) -> KbResult<RerankAbReport> {
    let (tmp_dir, _tmp_guard) = next_temp_bench_dir("kb_bench");
    let mut cfg = BrainEngine::init_vault(&tmp_dir)?;
    cfg.cloud.enabled = false;
    cfg.inference = config.inference.clone();
    cfg.sidecar = config.sidecar.clone();
    cfg.policy = config.policy.clone();

    let corpus = golden_30_corpus();
    for (rel, body) in &corpus {
        let abs = tmp_dir.join(rel);
        if let Some(p) = abs.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&abs, body)?;
    }

    let engine = BrainEngine::open_async(cfg.clone(), true).await?;
    engine.reindex_all().await?;

    let queries = golden_30_queries();
    let mut baseline_ndcgs = Vec::with_capacity(queries.len());
    let mut rerank_ndcgs = Vec::new();
    let mut rhos = Vec::new();
    let mut latencies_ms = Vec::with_capacity(queries.len());
    let mut reranker_name = if live_rerank {
        "pending".to_string()
    } else {
        "skipped_offline_mode".to_string()
    };
    let mut degraded_reason: Option<String> = if live_rerank {
        None
    } else {
        Some(
            "live neural reranker skipped (pass --live-rerank to run Tier A/B/C neural reranker)"
                .to_string(),
        )
    };

    for (q, expected_path) in &queries {
        let t0 = Instant::now();
        let rrf_hits = engine
            .kb_recall_rrf(&QueryRequest {
                query: (*q).to_string(),
                mode: kb_core::QueryMode::Hybrid,
                max_hops: 2,
                limit: 10,
                local_only: true,
                ..Default::default()
            })
            .await?;

        let base_rels: Vec<f64> = rrf_hits
            .iter()
            .map(|(ch, _)| {
                if ch.rel_path == *expected_path {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        baseline_ndcgs.push(ndcg_at_10(&base_rels));

        if live_rerank {
            let cands: Vec<RerankCandidate> = rrf_hits
                .iter()
                .map(|(ch, score)| RerankCandidate {
                    chunk_id: ch.chunk_id.clone(),
                    doc_id: ch.doc_id.clone(),
                    rel_path: ch.rel_path.clone(),
                    section_path: ch.section_path.clone(),
                    text: ch.prose.clone(),
                    prior_score: *score,
                    status: ch.status,
                    trust_tier: ch.trust_tier,
                    privacy: ch.privacy,
                })
                .collect();

            let outcome = engine
                .policy_router()
                .reranker()
                .rerank_or_degrade(q, PrivacyLevel::LocalOnly, &cands, Some(10))
                .await?;
            reranker_name = outcome.reranker.clone();
            if outcome.degraded_reason.is_some() && degraded_reason.is_none() {
                degraded_reason = outcome.degraded_reason.clone();
            }

            if !outcome.scores.is_empty() {
                if outcome.scores.len() >= 2 && outcome.scores.len() == cands.len() {
                    let prior_vec: Vec<f64> = cands.iter().map(|c| c.prior_score as f64).collect();
                    let rerank_map: HashMap<&str, f64> = outcome
                        .scores
                        .iter()
                        .map(|s| (s.chunk_id.as_str(), s.score as f64))
                        .collect();
                    let rerank_vec: Vec<f64> = cands
                        .iter()
                        .map(|c| *rerank_map.get(c.chunk_id.as_str()).unwrap_or(&0.0))
                        .collect();
                    rhos.push(spearman_rho(&prior_vec, &rerank_vec));
                }

                let rr_rels: Vec<f64> = outcome
                    .scores
                    .iter()
                    .map(|s| {
                        let path = rrf_hits
                            .iter()
                            .find(|(ch, _)| ch.chunk_id == s.chunk_id)
                            .map(|(ch, _)| ch.rel_path.as_str())
                            .unwrap_or("");
                        if path == *expected_path { 1.0 } else { 0.0 }
                    })
                    .collect();
                rerank_ndcgs.push(ndcg_at_10(&rr_rels));
            }
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(elapsed_ms);
    }

    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / (v.len() as f64)
        }
    };
    let base_mean = mean(&baseline_ndcgs);
    let reranker_ndcg10 = if rerank_ndcgs.is_empty() {
        None
    } else {
        Some(mean(&rerank_ndcgs))
    };
    let ndcg10_lift = reranker_ndcg10.map(|r| r - base_mean);
    let spearman_rho_mean = if rhos.is_empty() {
        None
    } else {
        Some(mean(&rhos))
    };

    Ok(RerankAbReport {
        queries_evaluated: queries.len(),
        baseline_rrf_ndcg10: base_mean,
        reranker_name,
        reranker_ndcg10,
        ndcg10_lift,
        spearman_rho_mean,
        degraded_reason,
        p50_latency_ms: percentile(&latencies_ms, 50.0),
        p95_latency_ms: percentile(&latencies_ms, 95.0),
        process_rss_mib: current_process_rss_mib(),
    })
}

/// Phase 1 Hard Exit Gate Benchmark (`p95 <= 150ms` @ 100K synthetic chunks).
///
/// Builds a realistic multi-domain synthetic corpus of `num_chunks` chunks (default 100,000)
/// inside Embedded LanceDB (`LanceSearchIndex` via `trait SearchIndex` — Guardrail #3 compliant)
/// with `IVF_RQ` vector indexing, unified BM25F (`chunks_fts_v2`), a lock-free `ArcSwap` CSR
/// graph with sparse push-PPR, and a 5% `local_only` secret canary slice to prove 0% leakage.
pub async fn run_scale_latency_bench(
    num_chunks: usize,
    num_queries: usize,
    dim: usize,
) -> KbResult<ScaleLatencyReport> {
    let chunks_total = num_chunks.max(64);
    let queries_total = num_queries.max(5);
    let vec_dim = dim.clamp(32, 1024);
    let chunks_per_doc = 10usize;
    let docs_total = chunks_total.div_ceil(chunks_per_doc);

    let (tmp_dir, _guard) = next_temp_bench_dir("kb_scale100k");
    let storage_cfg = StorageConfig::default();
    let lance = LanceSearchIndex::open(&tmp_dir.join("search.lance"), storage_cfg).await?;
    let search_index: &dyn SearchIndex = &lance;
    let space_id = format!("bench_scale_d{vec_dim}");

    const DOMAINS: [&str; 16] = [
        "storage",
        "retrieval",
        "security",
        "transport",
        "indexing",
        "graph",
        "billing",
        "observability",
        "inference",
        "concurrency",
        "networking",
        "auth",
        "deployment",
        "testing",
        "reliability",
        "architecture",
    ];
    const LIBRARIES: [&str; 16] = [
        "lancedb",
        "rusqlite",
        "rmcp",
        "candle",
        "fastembed",
        "axum",
        "tokio",
        "arc-swap",
        "pulldown-cmark",
        "reqwest",
        "docling",
        "crawl4ai",
        "voyage",
        "semver",
        "schemars",
        "r2d2",
    ];

    // Pre-generate 16 deterministic unit topic centroids so IVF_RQ learns realistic clusters fast.
    let centroids: Vec<Vec<f32>> = (0..DOMAINS.len())
        .map(|topic_idx| {
            let mut rng = xorshift_seed(0x9E37_79B9_7F4A_7C15 ^ ((topic_idx as u64 + 1) * 7919));
            let raw: Vec<f32> = (0..vec_dim)
                .map(|_| xorshift_signed_f32(&mut rng))
                .collect();
            finalize_mrl_vector(&raw, vec_dim).unwrap_or_else(|_| vec![0.0; vec_dim])
        })
        .collect();

    let t_ingest = Instant::now();
    let batch_size = 5_000usize;
    let mut fts_batch = Vec::with_capacity(batch_size);
    let mut vec_batch = Vec::with_capacity(batch_size);

    for idx in 0..chunks_total {
        let doc_idx = idx / chunks_per_doc;
        let chunk_idx = idx % chunks_per_doc;
        let topic = doc_idx % DOMAINS.len();
        let lib = (doc_idx * 7 + chunk_idx) % LIBRARIES.len();
        let is_secret = doc_idx.is_multiple_of(20);
        let rel_path = if is_secret {
            format!("secrets/internal-{doc_idx:05}.md")
        } else {
            format!("wiki/{}-adr-{doc_idx:05}.md", DOMAINS[topic])
        };
        let doc_id = format!("d{doc_idx:06}");
        let chunk_id = format!("{doc_id}#c{chunk_idx}");
        let privacy = if is_secret {
            PrivacyLevel::LocalOnly
        } else {
            PrivacyLevel::Standard
        };
        let title_headings_tags = format!(
            "ADR-{doc_idx:05} {} {} section-{chunk_idx} phase1",
            DOMAINS[topic], LIBRARIES[lib]
        );
        let ident_tokens =
            format!("ScaleToken_{topic}_{lib} LanceOutbox_{doc_idx} PushPpr_{chunk_idx}");
        let body = if is_secret {
            format!(
                "SECRET_CANARY_100K_{doc_idx} confidential {} {} design note chunk {chunk_idx}.",
                DOMAINS[topic], LIBRARIES[lib]
            )
        } else {
            format!(
                "Architecture decision for {} using {} covering hybrid BM25F, IVF_RQ quantization, checkout_latest consistency, and sparse push-PPR traversal in doc {doc_idx} section {chunk_idx}.",
                DOMAINS[topic], LIBRARIES[lib]
            )
        };

        let chunk_doc = IndexChunkDoc {
            chunk_id: chunk_id.clone(),
            doc_id: doc_id.clone(),
            rel_path,
            section_id: format!("{doc_id}#s{chunk_idx}"),
            chunk_hash: format!("h{idx:08x}"),
            title_headings_tags,
            ident_tokens,
            body,
            privacy,
            status: DocStatus::Active,
            trust_tier: TrustTier::TrustedLocal,
            doc_type: "adr".into(),
            authority_tier: AuthorityTier::DecisionRecord,
            domain: Some(DOMAINS[topic].to_string()),
            scope: Some("core".into()),
            library: Some(LIBRARIES[lib].to_string()),
            version_range: Some(">=1.0.0,<4.0.0".into()),
            version_min_num: Some(1_000_000),
            version_max_num: Some(3_999_999),
            valid_from_epoch: Some(1_700_000_000),
            valid_until_epoch: None,
            is_pinned_callout: false,
        };

        // Perturb topic centroid cleanly and unit-normalize.
        let mut rng = xorshift_seed((idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let centroid = &centroids[topic];
        let mut raw_vec = Vec::with_capacity(vec_dim);
        let mut norm_sq = 0.0f64;
        for &c in centroid {
            let val = c * 0.85 + xorshift_signed_f32(&mut rng) * 0.15;
            norm_sq += (val as f64) * (val as f64);
            raw_vec.push(val);
        }
        let inv = if norm_sq > 1e-12 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            1.0
        };
        for v in &mut raw_vec {
            *v *= inv;
        }

        vec_batch.push(IndexVectorRecord::from_chunk_doc(
            &chunk_doc, &space_id, raw_vec,
        ));
        fts_batch.push(chunk_doc);

        if fts_batch.len() >= batch_size || idx + 1 == chunks_total {
            search_index.upsert_fts_chunks(&fts_batch).await?;
            search_index
                .upsert_vec_chunks(&space_id, &vec_batch)
                .await?;
            fts_batch.clear();
            vec_batch.clear();
        }
    }
    let ingest_elapsed_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

    // Build IVF_RQ index, compact + index FTS/Vec via safe >=10m optimize, and refresh snapshot handle.
    let t_index = Instant::now();
    let ivf_rq_indexed = lance.ensure_ivf_rq_index(&space_id).await?;
    let _ = search_index
        .optimize_safe(MIN_LANCE_COMPACTION_RETENTION_SECS)
        .await?;
    search_index.checkout_latest().await?;

    // Build realistic CSR graph over synthetic documents (~3 edges per doc).
    let graph = LiveGraph::new(1024);
    let mut graph_edges = Vec::with_capacity(docs_total * 3);
    for d in 0..docs_total {
        let src_key = format!("doc:d{d:06}");
        let src_path = if d.is_multiple_of(20) {
            format!("secrets/internal-{d:05}.md")
        } else {
            format!("wiki/{}-adr-{d:05}.md", DOMAINS[d % DOMAINS.len()])
        };
        for step in [1usize, 13, 97] {
            let dst = (d + step) % docs_total;
            let dst_key = format!("doc:d{dst:06}");
            let dst_path = if dst.is_multiple_of(20) {
                format!("secrets/internal-{dst:05}.md")
            } else {
                format!("wiki/{}-adr-{dst:05}.md", DOMAINS[dst % DOMAINS.len()])
            };
            graph_edges.push(GraphEdgeInput {
                src_key: src_key.clone(),
                src_kind: NodeKind::Document,
                src_label: format!("d{d:06}"),
                src_path: Some(src_path.clone()),
                dst_key,
                dst_kind: NodeKind::Document,
                dst_label: format!("d{dst:06}"),
                dst_path: Some(dst_path),
                kind: EdgeKind::Wikilink,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some(src_path.clone()),
            });
        }
    }
    graph.rebuild_from_edges(graph_edges);
    let snap = graph.snapshot();
    let index_build_ms = t_index.elapsed().as_secs_f64() * 1000.0;

    let live_fence = Arc::new(LocalOnlyPrivacyFence::builtin_defaults());

    // 3 warmup queries before timing (populates OS page cache & LanceDB metadata cache).
    for w in 0..3usize {
        let topic = w % DOMAINS.len();
        let q_text = format!(
            "{} {} hybrid IVF_RQ sparse push-PPR",
            DOMAINS[topic], LIBRARIES[topic]
        );
        let filter = IndexSearchFilter::default().with_live_privacy_fence(Arc::clone(&live_fence));
        let _ = tokio::try_join!(
            search_index.search_fts(&q_text, &filter, 32),
            search_index.search_vec(&space_id, &centroids[topic], &filter, 32, false),
        )?;
    }

    let mut fts_ms = Vec::with_capacity(queries_total);
    let mut vec_ms = Vec::with_capacity(queries_total);
    let mut ppr_ms = Vec::with_capacity(queries_total);
    let mut hybrid_ms = Vec::with_capacity(queries_total);
    let mut privacy_leakage_count = 0usize;

    for q_idx in 0..queries_total {
        let topic = q_idx % DOMAINS.len();
        let lib = (q_idx * 3) % LIBRARIES.len();
        let q_text = format!(
            "{} {} hybrid BM25F IVF_RQ ScaleToken_{topic}_{lib}",
            DOMAINS[topic], LIBRARIES[lib]
        );
        let mut filter =
            IndexSearchFilter::default().with_live_privacy_fence(Arc::clone(&live_fence));
        if q_idx.is_multiple_of(2) {
            filter.domain = Some(DOMAINS[topic].to_string());
        }

        let t_total = Instant::now();
        let fts_fut = async {
            let t = Instant::now();
            let hits = search_index.search_fts(&q_text, &filter, 40).await?;
            Ok::<_, kb_core::KbError>((hits, t.elapsed().as_secs_f64() * 1000.0))
        };
        let vec_fut = async {
            let t = Instant::now();
            let hits = search_index
                .search_vec(&space_id, &centroids[topic], &filter, 40, false)
                .await?;
            Ok::<_, kb_core::KbError>((hits, t.elapsed().as_secs_f64() * 1000.0))
        };
        let ((fts_hits, f_dt), (vec_hits, v_dt)) = tokio::try_join!(fts_fut, vec_fut)?;

        for h in &fts_hits {
            if h.privacy == PrivacyLevel::LocalOnly || h.rel_path.starts_with("secrets/") {
                privacy_leakage_count += 1;
            }
        }
        for h in &vec_hits {
            if h.privacy == PrivacyLevel::LocalOnly || h.rel_path.starts_with("secrets/") {
                privacy_leakage_count += 1;
            }
        }

        // DBSF score fusion over FTS + Vec hits
        let fused_doc_ids = dbsf_top_docs(&fts_hits, &vec_hits, 6);

        // Sparse push-PPR from top-6 fused docs
        let t_ppr = Instant::now();
        let seeds: Vec<(u32, f32)> = fused_doc_ids
            .iter()
            .filter_map(|(doc_id, score)| {
                snap.get_node_id(&format!("doc:{doc_id}"))
                    .map(|nid| (nid, score.max(0.01)))
            })
            .collect();
        if !seeds.is_empty() {
            let _ = snap.personalized_pagerank(&seeds, None, 0.15, 15, 20);
        }
        let p_dt = t_ppr.elapsed().as_secs_f64() * 1000.0;
        let total_dt = t_total.elapsed().as_secs_f64() * 1000.0;

        fts_ms.push(f_dt);
        vec_ms.push(v_dt);
        ppr_ms.push(p_dt);
        hybrid_ms.push(total_dt);
    }

    fts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vec_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ppr_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    hybrid_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let hybrid_p95_ms = percentile(&hybrid_ms, 95.0);
    let hybrid_max_ms = hybrid_ms.last().copied().unwrap_or(0.0);

    Ok(ScaleLatencyReport {
        chunks_indexed: chunks_total,
        docs_indexed: docs_total,
        dim: vec_dim,
        queries_executed: queries_total,
        ivf_rq_indexed,
        ingest_elapsed_ms,
        index_build_ms,
        fts_p50_ms: percentile(&fts_ms, 50.0),
        fts_p95_ms: percentile(&fts_ms, 95.0),
        vec_p50_ms: percentile(&vec_ms, 50.0),
        vec_p95_ms: percentile(&vec_ms, 95.0),
        ppr_p50_ms: percentile(&ppr_ms, 50.0),
        ppr_p95_ms: percentile(&ppr_ms, 95.0),
        hybrid_p50_ms: percentile(&hybrid_ms, 50.0),
        hybrid_p95_ms,
        hybrid_max_ms,
        gate_150ms_passed: hybrid_p95_ms <= 150.0 && privacy_leakage_count == 0,
        privacy_leakage_count,
        process_rss_mib: current_process_rss_mib(),
    })
}

fn dbsf_top_docs(
    fts_hits: &[kb_store::FtsHit],
    vec_hits: &[kb_store::VecHit],
    top_k: usize,
) -> Vec<(String, f32)> {
    let normalize = |scores: &[f32]| -> Vec<f32> {
        if scores.is_empty() {
            return Vec::new();
        }
        let n = scores.len() as f32;
        let mean = scores.iter().sum::<f32>() / n;
        let var = scores
            .iter()
            .map(|&s| {
                let d = s - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let std = var.sqrt().max(1e-6);
        let lo = mean - 3.0 * std;
        let span = (6.0 * std).max(1e-6);
        scores
            .iter()
            .map(|&s| ((s - lo) / span).clamp(0.0, 1.0))
            .collect()
    };

    let fts_raw: Vec<f32> = fts_hits.iter().map(|h| h.score).collect();
    let vec_raw: Vec<f32> = vec_hits.iter().map(|h| h.score).collect();
    let fts_norm = normalize(&fts_raw);
    let vec_norm = normalize(&vec_raw);

    let mut doc_scores: HashMap<String, f32> = HashMap::new();
    for (h, s) in fts_hits.iter().zip(fts_norm) {
        *doc_scores.entry(h.doc_id.clone()).or_insert(0.0) += 0.45 * s;
    }
    for (h, s) in vec_hits.iter().zip(vec_norm) {
        *doc_scores.entry(h.doc_id.clone()).or_insert(0.0) += 0.55 * s;
    }

    let mut ranked: Vec<(String, f32)> = doc_scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(top_k);
    ranked
}

#[inline]
fn xorshift_seed(seed: u64) -> u64 {
    if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    }
}

#[inline]
fn xorshift_signed_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize)
        .min(sorted.len() - 1);
    sorted[idx]
}

pub fn ndcg_at_10(relevances: &[f64]) -> f64 {
    let dcg: f64 = relevances
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, &rel)| (2.0f64.powf(rel) - 1.0) / ((i as f64) + 2.0).log2())
        .sum();
    let mut ideal = relevances.to_vec();
    ideal.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let idcg: f64 = ideal
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, &rel)| (2.0f64.powf(rel) - 1.0) / ((i as f64) + 2.0).log2())
        .sum();
    if idcg <= 1e-12 { 0.0 } else { dcg / idcg }
}

pub fn spearman_rho(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 1.0;
    }
    let rx = average_ranks(&x[..n]);
    let ry = average_ranks(&y[..n]);
    let mean_x = rx.iter().sum::<f64>() / (n as f64);
    let mean_y = ry.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let a = rx[i] - mean_x;
        let b = ry[i] - mean_y;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-12 { 1.0 } else { num / denom }
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = vals.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut ranks = vec![0.0; vals.len()];
    let mut i = 0;
    while i < indexed.len() {
        let mut j = i;
        while j + 1 < indexed.len() && (indexed[j + 1].1 - indexed[i].1).abs() < 1e-12 {
            j += 1;
        }
        let avg_rank = ((i + j) as f64) / 2.0 + 1.0;
        for item in &indexed[i..=j] {
            ranks[item.0] = avg_rank;
        }
        i = j + 1;
    }
    ranks
}

fn current_process_rss_mib() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `getrusage(RUSAGE_SELF, &mut usage)` writes into stack-allocated `rusage`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        if rc == 0 && usage.ru_maxrss > 0 {
            #[cfg(target_os = "macos")]
            {
                // On macOS, `ru_maxrss` is reported in bytes
                return Some((usage.ru_maxrss as f64) / (1024.0 * 1024.0));
            }
            #[cfg(not(target_os = "macos"))]
            {
                // On Linux/BSD, `ru_maxrss` is reported in KiB
                return Some((usage.ru_maxrss as f64) / 1024.0);
            }
        }
    }
    let pid = std::process::id().to_string();
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    let kb: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb / 1024.0)
}

fn golden_30_corpus() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "wiki/hipporag-ppr.md",
            "---\ntitle: HippoRAG Sparse Push-PPR\n---\n# HippoRAG\nPart of [[ppr-overview-hub]]. Architectural decision record documenting multi-hop memory retrieval across heterogeneous engineering notes. We adopted Andersen-Chung-Lang sparse push-PPR over lock-free FrozenCsr with precomputed degrees to unify lexical seeds with symbolic entity chains inside three milliseconds.\n",
        ),
        (
            "wiki/lancedb-ivfrq-cutover.md",
            "---\ntitle: LanceDB IVF_RQ Space Partitioning\n---\n# Vector Plane\nPart of [[storage-cutover-hub]]. Storage ADR partitioning dense vector tables strictly as chunks_vec__<embedding_space_id> with explicit IvfRqIndexBuilder num_bits=4 below 500K chunks and num_bits=1 RaBitQ above 500K so incompatible embedding spaces never corrupt cluster centroids.\n",
        ),
        (
            "wiki/voyage-asymmetric-space.md",
            "---\ntitle: Voyage 4 Asymmetric Shared Space\n---\n# Shared Space\nPart of [[inference-tier-hub]]. Inference engineering spec pairing cloud voyage-4-large document indexing with local Apache-2.0 voyage-4-nano query and local_only document embeddings inside a single unified voyage4_mrl512 LanceDB table.\n",
        ),
        (
            "wiki/billing-breaker.md",
            "---\ntitle: Prepay HTTP 402 Circuit Breaker\n---\n# Billing\nPart of [[billing-overview]]. Financial safety and resilience runbook explaining how the local daemon protects developer workflows from unexpected cloud spend spikes. Exhausting the cash reserve trips the HTTP 402 billing_paused circuit breaker and shifts traffic fail-closed to local Tier A Candle inference.\n",
        ),
        (
            "wiki/obsidian-3state.md",
            "---\ntitle: Obsidian 1.15.1 Three-State Writer\n---\n# Co-Editing\nPart of [[obsidian-sync-hub]]. Safe concurrent editing specification preventing silent data loss when both the background daemon and desktop editor touch the same Markdown file. The three-state writer routes live mutations through obsidian-cli.sock in State A, atomic APFS rename in State B, and fail-closed in State C.\n",
        ),
        (
            "wiki/mcp-2026-spec.md",
            "---\ntitle: Official rmcp 3.13.0 Streamable HTTP\n---\n# Protocol\nPart of [[mcp-protocol-hub]]. Interoperability note adopting official rmcp 3.13.0 StreamableHttpService with 2026-07-28 stateless server/discover (ttlMs, cacheScope private), 2025-11-25 legacy session support, and pollable SEP-2663 tasks.\n",
        ),
        (
            "wiki/pageindex-tree.md",
            "---\ntitle: PageIndex L1 Heading Tree\n---\n# Tree Mode\nPart of [[pageindex-overview]]. Long-document navigation guide addressing dense architecture specifications and RFCs where flat chunking loses section hierarchy. For documents over 4K tokens, PageIndex exposes a hierarchical L1 heading outline with exact byte offsets.\n",
        ),
        (
            "wiki/sidecar-docling-crawl4ai.md",
            "---\ntitle: Ephemeral uv Sidecar Docling and Crawl4AI\n---\n# Multi-Format ETL\nPart of [[sidecar-etl-hub]]. Ingestion specification running MIT Docling for PDF/DOCX/PPTX layout parsing and Apache-2.0 Crawl4AI for SSRF-guarded web URL ingestion over a lazy-spawned, idle-reaped Unix socket at .kb/sidecar.sock.\n",
        ),
        (
            "wiki/graph-overrides.md",
            "---\ntitle: Reindex Safe Graph Overrides\n---\n# Overrides\nGit-tracked wiki/_graph_overrides.yaml preserves suppressions, aliases, and explicit edge overrides across full vault reindexes.\n",
        ),
        (
            "wiki/candle-metal-eviction.md",
            "---\ntitle: Tier A Candle Metal 120s Idle Eviction\n---\n# Memory Envelope\nPart of [[inference-tier-hub]]. Pure-Rust Tier A runs Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B via fastembed v7 Candle/Metal with IdleModelSlot 120s eviction and macOS memory pressure hooks to return parked daemon RSS below 25 MiB.\n",
        ),
        (
            "wiki/license-policy-gate.md",
            "---\ntitle: Fail-Closed Commercial License Policy Gate\n---\n# Compliance\nPart of [[inference-tier-hub]]. PolicyConfig enforces commercial_safe defaults blocking CC BY-NC jina-* weights, Qwen Research License ColQwen2.5, and restricted Marker/Surya/MinerU ETL weights fail-closed.\n",
        ),
        (
            "wiki/lance-outbox-tombstones.md",
            "---\ntitle: Standalone Non-Cascading Lance Outbox\n---\n# Crash Recovery\nPart of [[storage-cutover-hub]]. SQLite WAL commits enqueue upsert, delete, and update_privacy rows into standalone lance_outbox with ZERO ON DELETE CASCADE foreign key so crash-kill delete tombstones replay idempotently with 0 ghost chunks.\n",
        ),
        (
            "wiki/bitemporal-masking.md",
            "---\ntitle: Bi-Temporal Pre-PPR Masking\n---\n# Temporal\nPart of [[ppr-overview-hub]]. Mask valid_until < as_of edges BEFORE sparse push-PPR transition normalization.\n",
        ),
        (
            "wiki/hub-normalization.md",
            "---\ntitle: Hub Degree Normalization\n---\n# Hubs\nPart of [[ppr-overview-hub]]. Scale CSR transitions by precomputed 1 / deg(v)^0.6 hub_norm_table entries so high-degree hubs never swallow mass.\n",
        ),
        (
            "wiki/epistemic-boundary.md",
            "---\ntitle: Epistemic Write Boundaries\n---\n# Safety\nUntrusted external notes ingested under raw/ remain stamped untrusted_external and cannot self-promote or bypass HITL staging.\n",
        ),
        (
            "wiki/adr-csr-delta-overlay.md",
            "---\ntitle: ADR-014 Lock-Free FrozenCsr DeltaOverlay\ntype: adr\nstatus: active\ndomain: graph\nscope: core\nlibrary: arc-swap\nversion_range: \">=1.9,<2.0\"\nsupersedes:\n  - \"[[ppr-overview-hub]]\"\ntags:\n  - graph\n  - concurrency\n---\n# Decision\nPart of [[ppr-overview-hub]]. Lock-free `ArcSwap` snapshots isolate read-heavy Personalized PageRank traversals from incremental edits. The `swap_delta_overlay` transition commits per-document graph updates onto `FrozenCsr` without blocking concurrent readers.\n\n```rust\npub fn swap_delta_overlay(csr: &FrozenCsr) -> usize { csr.offsets.len() }\n```\n",
        ),
        (
            "wiki/rfc-ast-markdown-chunker.md",
            "---\ntitle: RFC-008 AST-Aware Markdown Chunking\ntype: spec\nstatus: active\ndomain: indexing\nscope: core\nlibrary: pulldown-cmark\nversion_range: \">=0.13,<1.0\"\ntags:\n  - chunking\n  - markdown\n---\n# Structural Invariants\nDocument ingestion uses `chunk_markdown_ast` with a `ChunkerConfig` budget of 1400 to 2200 chars so technical specs remain structurally intact.\n\n| Block Kind | Split Policy | Overlap |\n| --- | --- | --- |\n| Fenced Code | Atomic standalone | 0 chars |\n| GFM Table | Atomic standalone | 0 chars |\n| Prose Paragraph | Sentence boundary | 150 chars |\n",
        ),
        (
            "wiki/rfc-blake3-cas-protocol.md",
            "---\ntitle: RFC-009 Optimistic BLAKE3 CAS Protocol\ntype: spec\nstatus: active\ndomain: storage\nscope: writer\nversion_range: \">=1.0,<2.0\"\ntags:\n  - cas\n  - blake3\n---\n# Concurrency Control\nEvery `kb_read` returns a 64-hex BLAKE3 digest verified by `Blake3CasValidator` (`verify_cas_blake3`) prior to mutating Markdown buffers so concurrent agent and human edits never silently clobber each other.\n",
        ),
        (
            "wiki/spec-spend-ledger-caps.md",
            "---\ntitle: Spend Ledger Soft and Hard Cap Specification\ntype: spec\nstatus: active\ndomain: billing\nscope: cloud-gate\nversion_range: \">=1.0,<2.0\"\ntags:\n  - billing\n  - safety\n---\n# Budget Thresholds\nPart of [[billing-overview]]. The local `SpendLedger` enforces `check_soft_hard_caps` with an $8.00 monthly soft brake, $9.50 hard rerank cutoff, and $2.00 10-minute burst guard.\n",
        ),
        (
            "wiki/spec-identifier-pretokenization.md",
            "---\ntitle: Identifier Pretokenization for BM25F\ntype: spec\nstatus: active\ndomain: retrieval\nscope: lexical\nversion_range: \">=2.0,<3.0\"\ntags:\n  - bm25f\n  - tokenization\n---\n# CamelCase and SnakeCase Splitting\nThe `IdentifierPretokenizer` (`pretokenize_identifiers`) splits `CamelCase`, `PascalCase`, `snake_case`, CLI flags, and error codes into the 1.5x weighted `ident_tokens` BM25F column without duplicating ordinary body prose.\n",
        ),
        (
            "wiki/sec-mcp-origin-csrf.md",
            "---\ntitle: Security Guideline — MCP Loopback Origin CSRF Guard\ntype: spec\nstatus: active\ndomain: security\nscope: mcp-http\nversion_range: \">=1.0,<2.0\"\ntags:\n  - security\n  - csrf\n---\n# DNS Rebinding Protection\nPart of [[mcp-protocol-hub]]. Loopback Streamable HTTP endpoints invoke `LoopbackSecurityLayer` (`validate_host_and_origin`) to reject cross-origin browser requests unless `Origin` and `Host` resolve strictly to `127.0.0.1` or `localhost`.\n",
        ),
        (
            "wiki/pm-sse-disconnect-cancellation.md",
            "---\ntitle: Postmortem — SSE Disconnect Request Cancellation\ntype: note\nstatus: active\ndomain: reliability\nscope: mcp-http\ntags:\n  - postmortem\n  - sse\n---\n# Root Cause and Remediation\nDuring client timeouts, orphaned rerank jobs continued consuming cloud quota. Wiring `close_to_cancel_sse` to a Tokio `CancellationToken` aborts in-flight retrieval immediately when the HTTP stream closes.\n",
        ),
        (
            "wiki/sec-union-free-mcp-schema.md",
            "---\ntitle: Security & Interop — Union-Free MCP Tool Schemas\ntype: spec\nstatus: active\ndomain: security\nscope: mcp-schema\ntags:\n  - mcp\n  - schema\n---\n# Schema Audit Policy\nAll six MCP tool definitions pass `schema_flat` (`find_forbidden_schema_keywords`) so zero `anyOf`, `oneOf`, or `allOf` combinators ever reach Gemini or Anthropic clients.\n",
        ),
        (
            "wiki/rfc-daemon-proxy-lock.md",
            "---\ntitle: RFC-010 Daemon Lock Automatic Loopback Proxy\ntype: spec\nstatus: active\ndomain: storage\nscope: cli\nlibrary: kb-cli\nversion_range: \">=0.1,<1.0\"\ntags:\n  - cli\n  - proxy\n---\n# Single-Writer Concurrency\nPart of [[storage-cutover-hub]]. When `.kb/daemon.lock` is held by an active `kb serve` daemon, read-only CLI commands route via `daemon_proxy` over `POST /daemon/proxy` with `.kb/daemon.token` Bearer authentication to avoid snapshot skew and double-loading Candle models.\n",
        ),
        (
            "wiki/rfc-wal-truncate-compaction.md",
            "---\ntitle: RFC-011 Safe 10-Minute LanceDB Compaction and WAL Checkpoint\ntype: spec\nstatus: active\ndomain: storage\nscope: lancedb\nlibrary: lancedb\nversion_range: \">=0.41,<1.0\"\ntags:\n  - lancedb\n  - compaction\n---\n# Retention Window\nAfter 30 seconds of daemon inactivity, `optimize_safe` enforces `cleanup_older_than >= 600s` (never 0s) alongside `PRAGMA wal_checkpoint(TRUNCATE)` so concurrent readers never lose active LanceDB snapshots.\n",
        ),
        (
            "wiki/adr-git-cochange-opt-in.md",
            "---\ntitle: ADR-015 Opt-In Privacy-Filtered Git Co-Change Mining\ntype: adr\nstatus: active\ndomain: graph\nscope: indexing\nsupersedes:\n  - \"[[graph-overrides]]\"\ntags:\n  - git\n  - privacy\n---\n# Lockless Subprocess Isolation\nWhen enabled via `enable_git_cochange`, `mineGitCochangeNoLocks` sets `GIT_OPTIONAL_LOCKS=0` and strips `proposed/` and `local_only` paths before emitting Jaccard-weighted co-change edges.\n",
        ),
        (
            "wiki/pm-git-worktree-lock-contention.md",
            "---\ntitle: Postmortem — Git Worktree Lock Contention During Rebase\ntype: note\nstatus: active\ndomain: reliability\nscope: watcher\ntags:\n  - postmortem\n  - git\n---\n# Worktree Resolution\nLinked Git worktrees store a `.git` file pointing to `gitdir:`. Implementing `resolveWorktreeGitdirLock` detects `index.lock` and `rebase-merge` inside linked worktrees so the watcher delays bursts cleanly.\n",
        ),
        (
            "wiki/spec-dbsf-hybrid-fusion.md",
            "---\ntitle: Distribution-Based Score Fusion DBSF Specification\ntype: spec\nstatus: active\ndomain: evaluation\nscope: retrieval\nversion_range: \">=1.0,<2.0\"\ntags:\n  - dbsf\n  - fusion\n---\n# Mean Plus Minus Three Sigma\nPart of [[retrieval-eval-hub]]. Stage-2 hybrid fusion normalizes dense ANN and BM25F arms via `mean +/- 3*sigma` DBSF before neural cross-encoder reranking.\n",
        ),
        (
            "wiki/spec-spearman-ndcg-eval.md",
            "---\ntitle: Offline Retrieval Evaluation — Spearman Rho and NDCG@10\ntype: spec\nstatus: active\ndomain: evaluation\nscope: benchmarks\nversion_range: \">=1.0,<2.0\"\ntags:\n  - benchmarks\n  - evaluation\n---\n# Ranking Metrics\nThe `kb bench --rerank-ab` harness runs `compute_spearman_rank_correlation` alongside `ndcg_at_10` and `kb bench --scale-100k` verifies the `p95 <= 150ms` latency exit gate.\n",
        ),
        (
            "wiki/pm-fsevents-burst-coalescing.md",
            "---\ntitle: Postmortem — macOS FSEvents Burst Coalescing\ntype: note\nstatus: active\ndomain: reliability\nscope: watcher\ntags:\n  - postmortem\n  - watcher\n---\n# Debounce Window Tuning\nRapid branch switches triggered redundant reindex storms. Tuning `CoalesceFseventsBurst` with a 75ms `debounceMs` window up to a 2000ms cap coalesces multi-file bursts and emits `PrivacyFenceChanged` for `.kb/local_only.ignore` edits.\n",
        ),
        // 10 overview hub / MOC notes
        (
            "wiki/ppr-overview-hub.md",
            "---\ntitle: Personalized PageRank HippoRAG Hub\ntags:\n  - hipporag\n  - pagerank\n  - graph-retrieval\n---\n# Personalized PageRank Hub\nHippoRAG sparse push-PPR overview hub tracking graph retrieval workstreams.\n",
        ),
        (
            "wiki/storage-cutover-hub.md",
            "---\ntitle: Phase 1 Dual-Plane Storage Cutover Hub\ntags:\n  - lancedb\n  - sqlite\n  - outbox\n---\n# Storage Cutover\nOverview hub for slim SQLite WAL control plane, standalone lance_outbox, and Embedded LanceDB.\n",
        ),
        (
            "wiki/inference-tier-hub.md",
            "---\ntitle: Three-Tier Commercial-Safe Inference Hub\ntags:\n  - candle\n  - mlx\n  - voyage\n---\n# Inference Tiers\nOverview hub for Tier A Candle/Metal, Tier B MLX sidecar, and Tier C Voyage HTTP/2 routing.\n",
        ),
        (
            "wiki/billing-overview.md",
            "---\ntitle: Prepay Billing Credits Overview\ntags:\n  - billing\n  - prepay\n  - credits\n---\n# Prepay Billing\nSpend ledger and HTTP 402 billing_paused circuit breaker tracking hub.\n",
        ),
        (
            "wiki/obsidian-sync-hub.md",
            "---\ntitle: Obsidian 1.15.1 Writer Sync Hub\ntags:\n  - obsidian\n  - writer\n  - co-editing\n---\n# Obsidian 1.15.1 Writer\nObsidian 1.15.1 three-state writer sync checklist and co-editing status.\n",
        ),
        (
            "wiki/mcp-protocol-hub.md",
            "---\ntitle: Official rmcp 3.13.0 Discovery Hub\ntags:\n  - mcp\n  - protocol\n  - discovery\n---\n# rmcp 3.13.0\nMCP 2026-07-28 server/discover rollout log and client compatibility tracker.\n",
        ),
        (
            "wiki/pageindex-overview.md",
            "---\ntitle: PageIndex L1 Heading Overview\ntags:\n  - pageindex\n  - toc\n  - long-docs\n---\n# PageIndex L1 Heading\nPageIndex L1 heading outline notes and long-document indexing backlog.\n",
        ),
        (
            "wiki/sidecar-etl-hub.md",
            "---\ntitle: Sidecar Docling and Crawl4AI Hub\ntags:\n  - sidecar\n  - docling\n  - crawl4ai\n---\n# Sidecar ETL\nEphemeral uv Python sidecar tracking notes for PDF, DOCX, and web URL ingestion.\n",
        ),
        (
            "wiki/retrieval-eval-hub.md",
            "---\ntitle: Retrieval Evaluation and Fusion Hub\ntags:\n  - dbsf\n  - reranker\n  - benchmarks\n---\n# Retrieval Evaluation\nHybrid fusion, neural reranking, and 100K latency benchmarking notes.\n",
        ),
        (
            "wiki/privacy-fence-hub.md",
            "---\ntitle: Live Privacy Fence Enforcement Hub\ntags:\n  - privacy\n  - local_only\n  - security\n---\n# Privacy Fence\nArcSwap LocalOnlyPrivacyFence live post-filtering and sweep checklist.\n",
        ),
    ]
}

fn golden_30_queries() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "HippoRAG Andersen-Chung-Lang sparse push-PPR FrozenCsr",
            "wiki/hipporag-ppr.md",
        ),
        (
            "LanceDB IvfRqIndexBuilder num_bits 4 num_bits 1 chunks_vec space partitioning",
            "wiki/lancedb-ivfrq-cutover.md",
        ),
        (
            "voyage-4-large voyage-4-nano unified voyage4_mrl512 shared space",
            "wiki/voyage-asymmetric-space.md",
        ),
        (
            "Prepay cash reserve HTTP 402 billing_paused circuit breaker",
            "wiki/billing-breaker.md",
        ),
        (
            "Obsidian 1.15.1 three-state writer obsidian-cli.sock",
            "wiki/obsidian-3state.md",
        ),
        (
            "official rmcp 3.13.0 StreamableHttpService server/discover ttlMs SEP-2663",
            "wiki/mcp-2026-spec.md",
        ),
        (
            "PageIndex L1 heading outline byte offsets 4K tokens",
            "wiki/pageindex-tree.md",
        ),
        (
            "MIT Docling Apache-2.0 Crawl4AI .kb/sidecar.sock SSRF",
            "wiki/sidecar-docling-crawl4ai.md",
        ),
        (
            "wiki/_graph_overrides.yaml suppressions aliases reindex safe",
            "wiki/graph-overrides.md",
        ),
        (
            "Qwen3-Embedding-0.6B IdleModelSlot 120s eviction RSS below 25 MiB",
            "wiki/candle-metal-eviction.md",
        ),
        (
            "PolicyConfig commercial_safe CC BY-NC jina ColQwen2.5 Marker MinerU",
            "wiki/license-policy-gate.md",
        ),
        (
            "standalone lance_outbox ZERO ON DELETE CASCADE crash-kill delete tombstones 0 ghost chunks",
            "wiki/lance-outbox-tombstones.md",
        ),
        (
            "bi-temporal mask valid_until before sparse push-PPR",
            "wiki/bitemporal-masking.md",
        ),
        (
            "hub degree normalization hub_norm_table deg 0.6 CSR transitions",
            "wiki/hub-normalization.md",
        ),
        (
            "untrusted_external raw HITL staging epistemic boundary",
            "wiki/epistemic-boundary.md",
        ),
        (
            "FrozenCsr DeltaOverlay swap_delta_overlay ArcSwap",
            "wiki/adr-csr-delta-overlay.md",
        ),
        (
            "ChunkerConfig chunk_markdown_ast GFM Table Atomic standalone",
            "wiki/rfc-ast-markdown-chunker.md",
        ),
        (
            "Blake3CasValidator verify_cas_blake3 optimistic concurrency",
            "wiki/rfc-blake3-cas-protocol.md",
        ),
        (
            "SpendLedger check_soft_hard_caps 8.00 9.50 burst guard",
            "wiki/spec-spend-ledger-caps.md",
        ),
        (
            "IdentifierPretokenizer CamelCase PascalCase ident_tokens BM25F",
            "wiki/spec-identifier-pretokenization.md",
        ),
        (
            "LoopbackSecurityLayer validate_host_and_origin 127.0.0.1 DNS rebinding",
            "wiki/sec-mcp-origin-csrf.md",
        ),
        (
            "close_to_cancel_sse CancellationToken HTTP stream closes",
            "wiki/pm-sse-disconnect-cancellation.md",
        ),
        (
            "schema_flat find_forbidden_schema_keywords union-free anyOf oneOf",
            "wiki/sec-union-free-mcp-schema.md",
        ),
        (
            "daemon.lock daemon_proxy POST /daemon/proxy daemon.token Bearer",
            "wiki/rfc-daemon-proxy-lock.md",
        ),
        (
            "optimize_safe cleanup_older_than 600s wal_checkpoint TRUNCATE",
            "wiki/rfc-wal-truncate-compaction.md",
        ),
        (
            "mineGitCochangeNoLocks GIT_OPTIONAL_LOCKS enable_git_cochange",
            "wiki/adr-git-cochange-opt-in.md",
        ),
        (
            "resolveWorktreeGitdirLock gitdir rebase-merge linked worktrees",
            "wiki/pm-git-worktree-lock-contention.md",
        ),
        (
            "DBSF mean 3 sigma Distribution-Based Score Fusion",
            "wiki/spec-dbsf-hybrid-fusion.md",
        ),
        (
            "compute_spearman_rank_correlation ndcg_at_10 scale-100k p95 150ms",
            "wiki/spec-spearman-ndcg-eval.md",
        ),
        (
            "CoalesceFseventsBurst debounceMs PrivacyFenceChanged",
            "wiki/pm-fsevents-burst-coalescing.md",
        ),
    ]
}

pub fn ensure_vault_config(vault: &Path) -> KbResult<KbConfig> {
    if vault.join("kb.toml").exists() {
        KbConfig::load_or_default(vault)
    } else {
        Ok(KbConfig {
            vault_root: vault.to_path_buf(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn storage_and_graph_regression_passes_phase1_invariants() {
        let report = run_storage_and_graph_regression().await.unwrap();
        assert_eq!(report.catalog_schema_version, CATALOG_SCHEMA_VERSION);
        assert!(report.catalog_read_pool_size >= 1);
        assert!(report.dual_plane_outbox_delete_filter_passed);
        assert!(report.lance_safe_retention_floor_passed);
        assert!(report.mcp_schema_union_free_passed);
        assert!(report.markdown_ast_zero_bisect_passed);
        assert!(report.csr_nodes >= 2000);
    }

    #[tokio::test]
    async fn rerank_ab_golden_set_is_deterministic_and_high_recall() {
        let cfg = KbConfig::default();
        let (r1, r2) = tokio::join!(
            run_rerank_ab_golden_set(&cfg, false),
            run_rerank_ab_golden_set(&cfg, false),
        );
        let report = r1.unwrap();
        let report2 = r2.unwrap();
        assert_eq!(report.queries_evaluated, 30);
        assert!(
            (report.baseline_rrf_ndcg10 - report2.baseline_rrf_ndcg10).abs() < 1e-12,
            "concurrent runs must be deterministic and isolated"
        );
        assert!(
            report.baseline_rrf_ndcg10 >= 0.80,
            "Phase 1 baseline hybrid NDCG@10 too low: {}",
            report.baseline_rrf_ndcg10
        );
        assert!(report.process_rss_mib.is_some_and(|rss| rss > 0.0));
    }

    #[tokio::test]
    async fn scale_latency_harness_runs_cleanly_at_small_size_with_zero_privacy_leakage() {
        let report = run_scale_latency_bench(600, 8, 64).await.unwrap();
        assert_eq!(report.chunks_indexed, 600);
        assert_eq!(report.queries_executed, 8);
        assert!(
            report.ivf_rq_indexed,
            "600 rows must trigger IVF_RQ index build"
        );
        assert_eq!(
            report.privacy_leakage_count, 0,
            "local_only secrets must never leak under McpAgent filter"
        );
        assert!(
            report.hybrid_p95_ms <= 150.0,
            "small-scale hybrid p95 exceeded 150ms: {:.2}ms",
            report.hybrid_p95_ms
        );
    }

    /// Full 100K-chunk Phase 1 Exit Gate benchmark (`p95 <= 150ms`).
    /// Run explicitly via: `cargo test -p kb-cli --release -- --ignored scale_100k_exit_gate --nocapture`
    #[tokio::test]
    #[ignore = "100K synthetic chunk Phase 1 exit gate benchmark (run with --release -- --ignored)"]
    async fn scale_100k_exit_gate() {
        let report = run_scale_latency_bench(100_000, 30, 512).await.unwrap();
        eprintln!(
            "100K Scale Report: {}",
            serde_json::to_string_pretty(&report).unwrap()
        );
        assert_eq!(report.chunks_indexed, 100_000);
        assert!(report.ivf_rq_indexed);
        assert_eq!(report.privacy_leakage_count, 0);
        assert!(
            report.gate_150ms_passed,
            "Phase 1 100K p95 latency gate FAILED: hybrid_p95_ms={:.2}ms > 150ms",
            report.hybrid_p95_ms
        );
    }
}
