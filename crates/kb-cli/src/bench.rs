//! Systems Performance & Regression Harness (`kb bench`).
//!
//! Quality evaluation moved to the 260-query domain-agnostic hard-negative `kb eval` suite
//! (`crates/kb-engine/src/eval_runner.rs` + `eval/golden_v2.yaml`).
//!
//! `kb bench` retains systems-level verification and scale latency benchmarks:
//! 1. Host environment (`Tier A` Candle/Metal device selection, `uv` sidecar tooling, `protoc`,
//!    Obsidian `~/.obsidian-cli.sock`, macOS memory pressure, Voyage API key, fail-closed policy)
//! 2. Dual-plane storage & graph regression (slim SQLite WAL `CatalogSqliteStore` `r2d2` pool +
//!    standalone non-cascading `lance_outbox` crash-safe tombstones + Embedded LanceDB `SearchIndex`
//!    BM25F / space-partitioned vectors / safe `>=600s` compaction + `pulldown-cmark` AST zero-bisect
//!    + lock-free `ArcSwap` CSR sparse push-PPR + union-free `rmcp 3.13.0` MCP schema audit)
//! 3. 100K-chunk scale latency harness (`--scale-100k`: LanceDB `IVF_RQ` + BM25F + sparse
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
use kb_mcp::{all_tool_definitions, find_forbidden_schema_keywords};
use kb_models::{current_system_memory_pressure, finalize_mrl_vector, select_candle_device};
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
    let text = "Dual-plane LanceDB outbox crash-safe tombstone regression test";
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

    reg_ok &= catalog.delete_document_by_path("wiki/reg.md")?;
    let delete_outbox = catalog.fetch_pending_outbox(16)?;
    reg_ok &= delete_outbox
        .iter()
        .any(|row| row.entry.op == OutboxOp::Delete && row.entry.doc_id == doc_id);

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

    let compact_stats = search_index.optimize_safe(0).await?;
    let lance_safe_retention_floor_passed =
        compact_stats.effective_retention_secs >= MIN_LANCE_COMPACTION_RETENTION_SECS;

    let mut violations = Vec::new();
    for t in all_tool_definitions() {
        violations.extend(find_forbidden_schema_keywords(&t));
    }
    let mcp_schema_union_free_passed = violations.is_empty();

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

/// 100K-chunk scale latency harness (`p95 <= 150ms` @ 100K synthetic chunks).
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
            "ADR-{doc_idx:05} {} {} section-{chunk_idx} scale",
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

    let t_index = Instant::now();
    let ivf_rq_indexed = lance.ensure_ivf_rq_index(&space_id).await?;
    let _ = search_index
        .optimize_safe(MIN_LANCE_COMPACTION_RETENTION_SECS)
        .await?;
    search_index.checkout_latest().await?;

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

        let fused_doc_ids = dbsf_top_docs(&fts_hits, &vec_hits, 6);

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

fn current_process_rss_mib() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `getrusage(RUSAGE_SELF, &mut usage)` writes into stack-allocated `rusage`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        if rc == 0 && usage.ru_maxrss > 0 {
            #[cfg(target_os = "macos")]
            {
                return Some((usage.ru_maxrss as f64) / (1024.0 * 1024.0));
            }
            #[cfg(not(target_os = "macos"))]
            {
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
    async fn storage_and_graph_regression_passes_invariants() {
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

    /// Full 100K-chunk scale latency benchmark (`p95 <= 150ms`).
    /// Run explicitly via: `cargo test -p kb-cli --release -- --ignored scale_100k_exit_gate --nocapture`
    #[tokio::test]
    #[ignore = "100K synthetic chunk scale latency benchmark (run with --release -- --ignored)"]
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
            "100K p95 latency gate FAILED: hybrid_p95_ms={:.2}ms > 150ms",
            report.hybrid_p95_ms
        );
    }
}
