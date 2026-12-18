//! Phase 2 Second Brain Engine (`kb-engine`).
//!
//! Coordinates the dual-plane storage layer (`CatalogSqliteStore` + `SearchIndex` behind
//! Guardrail #3 with zero `arrow`/`lancedb` imports), lock-free `ArcSwap` sparse push-PPR graph,
//! 3-tier fail-closed `PolicyRouter`, 2-level BLAKE3 Merkle CDC indexer, unbounded crash-safe
//! `lance_outbox` reconciler, live `.kb/local_only.ignore` privacy sweep, Tier-0 CAG Hot-Core
//! compiler, 4-tier progressive disclosure retrieval (`kb_search`/`kb_outline`/`kb_read`/`kb_traverse`),
//! and optional OpenTelemetry OTLP span export.

pub mod cag_compiler;
pub mod engine;
pub mod eval_runner;
pub mod indexer;
pub mod jobs;
pub mod otel;
pub mod privacy_sweep;
pub mod query;
pub mod reconciler;

pub use cag_compiler::{
    HOT_CORE_URI, HotCoreDocument, HotCoreLibraryEntry, HotCoreTaxonomy, clamp_hot_core_budget,
    compile_hot_core,
};
pub use engine::{
    AdminRequest, BrainEngine, CompactReport, GraphRequest, HealthReport, IngestRequest,
    OutlineHeadingItem, OutlineLinkItem, OutlineRequest, OutlineResponse, ProposeRequest,
    READ_INCLUDE_PARENT_MAX_TOKENS, ReadRequest, ReadResponse, TraverseRequest, WriteRequest,
};
pub use eval_runner::{
    DEFAULT_GOLDEN_V2_YAML, EvalGateThresholds, EvalReport, EvalRunOptions, EvalSummaryMetrics,
    GateCheckResult, GoldenDocument, GoldenEvalSuite, GoldenQuery, LivePrivacyRaceConfig,
    MANDATORY_SLICES, QueryDiagnostic, RelevantDocSpec, SliceEvalReport, TraverseCheckSpec,
    V1ComparisonReport, compute_chroma_token_recall_and_iou, compute_mrr_at_k, compute_ndcg_at_k,
    compute_recall_at_k, format_eval_report_table, run_golden_eval, run_golden_eval_default,
};
pub use indexer::{
    IndexSummary, hydrate_live_graph_from_catalog, index_single_file, reindex_vault,
    reindex_vault_cancellable,
};
pub use jobs::{JobManager, JobRecord, JobState};
pub use kb_core::{DEFAULT_HOT_CORE_MAX_TOKENS, HARD_CAP_HOT_CORE_MAX_TOKENS};
pub use kb_store::{DocConversionMetric, DocGapCluster, DocGapReport};
pub use otel::{
    OtelGuard, init_tracing_from_config, init_tracing_with_otel, normalize_otlp_traces_endpoint,
};
pub use privacy_sweep::{PrivacySweepReport, reload_privacy_fence_atomic, run_privacy_sweep};
pub use query::{
    QueryRequest, SearchCard, SearchFrontier, SearchOutlineStub, SearchRelatedNode, SearchRequest,
    SearchResponse, execute_query, execute_search, recall_hybrid_rrf, redact_query_for_telemetry,
};
pub use reconciler::{
    LazySearchIndex, ReconcileSummary, StagedClaimPayload, reconcile_outbox_all,
    reconcile_outbox_batch, reconcile_tombstones_only, run_ann_synonymy_refresh,
};
