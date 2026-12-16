//! Phase 1 Second Brain Engine (`kb-engine`).
//!
//! Coordinates the dual-plane storage layer (`CatalogSqliteStore` + `SearchIndex` behind
//! Guardrail #3 with zero `arrow`/`lancedb` imports), lock-free `ArcSwap` sparse push-PPR graph,
//! 3-tier fail-closed `PolicyRouter`, 2-level BLAKE3 Merkle CDC indexer, unbounded crash-safe
//! `lance_outbox` reconciler, live `.kb/local_only.ignore` privacy sweep, and zero-O(N) hybrid
//! DBSF/Convex + neural rerank + CRAG retrieval pipeline.

pub mod engine;
pub mod indexer;
pub mod jobs;
pub mod privacy_sweep;
pub mod query;
pub mod reconciler;

pub use engine::{
    AdminRequest, BrainEngine, CompactReport, GraphRequest, HealthReport, IngestRequest,
    ReadRequest, ReadResponse, WriteRequest,
};
pub use indexer::{
    IndexSummary, hydrate_live_graph_from_catalog, index_single_file, reindex_vault,
    reindex_vault_cancellable,
};
pub use jobs::{JobManager, JobRecord, JobState};
pub use privacy_sweep::{PrivacySweepReport, reload_privacy_fence_atomic, run_privacy_sweep};
pub use query::{QueryRequest, execute_query, recall_hybrid_rrf};
pub use reconciler::{
    LazySearchIndex, ReconcileSummary, StagedClaimPayload, reconcile_outbox_all,
    reconcile_outbox_batch, reconcile_tombstones_only, run_ann_synonymy_refresh,
};
