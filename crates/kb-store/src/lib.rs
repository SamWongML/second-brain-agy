//! Hybrid dual-plane storage & lock-free CSR graph crate for `second-brain-agy`.
//!
//! **Guardrail #3 (Strict Isolation):** Zero `arrow_*` or `lancedb` types appear in any public
//! signature exported by `kb-store`; all columnar Arrow & LanceDB types remain private inside
//! `lance_index` behind [`SearchIndex`].

pub mod catalog_sqlite;
pub mod git;
pub mod graph;
pub mod graph_csr;
pub mod lance_index;
pub mod search_trait;
pub mod store;
pub mod vector;
pub mod watcher;
pub mod writer;

pub use catalog_sqlite::{
    CATALOG_SCHEMA_VERSION, CatalogChunkManifest, CatalogDocument, CatalogDocumentBundle,
    CatalogHeading, CatalogLink, CatalogOutboxRow, CatalogSqliteStore, CatalogStats,
    CatalogTaxonomySummary, CatalogUpsertOutcome, DocConversionMetric, DocGapCluster, DocGapReport,
    DocLinksSummary, GAP_CLUSTER_MIN_JACCARD, LOW_CONVERSION_MAX_RATE,
    LOW_CONVERSION_MIN_IMPRESSIONS, LibraryVersionSummary, McpTrajectoryEvent, StagedCatalogChunk,
    TrajectoryAnalyticsReport,
};
pub use git::{CochangeEdge, is_git_operation_locked, mine_git_cochange_edges, resolve_git_dir};
pub use graph_csr::{
    AnnSynonymyConfig, CsrEdge, DEFAULT_EXPAND_MAX_EDGES, DEFAULT_EXPAND_MAX_NODES,
    DEFAULT_PPR_ALPHA, DEFAULT_PPR_EPSILON, DeltaOverlay, EdgeKind, ExpandOptions, ExpandedEdge,
    FrozenCsr, GraphEdgeInput, GraphExpansionResult, GraphSnapshot, LiveGraph, NodeId, NodeKind,
    NodeMeta, PushPprStats, discover_ann_synonymy_edges, has_conflicting_digit_sequences,
};
pub use lance_index::{
    CLAIMS_TABLE_PREFIX, FTS_AUTO_INDEX_THRESHOLD, FTS_TABLE_NAME, IVF_RQ_MIN_ROWS,
    LanceSearchIndex, VEC_TABLE_PREFIX, claims_vec_table_name,
};
pub use search_trait::{
    BoxFuture, ClaimNeighbor, CompactionStats, FtsHit, IndexChunkDoc, IndexClaimRecord,
    IndexVectorRecord, LivePrivacyPredicate, SearchFilter as IndexSearchFilter, SearchIndex,
    VecHit, passes_exact_post_filters,
};
pub use store::{
    DocumentBundle, PrivacySweepStats, RetrievalStore, SCHEMA_VERSION, ScoredChunk, ScoredTriple,
    SearchFilter, SqliteRetrievalStore, StoreStats, build_safe_fts5_query,
};
pub use vector::{
    cosine_f32, decode_f32_blob, decode_i8_blob, dot_i8, encode_f32_blob, encode_i8_blob,
    mrl_truncate_and_normalize, quantize_i8,
};
pub use watcher::{
    WatchBatch, WatchEvent, is_privacy_fence_path, should_ignore_path, spawn_vault_watcher,
};
pub use writer::{
    HostObsidianProbe, ObsidianProbe, VaultWriter, WriteLoopBreaker, WriteOutcome, WriteState,
    WriteWal,
};
