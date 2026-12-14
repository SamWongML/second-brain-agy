pub mod git;
pub mod graph;
pub mod store;
pub mod vector;
pub mod watcher;
pub mod writer;

pub use git::{CochangeEdge, is_git_operation_locked, mine_git_cochange_edges, resolve_git_dir};
pub use graph::{
    CsrEdge, DEFAULT_EXPAND_MAX_EDGES, DEFAULT_EXPAND_MAX_NODES, DeltaOverlay, EdgeKind,
    ExpandOptions, ExpandedEdge, FrozenCsr, GraphEdgeInput, GraphExpansionResult, GraphSnapshot,
    LiveGraph, NodeId, NodeKind, NodeMeta,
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
