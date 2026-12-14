//! Phase 1 Model, Inference Router, Sidecar IPC & Voyage HTTP/2 Crate (`kb-models`).
//!
//! Architecture (ADR-004):
//! - **Tier A (Pure-Rust Default):** In-process `fastembed` v7 Candle/Metal (`Qwen3-Embedding-0.6B`
//!   + `Qwen3-Reranker-0.6B`) with lazy loading, 120s idle eviction, and macOS memory-pressure hook.
//! - **Tier B (Optional `uv` Sidecar):** Unix Domain Socket JSON-RPC 2.0 client (`.kb/sidecar.sock`)
//!   for Apple Silicon MLX (`Qwen3-4B` / `voyage-4-nano`), MIT `Docling` PDF/DOCX/PPTX ETL, and
//!   Apache-2.0 `Crawl4AI` web ETL with SSRF localhost protection.
//! - **Tier C (Opt-In Cloud Boost):** Voyage AI HTTP/2 client (`voyage-4-large`, `voyage-context-3`,
//!   `rerank-2.5`) guarded by fail-closed `Privacy::LocalOnly` zero-egress firewall and
//!   `.kb/spend.sqlite` circuit breakers.
//! - **Fail-Closed License Gate & Policy Router:** Commercial-safe default blocking non-commercial
//!   and restricted-ETL weights (`jina-*`, `ColQwen2.5`, `Marker`/`Surya`, `MinerU`) unless
//!   explicitly unlocked. Zero silent lexical fallback degradation.

mod cloud_util;
pub mod cloud_voyage;
pub mod common;
pub mod deterministic;
pub mod embedder_candle;
pub mod idle_slot;
pub mod policy_router;
pub mod reranker_local;
pub mod sidecar_client;

pub use cloud_voyage::{
    VOYAGE_4_LARGE_USD_PER_1M, VOYAGE_4_LITE_USD_PER_1M, VOYAGE_4_USD_PER_1M,
    VOYAGE_CONTEXT_3_USD_PER_1M, VOYAGE_RERANK_25_LITE_USD_PER_1M, VOYAGE_RERANK_25_USD_PER_1M,
    VoyageClient, VoyageContextDocument, VoyageContextEmbedResult, VoyageEmbedItem,
    VoyageEmbedResult, VoyageInputType, VoyageRerankResult, voyage_usd_per_1m_tokens,
};
pub use common::{
    DeterministicHashEmbedder, EmbedOutcome, EmbedTask, QWEN3_QUERY_INSTRUCTION, RerankCandidate,
    RerankOutcome, RerankScore, RoutedEmbedding, cmp_score_desc, escape_untrusted_delimiters,
    finalize_mrl_vector, format_qwen3_query, sigmoid, wrap_untrusted_data,
};
pub use deterministic::{
    DeterministicLink, DeterministicLinkKind, apply_graph_overrides, extract_deterministic_links,
    extract_deterministic_links_with_fields, load_graph_overrides, parse_canonical_claims_markdown,
};
pub use embedder_candle::{
    CandleDeviceChoice, CandleEmbedBackend, CandleEmbedFactory, CandleQwen3Embedder,
    select_candle_device,
};
pub use idle_slot::{
    ActiveModelGuard, IdleModelSlot, MemoryPressureLevel, current_system_memory_pressure,
};
pub use policy_router::{EmbedderRouter, PolicyRouter, RerankerRouter, validate_tier_a_licenses};
pub use reranker_local::{CandleQwen3Reranker, CandleRerankBackend, CandleRerankFactory};
pub use sidecar_client::{
    CrawlUrlMetadata, CrawlUrlResult, MAX_SIDECAR_FRAME_BYTES, ParseDocumentRequest,
    ParsedDocumentMetadata, ParsedDocumentResult, SidecarCapabilities, SidecarClient,
    SidecarEmbedResponse, SidecarEvictResponse, SidecarHealth, SidecarRerankResponse,
    SidecarRerankScore, SidecarShutdownResponse,
};
