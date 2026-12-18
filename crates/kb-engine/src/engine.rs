//! Unified Phase 1 `BrainEngine` implementing all 6 MCP tools, `kb://` resources, CLI workflows,
//! dual-plane storage (`CatalogSqliteStore` + `LazySearchIndex` behind `SearchIndex`), lock-free
//! sparse push-PPR `LiveGraph`, 3-tier fail-closed `PolicyRouter`, live `.kb/local_only.ignore`
//! `ArcSwap` privacy sweep, unbounded `lance_outbox` reconciler, safe `>= 600s` idle compaction,
//! 120s Tier A Candle idle eviction reapers, and multi-format `SidecarClient` ingestion.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::Utc;
use kb_core::{
    AuthorityTier, CallerContext, ChunkRecord, DEFAULT_LOCAL_ONLY_IGNORE_CONTENT, DocStatus,
    FlatYamlValue, Frontmatter, HeadingNode, InferenceTier, KbConfig, KbError, KbResult,
    LocalOnlyPrivacyFence, PolicyVerificationReport, PrivacyLevel, QueryResponse, ReadView,
    SpendLedger, SpendStatus, TelemetryStore, TrustTier, blake3_hex, canonical_vault_rel_path,
    estimate_tokens, extract_section, is_forbidden_config_or_override_path, is_markdown_path,
    normalize_vault_path, parse_date_to_epoch, parse_frontmatter, parse_markdown, patch_auto_fence,
    patch_frontmatter_lossless, patch_section, render_frontmatter, resolve_relative_vault_link,
    resolve_vault_path, split_frontmatter, validate_mcp_read_path, validate_mcp_write_path,
};
use kb_models::{
    CandleQwen3Reranker, CandleRerankFactory, EmbedderRouter, PolicyRouter, RerankerRouter,
    SidecarClient, apply_graph_overrides, load_graph_overrides, parse_canonical_claims_markdown,
};
use kb_store::{
    CatalogDocument, CatalogHeading, CatalogLink, CatalogSqliteStore, CatalogStats,
    CompactionStats, CsrEdge, DocGapReport, EdgeKind, ExpandOptions, GraphExpansionResult,
    LiveGraph, McpTrajectoryEvent, NodeKind, VaultWriter, WriteLoopBreaker, WriteOutcome,
    spawn_vault_watcher,
};
use parking_lot::Mutex;
use percent_encoding::percent_decode_str;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::cag_compiler::{HOT_CORE_URI, HotCoreDocument, compile_hot_core};
use crate::indexer::{
    IndexSummary, hydrate_live_graph_from_catalog, index_single_file_with_fence, reindex_vault,
    reindex_vault_cancellable,
};
use crate::jobs::{JobManager, JobRecord};
use crate::privacy_sweep::{PrivacySweepReport, reload_privacy_fence_atomic, run_privacy_sweep};
use crate::query::{
    QueryRequest, SearchRequest, SearchResponse, execute_query, execute_search,
    materialize_visible_conflicts, recall_hybrid_rrf,
};
use crate::reconciler::{
    LazySearchIndex, ReconcileSummary, reconcile_outbox_all, reconcile_tombstones_only,
    run_ann_synonymy_refresh, run_safe_lance_optimize,
};

/// Hard token ceiling for Tier-3 `kb_read(include_parent=true)` parent section expansion (Blueprint §2.6).
pub const READ_INCLUDE_PARENT_MAX_TOKENS: usize = 1_500;

// =============================================================================
// Tool Request / Response Payloads (Strictly Flat, Zero Union Types)
// =============================================================================

/// Tier-2 `kb_outline` request accepting a `doc_id`, vault-relative path, or `kb://` URI.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutlineRequest {
    pub target: String,
    #[serde(default)]
    pub session_id: Option<String>,
}

/// PageIndex L1 heading tree entry returned by `kb_outline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineHeadingItem {
    pub section_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_section_id: Option<String>,
    pub level: u8,
    pub title: String,
    pub breadcrumb: String,
    pub line_start: usize,
    pub line_end: usize,
    pub token_count: usize,
}

/// Compact typed incoming/outgoing link summary returned by `kb_outline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineLinkItem {
    pub edge_kind: String,
    pub target_key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence_span: Option<String>,
}

/// Tier-2 `kb_outline` response payload (~200–500 tokens): PageIndex heading tree, frontmatter
/// metadata, and live-privacy-filtered incoming/outgoing typed link summaries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineResponse {
    pub doc_id: String,
    pub path: String,
    pub uri: String,
    pub title: String,
    pub doc_type: String,
    pub authority_tier: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_range: Option<String>,
    pub tags: Vec<String>,
    pub token_count: usize,
    pub blake3_hash: String,
    pub headings: Vec<OutlineHeadingItem>,
    pub outgoing_links: Vec<OutlineLinkItem>,
    pub incoming_links: Vec<OutlineLinkItem>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadRequest {
    pub target: String,
    #[serde(default)]
    pub view: ReadView,
    #[serde(default)]
    pub section: Option<String>,
    /// Exact `section_id` or heading breadcrumb selector from `kb_search` / `kb_outline`.
    #[serde(default)]
    pub section_id: Option<String>,
    /// Expand section read to parent heading ONLY when combined parent section tokens <= 1,500.
    #[serde(default)]
    pub include_parent: bool,
    #[serde(default)]
    pub line_start: Option<usize>,
    #[serde(default)]
    pub line_end: Option<usize>,
    /// 1-based visual page / diagram index for `view = "visual_page"`.
    #[serde(default)]
    pub page_num: Option<usize>,
    /// Optional explicit view override string (`section | lines | frontmatter | full | visual_page`).
    #[serde(default)]
    pub view_override: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_id: Option<String>,
    pub path: String,
    pub uri: String,
    pub view: String,
    pub hash: String,
    pub content: serde_json::Value,
    pub line_start: Option<usize>,
    pub line_end: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breadcrumb: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expanded_to_parent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphRequest {
    pub seed_ids: Vec<String>,
    #[serde(default = "default_dir")]
    pub direction: String,
    #[serde(default)]
    pub edge_types: Vec<String>,
    #[serde(default = "default_hops")]
    pub hops: usize,
    pub as_of: Option<String>,
}

impl Default for GraphRequest {
    fn default() -> Self {
        Self {
            seed_ids: Vec::new(),
            direction: default_dir(),
            edge_types: Vec::new(),
            hops: default_hops(),
            as_of: None,
        }
    }
}

/// Phase 2 Tier-4 `kb_traverse` request alias (1–5 seeds, 1–2 hops, typed edges, bi-temporal `as_of`).
pub type TraverseRequest = GraphRequest;

fn default_dir() -> String {
    "both".to_string()
}
fn default_hops() -> usize {
    1
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WriteRequest {
    pub action: String,
    pub path: String,
    pub content: Option<String>,
    pub section: Option<String>,
    pub if_match_hash: Option<String>,
    #[serde(default)]
    pub unset_fields: Vec<String>,
    // Strictly flat Obsidian-native frontmatter patch fields (ZERO `repo`)
    pub title: Option<String>,
    #[serde(rename = "type")]
    pub doc_type: Option<String>,
    pub status: Option<String>,
    #[serde(default)]
    pub authority_tier: Option<String>,
    #[serde(default)]
    pub superseded_by: Option<String>,
    pub trust_tier: Option<String>,
    pub pinned: Option<bool>,
    pub privacy: Option<String>,
    pub tags: Option<Vec<String>>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub supersedes: Option<Vec<String>>,
    pub depends_on: Option<Vec<String>>,
    #[serde(default)]
    pub applies_to: Option<Vec<String>>,
    #[serde(default)]
    pub postmortem_of: Option<Vec<String>>,
    #[serde(default)]
    pub cites: Option<Vec<String>>,
    #[serde(default)]
    pub implements_policy: Option<Vec<String>>,
    #[serde(default)]
    pub contradicts: Option<Vec<String>>,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub source_url: Option<String>,
}

/// Phase 2 Write-Back `kb_propose` request alias (refactored from `kb_write` with Obsidian CAS).
pub type ProposeRequest = WriteRequest;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRequest {
    /// `"local_file" | "local_markdown" | "web_clip" | "pdf_text" | "pdf_doc" | "office_doc" | "web_url" | "llms_txt"`
    pub source_kind: String,
    pub target_name: String,
    pub content: Option<String>,
    pub source_path: Option<String>,
    pub source_url: Option<String>,
    pub title: Option<String>,
    pub privacy: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdminRequest {
    pub action: String, // "status" | "health" | "spend" | "conflicts" | "verify_policy" | "reindex" | "compact" | "clear_billing_paused" | "doc_gaps" | "eval_summary"
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub as_of: Option<String>,
    /// Lookback window in days for `action = "doc_gaps"` (default 30).
    #[serde(default)]
    pub window_days: Option<u32>,
}

/// Lightweight O(1) health snapshot returned by `kb://status`, `kb status`, and `kb_admin`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthReport {
    pub status: String,
    pub vault_root: String,
    pub store: CatalogStats,
    pub graph_nodes: usize,
    pub graph_live_edges: usize,
    pub graph_delta_len: usize,
    pub active_tier: InferenceTier,
    pub embedder_model: String,
    pub embedder_loaded: bool,
    pub reranker_model: String,
    pub reranker_loaded: bool,
    pub sidecar_enabled: bool,
    pub uncommitted_wal: usize,
}

/// Summary returned by [`BrainEngine::compact`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactReport {
    pub delta_edges_compacted: usize,
    pub lance: CompactionStats,
    pub synonymy_edges: usize,
}

/// Core single-writer Phase 1 Second Brain daemon engine.
pub struct BrainEngine {
    pub config: KbConfig,
    pub catalog: Arc<CatalogSqliteStore>,
    pub search: Arc<LazySearchIndex>,
    pub graph: Arc<LiveGraph>,
    pub router: Arc<PolicyRouter>,
    pub writer: Arc<VaultWriter>,
    pub spend: Arc<Mutex<SpendLedger>>,
    pub telemetry: Arc<Mutex<TelemetryStore>>,
    pub privacy_fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>,
    pub jobs: Arc<JobManager>,
    pub reindex_lock: Arc<tokio::sync::Mutex<()>>,
    pub outbox_lock: Arc<tokio::sync::Mutex<()>>,
    pub last_activity: Arc<Mutex<Instant>>,
    pub shutdown_notify: Arc<Notify>,
    pub cancel_token: CancellationToken,
    boot_tombstones_reconciled: AtomicBool,
}

fn offline_unavailable_rerank_factory() -> CandleRerankFactory {
    Arc::new(|_cfg| {
        Err(KbError::Internal(
            "offline_test_mode: Tier A neural reranker disabled to avoid network download".into(),
        ))
    })
}

impl BrainEngine {
    /// Initialize canonical vault directories (`raw/`, `wiki/`, `wiki/claims/`, `proposed/`, `.kb/`)
    /// plus starter `kb.toml`, `.kb/local_only.ignore`, and Git-tracked `wiki/_graph_overrides.yaml`.
    pub fn init_vault(vault_root: &Path) -> KbResult<KbConfig> {
        for dir in [
            "raw",
            "wiki",
            "wiki/claims",
            "proposed",
            "proposed/lessons",
            ".kb",
            ".kb/tmp",
            ".kb/conflicts",
        ] {
            std::fs::create_dir_all(vault_root.join(dir))?;
        }

        let cfg_path = vault_root.join("kb.toml");
        if !cfg_path.exists() {
            let default_cfg = KbConfig {
                vault_root: PathBuf::from("."),
                ..Default::default()
            };
            let serialized = toml::to_string_pretty(&default_cfg)
                .map_err(|e| KbError::Internal(e.to_string()))?;
            std::fs::write(&cfg_path, serialized)?;
        }

        let overrides_path = vault_root.join("wiki/_graph_overrides.yaml");
        if !overrides_path.exists() {
            std::fs::write(
                &overrides_path,
                "# Git-tracked reindex-safe human graph overrides\nsuppress: []\naliases: {}\noverrides: []\n",
            )?;
        }

        let local_only_ignore = vault_root.join(".kb/local_only.ignore");
        if !local_only_ignore.exists() {
            std::fs::write(&local_only_ignore, DEFAULT_LOCAL_ONLY_IGNORE_CONTENT)?;
        }

        let gitignore = vault_root.join(".gitignore");
        if !gitignore.exists() {
            std::fs::write(&gitignore, ".kb/\n.DS_Store\n")?;
        }

        KbConfig::load_or_default(vault_root)
    }

    /// Synchronously open a Phase 1 `BrainEngine` backed by `CatalogSqliteStore` (`.kb/catalog.db`),
    /// lazy single-flight `LanceSearchIndex` (`.kb/search.lance/`), lock-free sparse push-PPR
    /// `LiveGraph`, and fail-closed 3-tier `PolicyRouter`.
    ///
    /// When `offline_embedder == true`, uses pure-Rust `DeterministicHashEmbedder` and an explicit
    /// offline-unavailable reranker factory (ZERO network downloads, ZERO silent lexical fallback).
    pub fn open(config: KbConfig, offline_embedder: bool) -> KbResult<Arc<Self>> {
        config.validate_policy()?;
        std::fs::create_dir_all(config.kb_dir())?;

        let spend = Arc::new(Mutex::new(SpendLedger::open(
            &config.spend_db_path(),
            config.cloud.soft_cap_usd,
            config.cloud.hard_cap_usd,
            config.cloud.burst_10m_cap_usd,
        )?));

        let initial_fence = LocalOnlyPrivacyFence::load_for_vault(
            &config.vault_root,
            &config.local_only_ignore_path(),
        );
        let privacy_fence = Arc::new(ArcSwap::from_pointee(initial_fence));

        let router = if offline_embedder {
            let sidecar = if config.sidecar.enabled {
                Some(SidecarClient::new(
                    config.sidecar.clone(),
                    config.policy.clone(),
                    config.vault_root.clone(),
                )?)
            } else {
                None
            };
            let embedder = EmbedderRouter::offline_deterministic(
                config.inference.tier_a.mrl_dim,
                config.policy.clone(),
            )?;
            let tier_a_reranker = Arc::new(CandleQwen3Reranker::with_factory(
                config.inference.tier_a.clone(),
                config.policy.clone(),
                offline_unavailable_rerank_factory(),
            )?);
            let reranker = RerankerRouter::new(
                config.inference.clone(),
                config.policy.clone(),
                tier_a_reranker,
                sidecar.clone(),
                None,
            )?;
            PolicyRouter::new(
                config.policy.clone(),
                config.inference.clone(),
                embedder,
                reranker,
                sidecar,
            )?
            .with_shared_privacy_fence(Arc::clone(&privacy_fence))
        } else {
            PolicyRouter::from_config(&config, Arc::clone(&spend))?
                .with_shared_privacy_fence(Arc::clone(&privacy_fence))
        };

        let search = Arc::new(LazySearchIndex::new_lance(
            config.lance_dir(),
            config.storage.clone(),
        ));

        Self::open_internal(config, Arc::new(router), search, spend, privacy_fence)
    }

    /// Asynchronously open `BrainEngine`, eagerly initializing Embedded LanceDB and replaying any
    /// crash-surviving `lance_outbox` rows immediately on boot.
    pub async fn open_async(config: KbConfig, offline_embedder: bool) -> KbResult<Arc<Self>> {
        let engine = Self::open(config, offline_embedder)?;
        engine.search.ensure_open().await?;
        let _ = engine.reconcile_outbox().await?;
        engine
            .boot_tombstones_reconciled
            .store(true, Ordering::Release);
        Ok(engine)
    }

    /// Open `BrainEngine` with an injected [`PolicyRouter`] and [`LazySearchIndex`] (for tests
    /// verifying custom Candle factories, idle model eviction, mock sidecars, or mock search planes).
    pub fn open_with_router_and_search(
        config: KbConfig,
        router: Arc<PolicyRouter>,
        search: Arc<LazySearchIndex>,
    ) -> KbResult<Arc<Self>> {
        config.validate_policy()?;
        std::fs::create_dir_all(config.kb_dir())?;
        let spend = Arc::new(Mutex::new(SpendLedger::open(
            &config.spend_db_path(),
            config.cloud.soft_cap_usd,
            config.cloud.hard_cap_usd,
            config.cloud.burst_10m_cap_usd,
        )?));
        let initial_fence = LocalOnlyPrivacyFence::load_for_vault(
            &config.vault_root,
            &config.local_only_ignore_path(),
        );
        let privacy_fence = Arc::new(ArcSwap::from_pointee(initial_fence));
        let shared_router = Arc::new(
            (*router)
                .clone()
                .with_shared_privacy_fence(Arc::clone(&privacy_fence)),
        );
        Self::open_internal(config, shared_router, search, spend, privacy_fence)
    }

    fn open_internal(
        config: KbConfig,
        router: Arc<PolicyRouter>,
        search: Arc<LazySearchIndex>,
        spend: Arc<Mutex<SpendLedger>>,
        privacy_fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>,
    ) -> KbResult<Arc<Self>> {
        let catalog = Arc::new(CatalogSqliteStore::open_with_config(
            &config.catalog_db_path(),
            &config.storage,
        )?);
        let telemetry = Arc::new(Mutex::new(TelemetryStore::open(
            &config.telemetry_db_path(),
        )?));

        let loop_breaker = WriteLoopBreaker::new(config.writer.write_loop_ttl_secs);
        let writer = Arc::new(VaultWriter::new(config.clone(), loop_breaker)?);

        let graph = Arc::new(LiveGraph::new(config.storage.delta_compaction_threshold));
        let initial_fence = privacy_fence.load_full();
        let _ = hydrate_live_graph_from_catalog(&config, &catalog, &graph, &initial_fence)?;

        Ok(Arc::new(Self {
            config,
            catalog,
            search,
            graph,
            router,
            writer,
            spend,
            telemetry,
            privacy_fence,
            jobs: Arc::new(JobManager::new()),
            reindex_lock: Arc::new(tokio::sync::Mutex::new(())),
            outbox_lock: Arc::new(tokio::sync::Mutex::new(())),
            last_activity: Arc::new(Mutex::new(Instant::now())),
            shutdown_notify: Arc::new(Notify::new()),
            cancel_token: CancellationToken::new(),
            boot_tombstones_reconciled: AtomicBool::new(false),
        }))
    }

    pub fn touch_activity(&self) {
        *self.last_activity.lock() = Instant::now();
    }

    /// Access the unified 3-tier fail-closed [`PolicyRouter`].
    pub fn policy_router(&self) -> &Arc<PolicyRouter> {
        &self.router
    }

    /// Access the optional lazy-reaped [`SidecarClient`] when `[sidecar] enabled = true`.
    pub fn sidecar(&self) -> Option<&SidecarClient> {
        self.router.sidecar()
    }

    /// Signal graceful shutdown to all background watcher, reconciler, and idle eviction tasks.
    pub fn shutdown(&self) {
        self.cancel_token.cancel();
        self.shutdown_notify.notify_waiters();
    }

    /// Return the cached live `ArcSwap<LocalOnlyPrivacyFence>` in O(1) with **ZERO disk I/O**.
    ///
    /// Updated atomically via [`Self::reload_privacy_fence`] / [`Self::reconcile_privacy_fence`]
    /// whenever `.kb/local_only.ignore` changes on disk.
    pub fn current_privacy_fence(&self) -> Arc<LocalOnlyPrivacyFence> {
        self.privacy_fence.load_full()
    }

    /// Reload `.kb/local_only.ignore` from disk and atomically swap the live `ArcSwap` fence
    /// (immediately closing the live-edit privacy window for all concurrent queries).
    pub fn reload_privacy_fence(&self) -> Arc<LocalOnlyPrivacyFence> {
        reload_privacy_fence_atomic(&self.config, &self.privacy_fence)
    }

    /// Atomically swap `.kb/local_only.ignore`, sweep SQLite WAL + `lance_outbox`, flush
    /// `UpdatePrivacy` changes into LanceDB immediately, and scrub `LiveGraph`.
    pub async fn reconcile_privacy_fence(&self) -> KbResult<PrivacySweepReport> {
        let _guard = self.outbox_lock.lock().await;
        run_privacy_sweep(
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            &self.privacy_fence,
        )
        .await
    }

    /// Drain all pending `lance_outbox` entries idempotently (with Guardrail #1 freshness check
    /// and `checkout_latest()` visibility refresh).
    pub async fn reconcile_outbox(&self) -> KbResult<ReconcileSummary> {
        let _guard = self.outbox_lock.lock().await;
        let fence = self.current_privacy_fence();
        let res = reconcile_outbox_all(
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.router,
            &fence,
            None,
        )
        .await?;
        self.boot_tombstones_reconciled
            .store(true, Ordering::Release);
        Ok(res)
    }

    /// Lightweight MCP discovery hook (no-op by design so parked idle RSS stays `<= 25 MiB`
    /// until the first real query or ingest lazily loads Tier A Candle weights).
    pub fn warmup_embedder_detached(&self) {}

    /// Spawn background FSEvents watcher + immediate `.kb/local_only.ignore` privacy sweep +
    /// boot & live unbounded `lance_outbox` reconciler + 30s idle compaction (`>= 600s` retention)
    /// + 120s Tier A Candle idle eviction & macOS memory-pressure reapers.
    pub fn spawn_background_services(self: &Arc<Self>) -> KbResult<notify::RecommendedWatcher> {
        let (watcher, mut batch_rx) =
            spawn_vault_watcher(self.config.vault_root.clone(), self.writer.loop_breaker())?;

        // Spawn dedicated 120s idle eviction & macOS VM memory-pressure reapers for Tier A Candle.
        let _reapers = self.router.spawn_idle_reapers(self.cancel_token.clone());

        let engine = self.clone();
        tokio::spawn(async move {
            // Replay any crash-surviving delete tombstones or pending upserts on daemon boot!
            if engine.catalog.stats().pending_outbox_count > 0 {
                if let Err(e) = engine.reconcile_outbox().await {
                    tracing::warn!(error = %e, "boot outbox reconciliation encountered error");
                }
            } else {
                engine
                    .boot_tombstones_reconciled
                    .store(true, Ordering::Release);
            }

            let mut idle_tick = tokio::time::interval(Duration::from_secs(10));
            let mut last_idle_compacted_at: Option<Instant> = None;

            loop {
                tokio::select! {
                    Some(batch) = batch_rx.recv() => {
                        engine.touch_activity();
                        last_idle_compacted_at = None;

                        if batch.privacy_fence_changed
                            && let Err(e) = engine.reconcile_privacy_fence().await
                        {
                            tracing::warn!(error = %e, "live privacy fence sweep failed");
                        }

                        let overrides = load_graph_overrides(&engine.config.graph_overrides_path());
                        let fence = engine.current_privacy_fence();

                        for rel in &batch.removed {
                            if engine.catalog.delete_document_by_path(rel).unwrap_or(false) {
                                engine.graph.apply_doc_delta(rel, Vec::new());
                            }
                        }
                        for rel in &batch.changed {
                            if let Err(e) = index_single_file_with_fence(
                                &engine.config,
                                &engine.catalog,
                                &engine.graph,
                                &engine.router,
                                &overrides,
                                &fence,
                                rel,
                            ) {
                                tracing::warn!(path = %rel, error = %e, "watcher single-file CDC failed");
                            }
                        }

                        // Drain `lance_outbox` unconditionally (FTS + Vec + Claims + Deletes).
                        if let Err(e) = engine.reconcile_outbox().await {
                            tracing::warn!(error = %e, "background outbox reconciliation deferred");
                        }
                    }
                    _ = idle_tick.tick() => {
                        // Retry any previously failed outbox items in the background.
                        if engine.catalog.stats().pending_outbox_count > 0
                            && let Err(e) = engine.reconcile_outbox().await
                        {
                            tracing::warn!(error = %e, "idle outbox retry deferred");
                        }

                        let idle_secs = engine.last_activity.lock().elapsed().as_secs();
                        if idle_secs >= engine.config.storage.idle_compaction_secs
                            && last_idle_compacted_at.is_none()
                        {
                            match engine.compact().await {
                                Ok(_) => {
                                    last_idle_compacted_at = Some(Instant::now());
                                }
                                Err(e) => {
                                    tracing::warn!(error = %e, "idle compaction skipped");
                                }
                            }
                        }

                        // Belt-and-suspenders idle model eviction check alongside dedicated reapers.
                        engine.router.evict_idle_models();
                    }
                    _ = engine.cancel_token.cancelled() => break,
                    _ = engine.shutdown_notify.notified() => break,
                }
            }
        });

        Ok(watcher)
    }

    // =========================================================================
    // Tool 1: kb_query (Zero O(N) Pre-Flight + Live Privacy + DBSF + Push-PPR + Neural Rerank)
    // =========================================================================
    pub async fn kb_query(
        &self,
        req: &QueryRequest,
        caller: CallerContext,
    ) -> KbResult<QueryResponse> {
        self.touch_activity();

        // Boot safety: if `BrainEngine::open` was called synchronously after a crash-kill delete
        // and tombstones remain in `lance_outbox`, replay Delete/UpdatePrivacy entries BEFORE
        // executing the query so readers observe **0 ghost chunks** and **0 stale privacy flags**!
        if !self.boot_tombstones_reconciled.load(Ordering::Acquire) {
            if self.catalog.stats().pending_outbox_count > 0 {
                let _guard = self.outbox_lock.lock().await;
                if !self.boot_tombstones_reconciled.load(Ordering::Acquire) {
                    let _ = reconcile_tombstones_only(
                        &self.config,
                        &self.catalog,
                        self.search.as_ref(),
                        &self.router,
                    )
                    .await?;
                    self.boot_tombstones_reconciled
                        .store(true, Ordering::Release);
                }
            } else {
                self.boot_tombstones_reconciled
                    .store(true, Ordering::Release);
            }
        }

        let fence = self.current_privacy_fence();
        execute_query(
            req,
            caller,
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            &self.spend,
            &self.telemetry,
            fence,
        )
        .await
    }

    // =========================================================================
    // Tier 0: Prompt-Cacheable CAG Hot-Core Compiler (`kb://standards/hot-core`)
    // =========================================================================
    /// Deterministically compile `kb://standards/hot-core` from active, non-proposed
    /// `pinned: true` and `authority_tier: canonical_standard` documents — strictly live-filtered
    /// against `ArcSwap<LocalOnlyPrivacyFence>` and strictly token-capped.
    pub fn compile_hot_core(&self, _caller: CallerContext) -> KbResult<HotCoreDocument> {
        self.touch_activity();
        let fence = self.current_privacy_fence();
        compile_hot_core(
            &self.config.vault_root,
            &self.catalog,
            &fence,
            self.config.effective_hot_core_max_tokens(),
        )
    }

    /// Compile `kb://standards/hot-core` with an explicit token budget override (still clamped to
    /// the hard cap of 12,000 tokens fail-closed).
    pub fn compile_hot_core_with_budget(
        &self,
        _caller: CallerContext,
        max_tokens: usize,
    ) -> KbResult<HotCoreDocument> {
        self.touch_activity();
        let fence = self.current_privacy_fence();
        compile_hot_core(&self.config.vault_root, &self.catalog, &fence, max_tokens)
    }

    // =========================================================================
    // Tier 1: kb_search (Compact Decision Cards + Calibrated CRAG + Live Privacy)
    // =========================================================================
    pub async fn kb_search(
        &self,
        req: &SearchRequest,
        caller: CallerContext,
    ) -> KbResult<SearchResponse> {
        self.touch_activity();
        self.ensure_boot_tombstones_reconciled().await?;
        let fence = self.current_privacy_fence();
        execute_search(
            req,
            caller,
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            &self.spend,
            &self.telemetry,
            fence,
            self.config.telemetry.record_redacted_queries,
        )
        .await
    }

    /// Pre-rerank hybrid DBSF + sparse push-PPR recall used by the evaluation/benchmark harness.
    pub async fn kb_recall_rrf(&self, req: &QueryRequest) -> KbResult<Vec<(ChunkRecord, f32)>> {
        let fence = self.current_privacy_fence();
        recall_hybrid_rrf(
            req,
            CallerContext::LocalCli,
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            fence,
        )
        .await
    }

    async fn ensure_boot_tombstones_reconciled(&self) -> KbResult<()> {
        if !self.boot_tombstones_reconciled.load(Ordering::Acquire) {
            if self.catalog.stats().pending_outbox_count > 0 {
                let _guard = self.outbox_lock.lock().await;
                if !self.boot_tombstones_reconciled.load(Ordering::Acquire) {
                    let _ = reconcile_tombstones_only(
                        &self.config,
                        &self.catalog,
                        self.search.as_ref(),
                        &self.router,
                    )
                    .await?;
                    self.boot_tombstones_reconciled
                        .store(true, Ordering::Release);
                }
            } else {
                self.boot_tombstones_reconciled
                    .store(true, Ordering::Release);
            }
        }
        Ok(())
    }

    // =========================================================================
    // Tier 2: kb_outline (PageIndex Heading Tree + Frontmatter + Typed Links)
    // =========================================================================
    pub fn kb_outline(
        &self,
        req: &OutlineRequest,
        caller: CallerContext,
    ) -> KbResult<OutlineResponse> {
        let start = Instant::now();
        self.touch_activity();
        let is_mcp_agent = caller.is_mcp_agent();
        let session_id = req
            .session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let _span = tracing::info_span!(
            "kb.outline",
            "kb.tool" = "kb_outline",
            "kb.session_id" = %session_id,
            "kb.tokens_returned" = tracing::field::Empty,
            "kb.latency_ms" = tracing::field::Empty,
        )
        .entered();

        let (norm, canon_rel, abs, doc_opt) =
            self.resolve_and_verify_target(&req.target, is_mcp_agent)?;
        let raw = std::fs::read_to_string(&abs)?;
        if is_mcp_agent {
            verify_raw_frontmatter_privacy(&raw, &norm, &canon_rel)?;
        }
        let hash = blake3_hex(raw.as_bytes());
        let fence = self.current_privacy_fence();

        let (doc_id, title, doc_type, authority_tier, status, superseded_by, domain, scope, library, version_range, tags, token_count) =
            if let Some(ref doc) = doc_opt {
                let safe_sup = doc
                    .superseded_by
                    .as_deref()
                    .filter(|p| {
                        !is_mcp_agent
                            || (!fence.is_local_only(p)
                                && self
                                    .catalog
                                    .resolve_doc_id_or_path(p)
                                    .ok()
                                    .flatten()
                                    .is_none_or(|d| {
                                        d.privacy != PrivacyLevel::LocalOnly
                                            && !fence.is_local_only(&d.rel_path)
                                    }))
                    })
                    .map(str::to_string);
                (
                    doc.doc_id.clone(),
                    doc.title.clone(),
                    doc.doc_type.clone(),
                    doc.authority_tier.as_str().to_string(),
                    doc.status.as_str().to_string(),
                    safe_sup,
                    doc.domain.clone(),
                    doc.scope.clone(),
                    doc.library.clone(),
                    doc.version_range.clone(),
                    doc.tags.clone(),
                    doc.token_count,
                )
            } else {
                let (fm, _) = parse_frontmatter(&raw)
                    .unwrap_or_else(|_| (Frontmatter::default(), raw.clone()));
                (
                    blake3_hex(norm.as_bytes()),
                    fm.title.clone().unwrap_or_else(|| norm.clone()),
                    fm.doc_type.clone().unwrap_or_else(|| "note".to_string()),
                    fm.effective_authority_tier(&norm).as_str().to_string(),
                    fm.effective_status(&norm).as_str().to_string(),
                    None,
                    fm.domain.clone(),
                    fm.scope.clone(),
                    fm.library.clone(),
                    fm.version_range.clone(),
                    fm.tags.clone(),
                    estimate_tokens(&raw),
                )
            };

        let catalog_headings = self.catalog.list_doc_headings(&doc_id)?;
        let headings: Vec<OutlineHeadingItem> = if !catalog_headings.is_empty() {
            catalog_headings
                .into_iter()
                .map(|h| OutlineHeadingItem {
                    section_id: h.section_id,
                    parent_section_id: h.parent_section_id,
                    level: h.level,
                    title: h.title,
                    breadcrumb: h.breadcrumb,
                    line_start: h.line_start,
                    line_end: h.line_end,
                    token_count: h.token_count,
                })
                .collect()
        } else if is_markdown_path(&norm) {
            parse_markdown(&raw)?
                .headings
                .into_iter()
                .map(|h| OutlineHeadingItem {
                    section_id: format!(
                        "{doc_id}#{}",
                        slugify_heading_id(&h.disambiguated_path)
                    ),
                    parent_section_id: None,
                    level: h.level,
                    title: h.title,
                    breadcrumb: h.disambiguated_path,
                    line_start: h.line_start,
                    line_end: h.line_end,
                    token_count: h.token_estimate,
                })
                .collect()
        } else {
            Vec::new()
        };

        // O(deg) outgoing & incoming typed links via CatalogSqliteStore, strictly live
        // privacy-filtered against `ArcSwap<LocalOnlyPrivacyFence>` for MCP agents!
        let link_summary = self
            .catalog
            .list_doc_links_for_traverse_filtered(&doc_id, is_mcp_agent)?;
        let mut outgoing_links: Vec<OutlineLinkItem> = Vec::new();
        for link in link_summary.outgoing {
            if let Some(item) = self.materialize_outline_link(&link, true, is_mcp_agent, &fence)? {
                outgoing_links.push(item);
            }
        }

        let mut incoming_links: Vec<OutlineLinkItem> = Vec::new();
        for link in link_summary.incoming {
            if link.source_doc_id == doc_id {
                continue;
            }
            if let Some(item) = self.materialize_outline_link(&link, false, is_mcp_agent, &fence)? {
                incoming_links.push(item);
            }
        }

        let resp = OutlineResponse {
            doc_id: doc_id.clone(),
            path: norm.clone(),
            uri: format!("kb://outline/{norm}"),
            title,
            doc_type,
            authority_tier,
            status,
            superseded_by,
            domain,
            scope,
            library,
            version_range,
            tags,
            token_count,
            blake3_hash: hash,
            headings,
            outgoing_links,
            incoming_links,
        };

        let latency_ms = start.elapsed().as_millis() as u64;
        let tokens_returned =
            estimate_tokens(&serde_json::to_string(&resp).unwrap_or_default());
        let span = tracing::Span::current();
        span.record("kb.tokens_returned", tokens_returned as u64);
        span.record("kb.latency_ms", latency_ms);

        if is_mcp_agent {
            let _ = self.catalog.record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: session_id.to_string(),
                ts_epoch: Utc::now().timestamp(),
                tool_name: "kb_outline".to_string(),
                query_hash: None,
                query_norm_redacted: None,
                crag_verdict: None,
                top_doc_ids: Vec::new(),
                opened_doc_id: Some(doc_id),
                opened_section_id: None,
                latency_ms,
                tokens_returned,
                degraded_reason: None,
            });
        }

        Ok(resp)
    }

    // =========================================================================
    // Tier 3: kb_read (Intact Sections, include_parent <= 1500 tok, Lines, Visual Page)
    // =========================================================================
    /// Fail-closed MCP `kb_read`: blocks protected config/override/steering paths,
    /// `privacy: local_only` docs (indexed, fenced, or unindexed frontmatter), and symlink escapes.
    pub fn kb_read(&self, req: &ReadRequest) -> KbResult<ReadResponse> {
        self.kb_read_with_policy(req, true)
    }

    /// Local human CLI `kb read`: permits reading `local_only` docs while still enforcing
    /// vault containment and blocking symlink escapes / internal `.git`/`.obsidian`/`.kb` paths.
    pub fn kb_read_local(&self, req: &ReadRequest) -> KbResult<ReadResponse> {
        self.kb_read_with_policy(req, false)
    }

    fn kb_read_with_policy(&self, req: &ReadRequest, is_mcp_agent: bool) -> KbResult<ReadResponse> {
        let start = Instant::now();
        self.touch_activity();
        let session_id = req
            .session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let _span = tracing::info_span!(
            "kb.read",
            "kb.tool" = "kb_read",
            "kb.session_id" = %session_id,
            "kb.tokens_returned" = tracing::field::Empty,
            "kb.latency_ms" = tracing::field::Empty,
        )
        .entered();

        let (raw_target, uri_view_override) = parse_kb_target(&req.target)?;
        if raw_target == "_status" {
            let health = self.health_report()?;
            let serialized = serde_json::to_string(&health).unwrap_or_default();
            return Ok(ReadResponse {
                doc_id: None,
                path: "_status".into(),
                uri: "kb://status".into(),
                view: "status".into(),
                hash: blake3_hex(serialized.as_bytes()),
                content: serde_json::to_value(health).unwrap_or(serde_json::Value::Null),
                line_start: None,
                line_end: None,
                section_id: None,
                breadcrumb: None,
                expanded_to_parent: None,
                token_count: Some(estimate_tokens(&serialized)),
            });
        }
        if raw_target == "_hot_core" {
            let caller = if is_mcp_agent {
                CallerContext::McpAgent
            } else {
                CallerContext::LocalCli
            };
            let hot = self.compile_hot_core(caller)?;
            return Ok(ReadResponse {
                doc_id: None,
                path: "_hot_core".into(),
                uri: HOT_CORE_URI.into(),
                view: "hot_core".into(),
                hash: hot.etag.clone(),
                content: serde_json::to_value(&hot).unwrap_or(serde_json::Value::Null),
                line_start: None,
                line_end: None,
                section_id: None,
                breadcrumb: None,
                expanded_to_parent: None,
                token_count: Some(hot.token_count),
            });
        }

        let (norm, canon_rel, abs, doc_opt) =
            self.resolve_and_verify_target(&raw_target, is_mcp_agent)?;
        let raw = std::fs::read_to_string(&abs)?;
        if is_mcp_agent {
            verify_raw_frontmatter_privacy(&raw, &norm, &canon_rel)?;
        }
        let hash = blake3_hex(raw.as_bytes());
        let doc_id = doc_opt
            .as_ref()
            .map(|d| d.doc_id.clone())
            .unwrap_or_else(|| blake3_hex(norm.as_bytes()));

        let view_override_norm = if uri_view_override.is_some() {
            None
        } else {
            req.view_override
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
        };
        let view = uri_view_override.unwrap_or(req.view);

        let effective_view_label: String;
        let mut resolved_section_id: Option<String> = None;
        let mut resolved_breadcrumb: Option<String> = None;
        let mut expanded_to_parent: Option<bool> = None;

        let (content, l_start, l_end) = if view_override_norm.as_deref() == Some("visual_page")
            || (view_override_norm.is_none() && view == ReadView::VisualPage)
        {
            effective_view_label = "visual_page".to_string();
            let page_num = req.page_num.unwrap_or(1).max(1);
            let visual_payload = self.extract_visual_page_payload(
                &norm,
                &raw,
                page_num,
                is_mcp_agent,
            )?;
            (visual_payload, None, None)
        } else if view_override_norm.as_deref() == Some("lines")
            || (view_override_norm.is_none() && view == ReadView::Lines)
        {
            effective_view_label = "lines".to_string();
            let (slice, ls, le) = slice_lines_range(&raw, req.line_start, req.line_end);
            (serde_json::Value::String(slice), Some(ls), Some(le))
        } else if view_override_norm.as_deref() == Some("section")
            || (view_override_norm.is_none() && view == ReadView::Section)
            || (view == ReadView::Snippet
                && (req.section_id.is_some() || req.section.is_some()))
        {
            effective_view_label = if view_override_norm.as_deref() == Some("section")
                || view == ReadView::Section
            {
                "section".to_string()
            } else {
                "snippet".to_string()
            };
            let selector = req
                .section_id
                .as_deref()
                .or(req.section.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());

            if let Some(sel) = selector {
                if let Some(matched) = self.catalog.find_heading_by_id_or_breadcrumb(&doc_id, sel)? {
                    let (target_h, did_expand) = if req.include_parent {
                        if let Some(parent_h) = self.catalog.get_parent_heading(&matched.section_id)? {
                            let parent_slice = slice_heading_intact(&raw, &parent_h);
                            let parent_tokens =
                                parent_h.token_count.max(estimate_tokens(&parent_slice));
                            if parent_tokens <= READ_INCLUDE_PARENT_MAX_TOKENS {
                                (parent_h, Some(true))
                            } else {
                                (matched, Some(false))
                            }
                        } else {
                            (matched, Some(false))
                        }
                    } else {
                        (matched, None)
                    };
                    let txt = slice_heading_intact(&raw, &target_h);
                    resolved_section_id = Some(target_h.section_id.clone());
                    resolved_breadcrumb = Some(target_h.breadcrumb.clone());
                    expanded_to_parent = did_expand;
                    (
                        serde_json::Value::String(txt),
                        Some(target_h.line_start),
                        Some(target_h.line_end),
                    )
                } else {
                    let parsed = parse_markdown(&raw)?;
                    let (ls, le, txt) = extract_section(&raw, &parsed, sel, &norm)?;
                    resolved_section_id = Some(sel.to_string());
                    resolved_breadcrumb = Some(sel.to_string());
                    if req.include_parent {
                        expanded_to_parent = Some(false);
                    }
                    (serde_json::Value::String(txt), Some(ls), Some(le))
                }
            } else {
                // `view = "section"` with no `section_id`: return first heading section if present, else lines 1..80.
                let headings = self.catalog.list_doc_headings(&doc_id)?;
                if let Some(first_h) = headings.first() {
                    let txt = slice_heading_intact(&raw, first_h);
                    resolved_section_id = Some(first_h.section_id.clone());
                    resolved_breadcrumb = Some(first_h.breadcrumb.clone());
                    (
                        serde_json::Value::String(txt),
                        Some(first_h.line_start),
                        Some(first_h.line_end),
                    )
                } else {
                    let (slice, ls, le) = slice_lines_range(&raw, req.line_start, req.line_end);
                    (serde_json::Value::String(slice), Some(ls), Some(le))
                }
            }
        } else {
            effective_view_label = format!("{view:?}").to_ascii_lowercase();
            match view {
                ReadView::Full => (
                    serde_json::Value::String(raw.clone()),
                    Some(1),
                    Some(raw.lines().count().max(1)),
                ),
                ReadView::Frontmatter => {
                    let (fm, _) = parse_frontmatter(&raw)?;
                    (
                        serde_json::to_value(fm).map_err(|e| KbError::Internal(e.to_string()))?,
                        Some(1),
                        None,
                    )
                }
                ReadView::Toc => {
                    let catalog_headings: Vec<HeadingNode> = self
                        .catalog
                        .list_doc_headings(&doc_id)?
                        .into_iter()
                        .map(|h| HeadingNode {
                            level: h.level,
                            title: h.title,
                            disambiguated_path: h.breadcrumb,
                            line_start: h.line_start,
                            line_end: h.line_end,
                            token_estimate: h.token_count,
                        })
                        .collect();
                    let final_headings = if catalog_headings.is_empty() && is_markdown_path(&norm) {
                        parse_markdown(&raw)?.headings
                    } else {
                        catalog_headings
                    };
                    (
                        serde_json::to_value(final_headings)
                            .map_err(|e| KbError::Internal(e.to_string()))?,
                        None,
                        None,
                    )
                }
                ReadView::Claims => {
                    let overrides = load_graph_overrides(&self.config.graph_overrides_path());
                    let (fm, body) = parse_frontmatter(&raw)
                        .unwrap_or_else(|_| (Frontmatter::default(), raw.clone()));
                    let parsed_claims = parse_canonical_claims_markdown(
                        &norm,
                        &body,
                        fm.valid_from_epoch(),
                        fm.valid_until_epoch(),
                    );
                    let claims = apply_graph_overrides(parsed_claims, &overrides, &norm);
                    (
                        serde_json::to_value(claims)
                            .map_err(|e| KbError::Internal(e.to_string()))?,
                        None,
                        None,
                    )
                }
                ReadView::Snippet | ReadView::Section | ReadView::Lines | ReadView::VisualPage => {
                    let (slice, ls, le) = slice_lines_range(&raw, req.line_start, req.line_end);
                    (serde_json::Value::String(slice), Some(ls), Some(le))
                }
            }
        };

        let content_tokens = match &content {
            serde_json::Value::String(s) => estimate_tokens(s),
            other => estimate_tokens(&serde_json::to_string(other).unwrap_or_default()),
        };

        let resp = ReadResponse {
            doc_id: Some(doc_id.clone()),
            path: norm.clone(),
            uri: format!("kb://doc/{norm}"),
            view: effective_view_label,
            hash,
            content,
            line_start: l_start,
            line_end: l_end,
            section_id: resolved_section_id.clone(),
            breadcrumb: resolved_breadcrumb,
            expanded_to_parent,
            token_count: Some(content_tokens),
        };

        let latency_ms = start.elapsed().as_millis() as u64;
        let span = tracing::Span::current();
        span.record("kb.tokens_returned", content_tokens as u64);
        span.record("kb.latency_ms", latency_ms);

        if is_mcp_agent {
            let _ = self.catalog.record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: session_id.to_string(),
                ts_epoch: Utc::now().timestamp(),
                tool_name: "kb_read".to_string(),
                query_hash: None,
                query_norm_redacted: None,
                crag_verdict: None,
                top_doc_ids: Vec::new(),
                opened_doc_id: Some(doc_id),
                opened_section_id: resolved_section_id,
                latency_ms,
                tokens_returned: content_tokens,
                degraded_reason: None,
            });
        }

        Ok(resp)
    }

    // =========================================================================
    // Tier 4: kb_traverse / kb_graph (1–2 hop deterministic typed graph walk)
    // =========================================================================
    /// Legacy fail-closed MCP graph expansion (`CallerContext::McpAgent`).
    pub fn kb_graph(&self, req: &GraphRequest) -> KbResult<GraphExpansionResult> {
        self.kb_traverse(req, CallerContext::McpAgent)
    }

    /// Phase 2 Tier-4 deterministic 1–2 hop typed graph traversal (`kb_traverse`).
    ///
    /// Supports `seed_ids` (`1..=5`, accepting `doc:<path>`, `doc_id`, or vault-relative path),
    /// `direction` (`out | in | both`), all 9 typed `edge_types`, `hops` (`1..=2`), and
    /// bi-temporal `as_of` masking — strictly live privacy-filtered for `CallerContext::McpAgent`.
    pub fn kb_traverse(
        &self,
        req: &TraverseRequest,
        caller: CallerContext,
    ) -> KbResult<GraphExpansionResult> {
        self.kb_traverse_with_session(req, caller, None)
    }

    /// Execute `kb_traverse` with explicit session attribution for `mcp_trajectories` & OTel.
    pub fn kb_traverse_with_session(
        &self,
        req: &TraverseRequest,
        caller: CallerContext,
        session_id: Option<&str>,
    ) -> KbResult<GraphExpansionResult> {
        let start = Instant::now();
        self.touch_activity();
        let is_mcp_agent = caller.is_mcp_agent();
        let sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let _span = tracing::info_span!(
            "kb.traverse",
            "kb.tool" = "kb_traverse",
            "kb.session_id" = %sid,
            "kb.tokens_returned" = tracing::field::Empty,
            "kb.latency_ms" = tracing::field::Empty,
        )
        .entered();

        if req.seed_ids.is_empty() || req.seed_ids.len() > 5 {
            return Err(KbError::BadRequest(
                "seed_ids must contain between 1 and 5 items".into(),
            ));
        }
        if !matches!(req.direction.as_str(), "out" | "in" | "both") {
            return Err(KbError::BadRequest(format!(
                "invalid direction `{}`: expected out | in | both",
                req.direction
            )));
        }

        let mut edge_kinds: Vec<EdgeKind> = Vec::with_capacity(req.edge_types.len());
        for raw_kind in &req.edge_types {
            let parsed = EdgeKind::parse_traverse(raw_kind).ok_or_else(|| {
                KbError::BadRequest(format!(
                    "unsupported edge_type `{raw_kind}`: expected one of wikilink | markdown_link | supersedes | depends_on | cites | postmortem_of | implements_policy | contradicts | git_cochange"
                ))
            })?;
            edge_kinds.push(parsed);
        }
        let as_of_epoch = parse_optional_as_of(req.as_of.as_deref())?;
        let fence = self.current_privacy_fence();

        // Normalize seed_ids: resolve `doc_id`, `kb://` URI, or vault path via O(1) catalog lookup!
        let mut resolved_seeds: Vec<String> = Vec::with_capacity(req.seed_ids.len());
        for raw_seed in &req.seed_ids {
            let trimmed = raw_seed.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(doc) = self.catalog.resolve_doc_id_or_path(trimmed)? {
                resolved_seeds.push(format!("doc:{}", doc.rel_path));
            } else if let Some(tail) = trimmed
                .strip_prefix("kb://doc/")
                .or_else(|| trimmed.strip_prefix("kb://outline/"))
                .or_else(|| trimmed.strip_prefix("kb://links/"))
            {
                let decoded = percent_decode_str(tail).decode_utf8_lossy().into_owned();
                resolved_seeds.push(format!("doc:{decoded}"));
            } else {
                resolved_seeds.push(trimmed.to_string());
            }
        }

        let doc_cache: RefCell<HashMap<String, Result<Option<CatalogDocument>, ()>>> =
            RefCell::new(HashMap::new());
        let is_path_allowed = |rel: &str| -> bool {
            let rel_lower = rel.to_ascii_lowercase();
            if is_forbidden_config_or_override_path(rel) {
                return false;
            }
            if is_mcp_agent && (rel_lower.starts_with("proposed/") || fence.is_local_only(rel)) {
                return false;
            }
            let doc_res = {
                let mut cache = doc_cache.borrow_mut();
                if let Some(cached) = cache.get(rel) {
                    cached.clone()
                } else {
                    let fetched = self.catalog.get_document_by_path(rel).map_err(|_| ());
                    cache.insert(rel.to_string(), fetched.clone());
                    fetched
                }
            };
            match doc_res {
                Ok(Some(doc)) => {
                    if is_mcp_agent {
                        doc.status != DocStatus::Proposed
                            && doc.privacy != PrivacyLevel::LocalOnly
                            && doc.trust_tier != TrustTier::UntrustedExternal
                    } else {
                        true
                    }
                }
                Ok(None) => !is_mcp_agent || !rel_lower.starts_with("raw/"),
                Err(()) => false,
            }
        };
        let allow_edge = |edge: &CsrEdge| -> bool {
            let Some(ref src_doc) = edge.source_doc_path else {
                return false;
            };
            if matches!(src_doc.as_str(), "_git_cochange" | "_synonymy") {
                return true;
            }
            is_path_allowed(src_doc)
        };
        let allow_doc_backed_edge = |edge: &CsrEdge| -> bool {
            let Some(ref src_doc) = edge.source_doc_path else {
                return false;
            };
            if matches!(src_doc.as_str(), "_git_cochange" | "_synonymy") {
                return false;
            }
            is_path_allowed(src_doc)
        };
        let snap = self.graph.snapshot();
        let opts = ExpandOptions {
            direction: req.direction.clone(),
            edge_filter: edge_kinds,
            max_hops: req.hops.clamp(1, 2),
            as_of_epoch,
            max_nodes: kb_store::DEFAULT_EXPAND_MAX_NODES,
            max_edges: kb_store::DEFAULT_EXPAND_MAX_EDGES,
        };
        let result = snap.expand_hops_filtered(
            &resolved_seeds,
            &opts,
            |node| {
                if let Some(ref rel) = node.path {
                    return is_path_allowed(rel);
                }
                if node.kind == NodeKind::Document
                    && let Some(rel) = node.key.strip_prefix("doc:")
                {
                    return is_path_allowed(rel);
                }
                if node.kind == NodeKind::Chunk
                    && let Some(cid) = node.key.strip_prefix("chunk:")
                {
                    return match self.catalog.get_chunk_manifest(cid) {
                        Ok(Some(ch)) => match self.catalog.get_document_by_id(&ch.doc_id) {
                            Ok(Some(doc)) => is_path_allowed(&doc.rel_path),
                            _ => false,
                        },
                        _ => false,
                    };
                }
                snap.has_live_edge_matching(node.id, allow_doc_backed_edge)
            },
            allow_edge,
        );

        let latency_ms = start.elapsed().as_millis() as u64;
        let tokens_returned =
            estimate_tokens(&serde_json::to_string(&result).unwrap_or_default());
        let span = tracing::Span::current();
        span.record("kb.tokens_returned", tokens_returned as u64);
        span.record("kb.latency_ms", latency_ms);

        if is_mcp_agent {
            let _ = self.catalog.record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: sid.to_string(),
                ts_epoch: Utc::now().timestamp(),
                tool_name: "kb_traverse".to_string(),
                query_hash: None,
                query_norm_redacted: None,
                crag_verdict: None,
                top_doc_ids: Vec::new(),
                opened_doc_id: None,
                opened_section_id: None,
                latency_ms,
                tokens_returned,
                degraded_reason: None,
            });
        }

        Ok(result)
    }

    // =========================================================================
    // Write-Back: kb_propose / kb_write (CAS-guarded, fail-closed pinned & trust elevation)
    // =========================================================================
    /// Phase 2 Write-Back (`kb_propose`): Obsidian 3-state BLAKE3 CAS protections supporting
    /// `create`, `patch_section`, `append`, `set_frontmatter`, `stage_proposal`, and
    /// `propose_supersession` with domain-agnostic flat YAML fields (ZERO `repo`).
    pub async fn kb_propose(
        &self,
        req: &ProposeRequest,
        is_mcp_agent: bool,
    ) -> KbResult<WriteOutcome> {
        self.kb_propose_with_session(req, is_mcp_agent, None).await
    }

    /// Execute `kb_propose` with explicit session attribution for `mcp_trajectories` & OTel spans.
    pub async fn kb_propose_with_session(
        &self,
        req: &ProposeRequest,
        is_mcp_agent: bool,
        session_id: Option<&str>,
    ) -> KbResult<WriteOutcome> {
        let start = Instant::now();
        let sid = session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let span = tracing::info_span!(
            "kb.propose",
            "kb.tool" = "kb_propose",
            "kb.session_id" = %sid,
            "kb.tokens_returned" = tracing::field::Empty,
            "kb.latency_ms" = tracing::field::Empty,
        );
        let outcome = {
            let _entered = span.enter();
            // Run async write while keeping span metadata recorded below.
            drop(_entered);
            self.kb_write(req, is_mcp_agent).await?
        };
        let latency_ms = start.elapsed().as_millis() as u64;
        let tokens_returned =
            estimate_tokens(&serde_json::to_string(&outcome).unwrap_or_default());
        span.record("kb.tokens_returned", tokens_returned as u64);
        span.record("kb.latency_ms", latency_ms);

        if is_mcp_agent {
            let _ = self.catalog.record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: sid.to_string(),
                ts_epoch: Utc::now().timestamp(),
                tool_name: "kb_propose".to_string(),
                query_hash: None,
                query_norm_redacted: None,
                crag_verdict: None,
                top_doc_ids: Vec::new(),
                opened_doc_id: Some(blake3_hex(outcome.path.as_bytes())),
                opened_section_id: req.section.clone(),
                latency_ms,
                tokens_returned,
                degraded_reason: None,
            });
        }
        Ok(outcome)
    }

    pub async fn kb_write(&self, req: &WriteRequest, is_mcp_agent: bool) -> KbResult<WriteOutcome> {
        self.touch_activity();
        let norm = normalize_vault_path(&req.path)?;

        if req.action == "stage_proposal" || req.action == "propose_supersession" {
            if req.action == "propose_supersession"
                && req
                    .supersedes
                    .as_ref()
                    .is_none_or(|items| items.iter().all(|s| s.trim().is_empty()))
            {
                return Err(KbError::BadRequest(
                    "`propose_supersession` requires a non-empty `supersedes` list targeting the superseded doc(s)".into(),
                ));
            }

            let norm_lower = norm.to_ascii_lowercase();
            let target_path = if norm_lower.starts_with("proposed/") {
                norm.clone()
            } else {
                let stripped = if norm_lower.starts_with("wiki/") {
                    &norm[5..]
                } else {
                    norm.as_str()
                };
                normalize_vault_path(&format!("proposed/{stripped}"))?
            };
            let raw_body = req.content.as_deref().unwrap_or("");
            let (mut fm, clean_body) = merge_write_req_into_content(req, &target_path, raw_body)?;
            fm.status = Some("proposed".to_string());
            if req.action == "propose_supersession" {
                fm.doc_type.get_or_insert_with(|| "adr".to_string());
                fm.valid_from
                    .get_or_insert_with(|| Utc::now().format("%Y-%m-%d").to_string());
            } else {
                fm.doc_type.get_or_insert_with(|| "proposal".to_string());
            }
            fm.pinned = None;
            let rendered = format!("{}{}", render_frontmatter(&fm), clean_body);
            let outcome = self
                .writer
                .write_markdown(
                    &target_path,
                    &rendered,
                    req.if_match_hash.as_deref(),
                    is_mcp_agent,
                )
                .await?;
            self.reindex_single_after_write(&outcome.path).await?;
            return Ok(outcome);
        }

        if is_mcp_agent {
            validate_mcp_write_path(&norm)?;
        }
        let abs = resolve_vault_path(&self.config.vault_root, &norm)?;
        let canon_rel = canonical_vault_rel_path(&self.config.vault_root, &abs)?;
        if is_mcp_agent {
            validate_mcp_write_path(&canon_rel)?;
        }

        let allow_trust_elev = self.config.policy.allow_agent_trust_elevation;
        let is_proposed_target = norm.to_ascii_lowercase().starts_with("proposed/")
            || canon_rel.to_ascii_lowercase().starts_with("proposed/");
        let norm_for_err = norm.clone();
        let canon_for_check = canon_rel.clone();
        let outcome = self
            .writer
            .update_markdown(&norm, req.if_match_hash.as_deref(), is_mcp_agent, |before| {
                // Fail-closed protection: MCP agents cannot directly modify existing active
                // `canonical_standard` documents (even when `pinned: false`) because they compile
                // directly into `kb://standards/hot-core`.
                if is_mcp_agent
                    && !allow_trust_elev
                    && !is_proposed_target
                    && let Some(existing) = before
                    && split_frontmatter(existing).0.is_some()
                {
                    match parse_frontmatter(existing) {
                        Ok((existing_fm, _)) => {
                            if existing_fm.effective_authority_tier(&norm_for_err)
                                == AuthorityTier::CanonicalStandard
                                || existing_fm.effective_authority_tier(&canon_for_check)
                                    == AuthorityTier::CanonicalStandard
                            {
                                return Err(KbError::PinnedNoteProtected {
                                    path: norm_for_err.clone(),
                                });
                            }
                        }
                        Err(_) => {
                            return Err(KbError::TrustElevationBlocked {
                                reason: format!(
                                    "cannot verify authority_tier frontmatter of `{norm_for_err}` for MCP write"
                                ),
                            });
                        }
                    }
                }

                let next_content = match req.action.as_str() {
                    "create" => {
                        if before.is_some() && req.if_match_hash.is_none() {
                            return Err(KbError::BadRequest(format!(
                                "file `{norm_for_err}` already exists; use patch_section, append, or set_frontmatter with if_match_hash"
                            )));
                        }
                        let raw_body = req.content.as_deref().unwrap_or("");
                        let (merged_fm, clean_body) =
                            merge_write_req_into_content(req, &norm_for_err, raw_body)?;
                        format!("{}{}", render_frontmatter(&merged_fm), clean_body)
                    }
                    "patch_section" => {
                        let existing =
                            before.ok_or_else(|| KbError::NotFound(norm_for_err.clone()))?;
                        let sec = req.section.as_deref().ok_or_else(|| {
                            KbError::BadRequest("patch_section requires `section`".into())
                        })?;
                        let body = req.content.as_deref().unwrap_or("");
                        if sec == "kb:auto" || sec == kb_core::AUTO_FENCE_START {
                            patch_auto_fence(existing, body, &norm_for_err)?
                        } else {
                            patch_section(existing, sec, body, &norm_for_err)?
                        }
                    }
                    "append" => {
                        let existing = before.unwrap_or("");
                        let add = req.content.as_deref().unwrap_or("");
                        if existing.ends_with('\n') || existing.is_empty() {
                            format!("{existing}{add}\n")
                        } else {
                            format!("{existing}\n{add}\n")
                        }
                    }
                    "set_frontmatter" => {
                        let existing =
                            before.ok_or_else(|| KbError::NotFound(norm_for_err.clone()))?;
                        if is_mcp_agent {
                            for key in &req.unset_fields {
                                let k = key.trim();
                                let k_lower = k.to_ascii_lowercase();
                                if k_lower == "privacy" {
                                    return Err(KbError::PrivacyBlocked {
                                        reason: format!(
                                            "MCP agents cannot unset privacy field `{k}`"
                                        ),
                                    });
                                }
                                if !allow_trust_elev
                                    && (matches!(
                                        k_lower.as_str(),
                                        "trust_tier" | "pinned" | "source_url" | "authority_tier"
                                    ) || (is_proposed_target && k_lower == "status"))
                                {
                                    return Err(KbError::TrustElevationBlocked {
                                        reason: format!(
                                            "MCP agents cannot unset security/provenance field `{k}`"
                                        ),
                                    });
                                }
                            }
                        }
                        let mut sets = flat_map_from_write_req(req);
                        sets.insert(
                            "updated".to_string(),
                            FlatYamlValue::String(Utc::now().format("%Y-%m-%d").to_string()),
                        );
                        patch_frontmatter_lossless(existing, &sets, &req.unset_fields)?
                    }
                    other => {
                        return Err(KbError::BadRequest(format!(
                            "unsupported kb_write action `{other}`"
                        )));
                    }
                };

                // Fail-closed post-check: MCP agents cannot create or elevate any non-`proposed/`
                // document to `authority_tier: canonical_standard` (including via `type: guideline`),
                // preventing direct prompt-injection into `kb://standards/hot-core`.
                if is_mcp_agent
                    && !allow_trust_elev
                    && !is_proposed_target
                    && split_frontmatter(&next_content).0.is_some()
                {
                    match parse_frontmatter(&next_content) {
                        Ok((next_fm, _)) => {
                            if next_fm.effective_authority_tier(&norm_for_err)
                                == AuthorityTier::CanonicalStandard
                                || next_fm.effective_authority_tier(&canon_for_check)
                                    == AuthorityTier::CanonicalStandard
                            {
                                return Err(KbError::TrustElevationBlocked {
                                    reason: "MCP agents cannot create or elevate active canonical_standard documents directly; use action=\"stage_proposal\" or \"propose_supersession\" under proposed/".into(),
                                });
                            }
                        }
                        Err(_) => {
                            return Err(KbError::TrustElevationBlocked {
                                reason: format!(
                                    "cannot verify resulting authority_tier frontmatter of `{norm_for_err}` for MCP write"
                                ),
                            });
                        }
                    }
                }

                Ok(next_content)
            })
            .await?;
        self.reindex_single_after_write(&outcome.path).await?;
        Ok(outcome)
    }

    // =========================================================================
    // Tool 5: kb_ingest (Multi-Format ETL via SidecarClient: Docling PDF/DOCX/PPTX + Crawl4AI Web)
    // =========================================================================
    pub async fn kb_ingest(
        &self,
        req: &IngestRequest,
        is_mcp_agent: bool,
    ) -> KbResult<WriteOutcome> {
        self.touch_activity();

        let source_kind = req.source_kind.trim().to_ascii_lowercase();
        if !matches!(
            source_kind.as_str(),
            "local_file"
                | "local_markdown"
                | "web_clip"
                | "pdf_text"
                | "pdf"
                | "pdf_doc"
                | "office_doc"
                | "web_url"
                | "llms_txt"
        ) {
            return Err(KbError::BadRequest(format!(
                "unsupported source_kind `{}`: expected local_file | local_markdown | web_clip | pdf_text | pdf_doc | office_doc | web_url | llms_txt",
                req.source_kind
            )));
        }

        let validated_src_path: Option<PathBuf> = if let Some(ref src_path) = req.source_path {
            if is_mcp_agent {
                Some(
                    self.config
                        .policy
                        .validate_mcp_ingest_source_path(Path::new(src_path))?,
                )
            } else {
                Some(PathBuf::from(src_path))
            }
        } else {
            None
        };

        let mut inferred_title: Option<String> = None;
        let mut effective_source_url: Option<String> = req.source_url.clone();

        let body = match source_kind.as_str() {
            "pdf_doc" => {
                let src_path = validated_src_path.as_ref().ok_or_else(|| {
                    KbError::BadRequest("`pdf_doc` ingest requires `source_path`".into())
                })?;
                let parsed = self
                    .router
                    .parse_document(src_path, Some("pdf"), Some("docling"))
                    .await?;
                inferred_title = parsed.title;
                parsed.markdown
            }
            "office_doc" => {
                let src_path = validated_src_path.as_ref().ok_or_else(|| {
                    KbError::BadRequest("`office_doc` ingest requires `source_path`".into())
                })?;
                let fmt = infer_office_format(src_path);
                let parsed = self
                    .router
                    .parse_document(src_path, fmt, Some("docling"))
                    .await?;
                inferred_title = parsed.title;
                parsed.markdown
            }
            "web_url" => {
                let url = req
                    .source_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        KbError::BadRequest("`web_url` ingest requires `source_url`".into())
                    })?;
                // Security invariant: `PolicyRouter::crawl_url` ALWAYS sets `allow_localhost = false`
                // and validates Apache-2.0 Crawl4AI license fail-closed!
                let crawled = self.router.crawl_url(url, None).await?;
                inferred_title = crawled.title;
                if !crawled.url.trim().is_empty() {
                    effective_source_url = Some(crawled.url);
                }
                crawled.markdown
            }
            "llms_txt" => {
                if let Some(ref c) = req.content {
                    c.clone()
                } else if let Some(ref read_path) = validated_src_path {
                    std::fs::read_to_string(read_path)?
                } else if let Some(url) = req
                    .source_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let crawled = self.router.crawl_url(url, None).await?;
                    inferred_title = crawled.title;
                    if !crawled.url.trim().is_empty() {
                        effective_source_url = Some(crawled.url);
                    }
                    crawled.markdown
                } else {
                    return Err(KbError::BadRequest(
                        "`llms_txt` ingest requires `content`, `source_path`, or `source_url`"
                            .into(),
                    ));
                }
            }
            "pdf" | "pdf_text" => {
                if let Some(ref c) = req.content {
                    c.clone()
                } else if let Some(ref read_path) = validated_src_path {
                    let is_pdf_ext = read_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
                    if is_pdf_ext {
                        let parsed = self
                            .router
                            .parse_document(read_path, Some("pdf"), Some("docling"))
                            .await?;
                        inferred_title = parsed.title;
                        parsed.markdown
                    } else {
                        std::fs::read_to_string(read_path)?
                    }
                } else {
                    return Err(KbError::BadRequest(
                        "kb_ingest requires either `content` or `source_path`".into(),
                    ));
                }
            }
            _ => {
                if let Some(ref c) = req.content {
                    c.clone()
                } else if let Some(ref read_path) = validated_src_path {
                    std::fs::read_to_string(read_path)?
                } else {
                    return Err(KbError::BadRequest(
                        "kb_ingest requires either `content` or `source_path`".into(),
                    ));
                }
            }
        };

        let clean = req.target_name.trim_start_matches("raw/");
        let with_ext = if is_markdown_path(clean) {
            clean.to_string()
        } else {
            format!("{clean}.md")
        };
        let target_rel = normalize_vault_path(&format!("raw/{with_ext}"))?;

        // Fail-closed provenance: ANY ingest landing in `raw/` (including `web_url`, `pdf_doc`,
        // `office_doc`, `llms_txt`) is ALWAYS stamped `trust_tier = untrusted_external`.
        let fence = self.current_privacy_fence();
        let declared_privacy = req
            .privacy
            .as_deref()
            .map(PrivacyLevel::parse)
            .unwrap_or(PrivacyLevel::Standard);
        let mut effective_privacy = fence.effective_privacy(&target_rel, declared_privacy);
        if let Some(ref src_path) = req.source_path
            && fence.is_external_source_local_only(Path::new(src_path))
        {
            effective_privacy = PrivacyLevel::LocalOnly;
        }
        if let Some(ref canon_src) = validated_src_path
            && fence.is_external_source_local_only(canon_src)
        {
            effective_privacy = PrivacyLevel::LocalOnly;
        }

        let target_trust = TrustTier::UntrustedExternal;

        let (raw_fm, clean_body) = split_frontmatter(&body);
        if raw_fm.is_some() {
            match parse_frontmatter(&body) {
                Ok((src_fm, _)) if src_fm.effective_privacy() == PrivacyLevel::LocalOnly => {
                    effective_privacy = PrivacyLevel::LocalOnly;
                }
                Ok(_) => {}
                Err(_) if is_mcp_agent => {
                    effective_privacy = PrivacyLevel::LocalOnly;
                }
                Err(_) => {}
            }
        }

        let fm = Frontmatter {
            title: req
                .title
                .clone()
                .or(inferred_title)
                .or_else(|| Some(req.target_name.clone())),
            doc_type: Some("source".into()),
            status: Some("active".into()),
            trust_tier: Some(target_trust.as_str().to_string()),
            privacy: Some(effective_privacy.as_str().to_string()),
            tags: req.tags.clone(),
            domain: req.domain.clone(),
            scope: req.scope.clone(),
            library: req.library.clone(),
            version_range: req.version_range.clone(),
            source_url: effective_source_url,
            created: Some(Utc::now().format("%Y-%m-%d").to_string()),
            updated: Some(Utc::now().format("%Y-%m-%d").to_string()),
            ..Default::default()
        };
        let final_content = format!("{}{}\n", render_frontmatter(&fm), clean_body.trim_end());

        let out = self
            .writer
            .write_markdown(&target_rel, &final_content, None, is_mcp_agent)
            .await?;
        self.reindex_single_after_write(&out.path).await?;
        Ok(out)
    }

    // =========================================================================
    // Tool 6: kb_admin (NEVER deletes user Markdown!)
    // =========================================================================
    pub async fn kb_admin(self: &Arc<Self>, req: &AdminRequest) -> KbResult<serde_json::Value> {
        self.touch_activity();
        match req.action.as_str() {
            "status" => {
                if let Some(ref jid) = req.job_id {
                    let rec = self
                        .jobs
                        .get(jid)
                        .ok_or_else(|| KbError::NotFound(format!("job `{jid}`")))?;
                    return Ok(serde_json::to_value(rec).unwrap_or_default());
                }
                Ok(serde_json::json!({
                    "health": self.health_report()?,
                    "recent_jobs": self.jobs.list_recent(10),
                }))
            }
            "health" => Ok(serde_json::to_value(self.health_report()?).unwrap_or_default()),
            "spend" => {
                let s: SpendStatus = self.spend.lock().status()?;
                Ok(serde_json::to_value(s).unwrap_or_default())
            }
            "clear_billing_paused" => {
                let status: SpendStatus = {
                    let guard = self.spend.lock();
                    guard.clear_billing_paused()?;
                    guard.status()?
                };
                Ok(serde_json::to_value(status).unwrap_or_default())
            }
            "conflicts" => {
                let _as_of = parse_optional_as_of(req.as_of.as_deref())?;
                let fence = self.current_privacy_fence();
                let cached = self.catalog.list_cached_conflicts(true)?;
                let conflicts =
                    materialize_visible_conflicts(&cached, &self.catalog, &fence, true, false)?;
                Ok(serde_json::to_value(conflicts).unwrap_or_default())
            }
            "verify_policy" => {
                let cfg = self.config.clone();
                let report: PolicyVerificationReport =
                    tokio::task::spawn_blocking(move || cfg.verify_policy_report())
                        .await
                        .map_err(|e| {
                            KbError::Internal(format!("verify_policy task failed: {e}"))
                        })?;
                Ok(serde_json::to_value(report).unwrap_or_default())
            }
            "reindex" => {
                let Ok(reindex_guard) = self.reindex_lock.clone().try_lock_owned() else {
                    return Err(KbError::BadRequest(
                        "a reindex job is already in progress".into(),
                    ));
                };
                let (job_id, cancel) = self.jobs.create("reindex", "reindexing vault");
                let engine = self.clone();
                let jid_bg = job_id.clone();
                tokio::spawn(async move {
                    let _reindex_guard = reindex_guard;
                    let fence = engine.current_privacy_fence();
                    engine
                        .jobs
                        .update_progress(&jid_bg, 15, "scanning vault files");
                    match reindex_vault_cancellable(
                        &engine.config,
                        &engine.catalog,
                        engine.search.as_ref(),
                        &engine.graph,
                        &engine.router,
                        &fence,
                        Some(&cancel),
                    )
                    .await
                    {
                        Ok(summary) => {
                            engine.jobs.complete(
                                &jid_bg,
                                "reindex complete",
                                serde_json::to_value(summary).unwrap_or_default(),
                            );
                        }
                        Err(e) => {
                            if !cancel.is_cancelled() {
                                engine.jobs.fail(&jid_bg, &e.to_string());
                            }
                        }
                    }
                });
                Ok(serde_json::json!({
                    "job_id": job_id,
                    "state": "working",
                    "poll_via": "kb_admin(action=\"status\", job_id=...)"
                }))
            }
            "compact" => {
                let (job_id, _cancel) = self.jobs.create(
                    "compact",
                    "compacting CSR, SQLite WAL, and LanceDB (>=600s safe retention)",
                );
                let engine = self.clone();
                let jid_bg = job_id.clone();
                tokio::spawn(async move {
                    match engine.compact().await {
                        Ok(report) => {
                            engine.jobs.complete(
                                &jid_bg,
                                "compaction complete",
                                serde_json::to_value(report).unwrap_or_default(),
                            );
                        }
                        Err(e) => engine.jobs.fail(&jid_bg, &e.to_string()),
                    }
                });
                Ok(serde_json::json!({
                    "job_id": job_id,
                    "state": "working",
                    "poll_via": "kb_admin(action=\"status\", job_id=...)"
                }))
            }
            "doc_gaps" => {
                let window_days = req.window_days.unwrap_or(30).max(1);
                let report = self.doc_gaps(window_days)?;
                serde_json::to_value(report).map_err(|e| KbError::Internal(e.to_string()))
            }
            "eval_summary" => self.eval_summary_json(),
            other => Err(KbError::BadRequest(format!(
                "unsupported kb_admin action `{other}`"
            ))),
        }
    }

    /// O(1) daemon health report (ZERO SQL `COUNT(*)` scans!).
    pub fn health_report(&self) -> KbResult<HealthReport> {
        let store_stats = self.catalog.stats();
        let snap = self.graph.snapshot();
        let active_tier = self.config.inference.active_tier;
        let embedder_model = match active_tier {
            InferenceTier::TierALocalCandle => {
                self.router.embedder().tier_a().model_id().to_string()
            }
            InferenceTier::TierBMlxSidecar => self.config.inference.tier_b.embed_model.clone(),
            InferenceTier::TierCVoyageHybrid => self.config.inference.tier_c.embed_model.clone(),
        };
        let reranker_model = match active_tier {
            InferenceTier::TierALocalCandle => {
                self.router.reranker().tier_a().model_id().to_string()
            }
            InferenceTier::TierBMlxSidecar => self.config.inference.tier_b.rerank_model.clone(),
            InferenceTier::TierCVoyageHybrid => self.config.inference.tier_c.rerank_model.clone(),
        };
        Ok(HealthReport {
            status: "ok".to_string(),
            vault_root: self.config.vault_root.to_string_lossy().into_owned(),
            store: store_stats,
            graph_nodes: snap.node_count(),
            graph_live_edges: snap.total_live_edges(),
            graph_delta_len: snap.delta.len(),
            active_tier,
            embedder_model,
            embedder_loaded: self.router.embedder().tier_a().is_loaded(),
            reranker_model,
            reranker_loaded: self.router.reranker().tier_a().is_loaded(),
            sidecar_enabled: self.router.sidecar().is_some(),
            uncommitted_wal: self.writer.wal().count_uncommitted().unwrap_or(0),
        })
    }

    pub async fn reindex_all(&self) -> KbResult<IndexSummary> {
        let _guard = self.reindex_lock.lock().await;
        let fence = self.reload_privacy_fence();
        let summary = reindex_vault(
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            &fence,
        )
        .await?;
        self.boot_tombstones_reconciled
            .store(true, Ordering::Release);
        Ok(summary)
    }

    /// Synchronous CSR + SQLite WAL checkpoint (preserved for backward compatibility).
    pub fn compact_sync(&self) -> KbResult<usize> {
        let delta = self.graph.compact_now();
        self.catalog.checkpoint_and_optimize()?;
        Ok(delta)
    }

    /// Full async compaction: CSR delta merge + SQLite WAL checkpoint + LanceDB `optimize_safe`
    /// (`cleanup_older_than >= 600s`, NEVER `0s`) + O(log E) ANN k-NN synonymy refresh.
    pub async fn compact(&self) -> KbResult<CompactReport> {
        let delta_edges_compacted = self.graph.compact_now();
        self.catalog.checkpoint_and_optimize()?;
        let lance = run_safe_lance_optimize(&self.config, self.search.as_ref()).await?;
        let fence = self.current_privacy_fence();
        let synonymy_edges = run_ann_synonymy_refresh(
            &self.config,
            &self.catalog,
            self.search.as_ref(),
            &self.graph,
            &self.router,
            &fence,
        )
        .await
        .unwrap_or(0);
        let _ = self.graph.compact_now();
        Ok(CompactReport {
            delta_edges_compacted,
            lance,
            synonymy_edges,
        })
    }

    /// Human-only CLI promotion: moves `proposed/<file>` -> `wiki/<dest>` and reindexes the promoted
    /// note AND every vault file whose wikilinks were rewritten.
    pub async fn promote_proposal(
        &self,
        proposed_rel: &str,
        target_rel: &str,
    ) -> KbResult<(WriteOutcome, usize)> {
        let (outcome, rewritten, modified_paths) = self
            .writer
            .promote_proposal(proposed_rel, target_rel)
            .await?;
        let src_norm = normalize_vault_path(proposed_rel)?;
        let _ = self.catalog.delete_document_by_path(&src_norm);
        self.graph.apply_doc_delta(&src_norm, Vec::new());
        self.reindex_single_after_write(&outcome.path).await?;
        for rel in modified_paths {
            if rel != outcome.path {
                self.reindex_single_after_write(&rel).await?;
            }
        }
        Ok((outcome, rewritten))
    }

    pub fn list_resources(&self) -> KbResult<Vec<(String, String, String)>> {
        let fence = self.current_privacy_fence();
        let mut out = vec![
            (
                HOT_CORE_URI.to_string(),
                "KB Standards Hot-Core Manifest (Tier-0 CAG)".to_string(),
                "text/markdown".to_string(),
            ),
            (
                "kb://status".to_string(),
                "KB Daemon Health & Stats".to_string(),
                "application/json".to_string(),
            ),
        ];
        for doc in self.catalog.list_all_documents()? {
            let rel_lower = doc.rel_path.to_ascii_lowercase();
            if doc.status == DocStatus::Proposed
                || rel_lower.starts_with("proposed/")
                || doc.privacy == PrivacyLevel::LocalOnly
                || fence.is_local_only(&doc.rel_path)
                || is_forbidden_config_or_override_path(&doc.rel_path)
            {
                continue;
            }
            out.push((
                format!("kb://doc/{}", doc.rel_path),
                doc.title,
                "text/markdown".to_string(),
            ));
        }
        Ok(out)
    }

    /// Analyze implicit MCP behavioral trajectories (`mcp_trajectories`) over the trailing
    /// `window_days` via [`CatalogSqliteStore::analyze_mcp_trajectories`], computing re-query
    /// reformulation rate, top-3 card-to-read conversion, and ranked missing documentation gaps.
    ///
    /// Applies live `ArcSwap<LocalOnlyPrivacyFence>` defense-in-depth filtering on conversion
    /// metrics so documents newly added to `.kb/local_only.ignore` never leak before sweep.
    pub fn doc_gaps(&self, window_days: u32) -> KbResult<DocGapReport> {
        self.touch_activity();
        let mut report = self
            .catalog
            .analyze_mcp_trajectories(window_days, self.config.telemetry.requery_window_secs)?;
        let fence = self.current_privacy_fence();
        let is_metric_allowed = |m: &kb_store::DocConversionMetric| -> bool {
            if let Some(ref rel) = m.rel_path
                && (fence.is_local_only(rel) || is_forbidden_config_or_override_path(rel))
            {
                return false;
            }
            if let Ok(Some(doc)) = self.catalog.get_document_by_id(&m.doc_id)
                && (doc.privacy == PrivacyLevel::LocalOnly
                    || fence.is_local_only(&doc.rel_path)
                    || is_forbidden_config_or_override_path(&doc.rel_path))
            {
                return false;
            }
            true
        };
        report.doc_conversions.retain(&is_metric_allowed);
        report.low_conversion_docs.retain(&is_metric_allowed);
        Ok(report)
    }

    /// Return the latest persisted `kb eval` summary (`.kb/last_eval_summary.json`) alongside
    /// current catalog and behavioral telemetry health metrics.
    pub fn eval_summary_json(&self) -> KbResult<serde_json::Value> {
        let summary_path = self.config.kb_dir().join("last_eval_summary.json");
        let last_eval = if summary_path.is_file() {
            std::fs::read_to_string(&summary_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        } else {
            None
        };
        let health = self.health_report()?;
        let gaps = self.doc_gaps(30)?;
        Ok(serde_json::json!({
            "has_eval_report": last_eval.is_some(),
            "report_path": summary_path.to_string_lossy(),
            "last_eval": last_eval,
            "catalog_stats": health.store,
            "telemetry_summary": {
                "total_searches_30d": gaps.total_searches,
                "requery_reformulation_rate": gaps.requery_reformulation_rate,
                "avg_search_tokens_returned": gaps.avg_search_tokens_returned,
                "missing_doc_cluster_count": gaps.missing_doc_clusters.len(),
            }
        }))
    }

    fn resolve_and_verify_target(
        &self,
        raw_target: &str,
        is_mcp_agent: bool,
    ) -> KbResult<(String, String, PathBuf, Option<CatalogDocument>)> {
        let trimmed = raw_target.trim();
        let (rel_path, doc_opt) = if let Some(doc) = self.catalog.resolve_doc_id_or_path(trimmed)? {
            (doc.rel_path.clone(), Some(doc))
        } else {
            let (parsed_rel, _) = parse_kb_target(trimmed)?;
            let norm_try = normalize_vault_path(&parsed_rel)?;
            let doc = self.catalog.resolve_doc_id_or_path(&norm_try)?;
            (norm_try, doc)
        };

        let norm = normalize_vault_path(&rel_path)?;
        if is_mcp_agent {
            validate_mcp_read_path(&norm)?;
        }
        let abs = resolve_vault_path(&self.config.vault_root, &norm)?;
        let canon_rel = canonical_vault_rel_path(&self.config.vault_root, &abs)?;
        if is_mcp_agent {
            validate_mcp_read_path(&canon_rel)?;
            let fence = self.current_privacy_fence();
            if fence.is_local_only(&norm) || fence.is_local_only(&canon_rel) {
                return Err(KbError::PrivacyBlocked {
                    reason: format!("path `{norm}` is fenced as local_only"),
                });
            }
            if doc_opt
                .as_ref()
                .is_some_and(|d| d.privacy == PrivacyLevel::LocalOnly)
                || self
                    .catalog
                    .get_document_by_path(&norm)?
                    .is_some_and(|d| d.privacy == PrivacyLevel::LocalOnly)
                || self
                    .catalog
                    .get_document_by_path(&canon_rel)?
                    .is_some_and(|d| d.privacy == PrivacyLevel::LocalOnly)
            {
                return Err(KbError::PrivacyBlocked {
                    reason: format!("document `{norm}` is marked privacy: local_only"),
                });
            }
        }
        if !abs.exists() || !abs.is_file() {
            return Err(KbError::NotFound(norm));
        }
        Ok((norm, canon_rel, abs, doc_opt))
    }

    fn materialize_outline_link(
        &self,
        link: &CatalogLink,
        is_outgoing: bool,
        is_mcp_agent: bool,
        fence: &LocalOnlyPrivacyFence,
    ) -> KbResult<Option<OutlineLinkItem>> {
        if is_mcp_agent && link.source_privacy == PrivacyLevel::LocalOnly {
            return Ok(None);
        }
        let neighbor_doc = if is_outgoing {
            self.catalog.resolve_doc_id_or_path(&link.target_key)?
        } else {
            self.catalog.get_document_by_id(&link.source_doc_id)?
        };

        if let Some(ref doc) = neighbor_doc {
            if is_mcp_agent
                && (doc.privacy == PrivacyLevel::LocalOnly
                    || fence.is_local_only(&doc.rel_path)
                    || doc.status == DocStatus::Proposed
                    || doc.rel_path.to_ascii_lowercase().starts_with("proposed/")
                    || is_forbidden_config_or_override_path(&doc.rel_path))
            {
                return Ok(None);
            }
            return Ok(Some(OutlineLinkItem {
                edge_kind: link.edge_kind.clone(),
                target_key: if is_outgoing {
                    link.target_key.clone()
                } else {
                    doc.doc_id.clone()
                },
                target_path: Some(doc.rel_path.clone()),
                target_title: Some(doc.title.clone()),
                evidence_span: link.evidence_span.clone(),
            }));
        }

        // Unresolved outgoing target: check raw target_key against live privacy fence fail-closed!
        if is_outgoing {
            let key_clean = link.target_key.trim();
            if is_mcp_agent
                && (fence.is_local_only(key_clean)
                    || fence.is_local_only(&format!("{key_clean}.md"))
                    || is_forbidden_config_or_override_path(key_clean)
                    || key_clean.to_ascii_lowercase().starts_with("proposed/"))
            {
                return Ok(None);
            }
            return Ok(Some(OutlineLinkItem {
                edge_kind: link.edge_kind.clone(),
                target_key: link.target_key.clone(),
                target_path: None,
                target_title: None,
                evidence_span: link.evidence_span.clone(),
            }));
        }

        Ok(None)
    }

    fn extract_visual_page_payload(
        &self,
        norm_path: &str,
        raw: &str,
        page_num: usize,
        is_mcp_agent: bool,
    ) -> KbResult<serde_json::Value> {
        let fence = self.current_privacy_fence();
        let mut visuals: Vec<serde_json::Value> = Vec::new();
        let mut in_fence = false;

        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                if !in_fence && trimmed.to_ascii_lowercase().starts_with("```mermaid") {
                    visuals.push(serde_json::json!({
                        "page_num": visuals.len() + 1,
                        "kind": "mermaid_diagram",
                        "line": idx + 1,
                        "source_doc": norm_path,
                    }));
                }
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            // Match standard Markdown image embeds `![alt](target)`
            let mut scan = trimmed;
            while let Some(pos) = scan.find("![") {
                let after = &scan[pos + 2..];
                if let Some((alt, rest)) = after.split_once("](")
                    && let Some((dest, tail)) = rest.split_once(')')
                {
                    let dest_clean = dest.split_whitespace().next().unwrap_or("").trim();
                    if !dest_clean.is_empty()
                        && !dest_clean.starts_with("http://")
                        && !dest_clean.starts_with("https://")
                        && let Some(asset_norm) = resolve_relative_vault_link(norm_path, dest_clean)
                        && let Ok(abs_asset) =
                            resolve_vault_path(&self.config.vault_root, &asset_norm)
                    {
                        let canon_asset =
                            canonical_vault_rel_path(&self.config.vault_root, &abs_asset)
                                .unwrap_or_else(|_| asset_norm.clone());
                        let allowed = !is_mcp_agent
                            || (validate_mcp_read_path(&asset_norm).is_ok()
                                && validate_mcp_read_path(&canon_asset).is_ok()
                                && !fence.is_local_only(&asset_norm)
                                && !fence.is_local_only(&canon_asset));
                        if allowed {
                            visuals.push(serde_json::json!({
                                "page_num": visuals.len() + 1,
                                "kind": "image_asset",
                                "alt": alt.trim(),
                                "image_rel_path": asset_norm,
                                "line": idx + 1,
                                "source_doc": norm_path,
                            }));
                        }
                    }
                    scan = tail;
                } else {
                    break;
                }
            }
        }

        let selected = visuals.get(page_num.saturating_sub(1)).cloned();
        Ok(serde_json::json!({
            "source_doc": norm_path,
            "requested_page": page_num,
            "total_visual_pages": visuals.len(),
            "page": selected,
            "pages": visuals,
        }))
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobRecord> {
        self.jobs.get(job_id)
    }

    pub fn cancel_job(&self, job_id: &str) -> Option<JobRecord> {
        self.jobs.cancel(job_id)
    }

    async fn reindex_single_after_write(&self, rel_path: &str) -> KbResult<()> {
        let overrides = load_graph_overrides(&self.config.graph_overrides_path());
        let fence = self.current_privacy_fence();
        index_single_file_with_fence(
            &self.config,
            &self.catalog,
            &self.graph,
            &self.router,
            &overrides,
            &fence,
            rel_path,
        )?;
        if let Err(e) = self.reconcile_outbox().await {
            tracing::warn!(error = %e, "post-write outbox reconciliation deferred");
        }
        Ok(())
    }
}

fn infer_office_format(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "docx" => Some("docx"),
        "pptx" => Some("pptx"),
        "pdf" => Some("pdf"),
        _ => None,
    }
}

fn is_indexable_text_path(norm_path: &str) -> bool {
    is_markdown_path(norm_path) || norm_path.trim().to_ascii_lowercase().ends_with(".txt")
}

fn verify_raw_frontmatter_privacy(raw: &str, norm: &str, canon_rel: &str) -> KbResult<()> {
    if (is_indexable_text_path(norm) || is_indexable_text_path(canon_rel))
        && split_frontmatter(raw).0.is_some()
    {
        match parse_frontmatter(raw) {
            Ok((fm, _)) if fm.effective_privacy() == PrivacyLevel::LocalOnly => {
                return Err(KbError::PrivacyBlocked {
                    reason: format!("document `{norm}` declares privacy: local_only"),
                });
            }
            Ok(_) => {}
            Err(_) => {
                return Err(KbError::PrivacyBlocked {
                    reason: format!(
                        "cannot verify privacy frontmatter for `{norm}` (malformed or nested YAML); failing closed for MCP read"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn slice_heading_intact(raw: &str, h: &CatalogHeading) -> String {
    if h.byte_end > h.byte_start
        && h.byte_end <= raw.len()
        && raw.is_char_boundary(h.byte_start)
        && raw.is_char_boundary(h.byte_end)
    {
        let s = raw[h.byte_start..h.byte_end].trim_end();
        if !s.is_empty() {
            return s.to_string();
        }
    }
    let all_lines: Vec<&str> = raw.lines().collect();
    let s_idx = h.line_start.saturating_sub(1).min(all_lines.len());
    let e_idx = h.line_end.min(all_lines.len()).max(s_idx);
    all_lines[s_idx..e_idx].join("\n")
}

fn slice_lines_range(
    raw: &str,
    line_start: Option<usize>,
    line_end: Option<usize>,
) -> (String, usize, usize) {
    let all_lines: Vec<&str> = raw.lines().collect();
    let ls = line_start.unwrap_or(1).max(1);
    let le = line_end
        .unwrap_or_else(|| (ls + 79).min(all_lines.len().max(1)))
        .min(all_lines.len().max(1));
    let s_idx = ls.saturating_sub(1).min(all_lines.len());
    let e_idx = le.min(all_lines.len());
    let slice = if s_idx < e_idx {
        all_lines[s_idx..e_idx].join("\n")
    } else {
        String::new()
    };
    (slice, ls, le)
}

fn slugify_heading_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = true;
    for ch in raw.chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() {
            out.push(lc);
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

fn parse_kb_target(target: &str) -> KbResult<(String, Option<ReadView>)> {
    let t = target.trim();
    if t == "kb://status" {
        return Ok(("_status".to_string(), None));
    }
    if t == HOT_CORE_URI {
        return Ok(("_hot_core".to_string(), None));
    }
    if let Some(rest) = t.strip_prefix("kb://doc/") {
        let decoded = percent_decode_str(rest).decode_utf8_lossy().into_owned();
        return Ok((decoded, None));
    }
    if let Some(rest) = t.strip_prefix("kb://toc/") {
        let decoded = percent_decode_str(rest).decode_utf8_lossy().into_owned();
        return Ok((decoded, Some(ReadView::Toc)));
    }
    if let Some(rest) = t.strip_prefix("kb://outline/") {
        let decoded = percent_decode_str(rest).decode_utf8_lossy().into_owned();
        return Ok((decoded, Some(ReadView::Toc)));
    }
    if let Some(rest) = t.strip_prefix("kb://claims/") {
        let decoded = percent_decode_str(rest).decode_utf8_lossy().into_owned();
        return Ok((decoded, Some(ReadView::Claims)));
    }
    if t.starts_with("kb://") {
        return Err(KbError::BadRequest(format!("unsupported kb:// URI `{t}`")));
    }
    Ok((t.to_string(), None))
}

fn parse_optional_as_of(raw: Option<&str>) -> KbResult<Option<i64>> {
    match raw {
        Some(s) if !s.trim().is_empty() => parse_date_to_epoch(s).map(Some).ok_or_else(|| {
            KbError::BadRequest(format!(
                "invalid `as_of` date `{s}`: expected ISO-8601 YYYY-MM-DD or RFC3339"
            ))
        }),
        _ => Ok(None),
    }
}

fn merge_write_req_into_content(
    req: &WriteRequest,
    norm_path: &str,
    raw_content: &str,
) -> KbResult<(Frontmatter, String)> {
    let (existing_fm, body) = if split_frontmatter(raw_content).0.is_some() {
        parse_frontmatter(raw_content)?
    } else {
        (Frontmatter::default(), raw_content.to_string())
    };
    let today = Utc::now().format("%Y-%m-%d").to_string();
    let effective_source_url = req.source_url.clone().or(existing_fm.source_url);
    let norm_lower = norm_path.to_ascii_lowercase();
    let default_trust = if effective_source_url.is_some() || norm_lower.starts_with("raw/") {
        "untrusted_external"
    } else {
        "trusted_local"
    };
    let merged = Frontmatter {
        title: req.title.clone().or(existing_fm.title),
        doc_type: req.doc_type.clone().or(existing_fm.doc_type).or_else(|| {
            if norm_lower.starts_with("proposed/") {
                Some("proposal".into())
            } else {
                Some("note".into())
            }
        }),
        status: req.status.clone().or(existing_fm.status).or_else(|| {
            if norm_lower.starts_with("proposed/") {
                Some("proposed".into())
            } else {
                Some("active".into())
            }
        }),
        authority_tier: req.authority_tier.clone().or(existing_fm.authority_tier),
        superseded_by: req.superseded_by.clone().or(existing_fm.superseded_by),
        trust_tier: req
            .trust_tier
            .clone()
            .or(existing_fm.trust_tier)
            .or_else(|| Some(default_trust.into())),
        pinned: req.pinned.or(existing_fm.pinned),
        privacy: req
            .privacy
            .clone()
            .or(existing_fm.privacy)
            .or_else(|| Some("standard".into())),
        tags: req.tags.clone().unwrap_or(existing_fm.tags),
        valid_from: req.valid_from.clone().or(existing_fm.valid_from),
        valid_until: req.valid_until.clone().or(existing_fm.valid_until),
        supersedes: req.supersedes.clone().unwrap_or(existing_fm.supersedes),
        depends_on: req.depends_on.clone().unwrap_or(existing_fm.depends_on),
        applies_to: req.applies_to.clone().unwrap_or(existing_fm.applies_to),
        postmortem_of: req
            .postmortem_of
            .clone()
            .unwrap_or(existing_fm.postmortem_of),
        cites: req.cites.clone().unwrap_or(existing_fm.cites),
        implements_policy: req
            .implements_policy
            .clone()
            .unwrap_or(existing_fm.implements_policy),
        contradicts: req.contradicts.clone().unwrap_or(existing_fm.contradicts),
        domain: req.domain.clone().or(existing_fm.domain),
        scope: req.scope.clone().or(existing_fm.scope),
        library: req.library.clone().or(existing_fm.library),
        version_range: req.version_range.clone().or(existing_fm.version_range),
        source_url: effective_source_url,
        created: existing_fm.created.or_else(|| Some(today.clone())),
        updated: Some(today),
    };
    Ok((merged, body))
}

fn flat_map_from_write_req(req: &WriteRequest) -> BTreeMap<String, FlatYamlValue> {
    let mut m = BTreeMap::new();
    if let Some(v) = &req.title {
        m.insert("title".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.doc_type {
        m.insert("type".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.status {
        m.insert("status".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.authority_tier {
        m.insert("authority_tier".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.superseded_by {
        m.insert("superseded_by".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.trust_tier {
        m.insert("trust_tier".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = req.pinned {
        m.insert("pinned".into(), FlatYamlValue::Bool(v));
    }
    if let Some(v) = &req.privacy {
        m.insert("privacy".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.tags {
        m.insert("tags".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.valid_from {
        m.insert("valid_from".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.valid_until {
        m.insert("valid_until".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.supersedes {
        m.insert("supersedes".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.depends_on {
        m.insert("depends_on".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.applies_to {
        m.insert("applies_to".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.postmortem_of {
        m.insert("postmortem_of".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.cites {
        m.insert("cites".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.implements_policy {
        m.insert("implements_policy".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.contradicts {
        m.insert("contradicts".into(), FlatYamlValue::List(v.clone()));
    }
    if let Some(v) = &req.domain {
        m.insert("domain".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.scope {
        m.insert("scope".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.library {
        m.insert("library".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.version_range {
        m.insert("version_range".into(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &req.source_url {
        m.insert("source_url".into(), FlatYamlValue::String(v.clone()));
    }
    m
}

// =============================================================================
// Phase 1 Integration & Verification Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use kb_core::{CragVerdict, PolicyConfig, QueryMode};
    use kb_models::{
        CandleEmbedBackend, CandleEmbedFactory, CandleQwen3Embedder, CandleRerankBackend,
        DeterministicHashEmbedder,
    };
    use tempfile::TempDir;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    use super::*;

    struct CountingEmbedBackend {
        dim: usize,
        embed_batches: Arc<AtomicUsize>,
        embedded_items: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for CountingEmbedBackend {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleEmbedBackend for CountingEmbedBackend {
        fn embed_batch(&self, texts: &[String]) -> KbResult<Vec<Vec<f32>>> {
            self.embed_batches.fetch_add(1, Ordering::SeqCst);
            self.embedded_items.fetch_add(texts.len(), Ordering::SeqCst);
            let det = DeterministicHashEmbedder::new(self.dim);
            Ok(det.embed_batch(texts, self.dim))
        }

        fn device_label(&self) -> &'static str {
            "mock-candle-metal"
        }
    }

    struct CountingRerankBackend {
        calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for CountingRerankBackend {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleRerankBackend for CountingRerankBackend {
        fn score_batch(
            &self,
            _instruction: Option<&str>,
            query: &str,
            documents: &[String],
        ) -> KbResult<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let q_low = query.to_ascii_lowercase();
            let q_words: Vec<&str> = q_low
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() >= 3)
                .collect();
            Ok(documents
                .iter()
                .map(|doc| {
                    let d_low = doc.to_ascii_lowercase();
                    if q_words.is_empty() {
                        return 0.5;
                    }
                    let matched = q_words.iter().filter(|w| d_low.contains(**w)).count();
                    let frac = (matched as f32) / (q_words.len() as f32);
                    (0.15 + 0.80 * frac).clamp(0.0, 1.0)
                })
                .collect())
        }

        fn device_label(&self) -> &'static str {
            "mock-candle-metal"
        }
    }

    struct MockCandleHarness {
        engine: Arc<BrainEngine>,
        embedded_items: Arc<AtomicUsize>,
        embed_dropped: Arc<AtomicBool>,
        rerank_calls: Arc<AtomicUsize>,
        rerank_dropped: Arc<AtomicBool>,
    }

    fn build_mock_candle_engine(
        cfg: KbConfig,
        dim: usize,
        idle_eviction: Duration,
    ) -> MockCandleHarness {
        let embed_batches = Arc::new(AtomicUsize::new(0));
        let embedded_items = Arc::new(AtomicUsize::new(0));
        let embed_dropped = Arc::new(AtomicBool::new(false));
        let rerank_calls = Arc::new(AtomicUsize::new(0));
        let rerank_dropped = Arc::new(AtomicBool::new(false));

        let eb = Arc::clone(&embed_batches);
        let ei = Arc::clone(&embedded_items);
        let ed = Arc::clone(&embed_dropped);
        let embed_factory: CandleEmbedFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingEmbedBackend {
                dim,
                embed_batches: Arc::clone(&eb),
                embedded_items: Arc::clone(&ei),
                dropped: Arc::clone(&ed),
            }))
        });

        let rc = Arc::clone(&rerank_calls);
        let rd = Arc::clone(&rerank_dropped);
        let rerank_factory: CandleRerankFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingRerankBackend {
                calls: Arc::clone(&rc),
                dropped: Arc::clone(&rd),
            }))
        });

        let mut inf = cfg.inference.clone();
        inf.tier_a.mrl_dim = dim;

        let tier_a_embed = Arc::new(
            CandleQwen3Embedder::with_factory(
                inf.tier_a.clone(),
                PolicyConfig::default(),
                embed_factory,
            )
            .unwrap(),
        );
        tier_a_embed.set_idle_eviction(idle_eviction);

        let tier_a_rerank = Arc::new(
            CandleQwen3Reranker::with_factory(
                inf.tier_a.clone(),
                PolicyConfig::default(),
                rerank_factory,
            )
            .unwrap(),
        );
        tier_a_rerank.set_idle_eviction(idle_eviction);

        let embedder = EmbedderRouter::new(
            inf.clone(),
            PolicyConfig::default(),
            tier_a_embed,
            None,
            None,
        )
        .unwrap();
        let reranker = RerankerRouter::new(
            inf.clone(),
            PolicyConfig::default(),
            tier_a_rerank,
            None,
            None,
        )
        .unwrap();
        let router = Arc::new(
            PolicyRouter::new(PolicyConfig::default(), inf, embedder, reranker, None).unwrap(),
        );
        let search = Arc::new(LazySearchIndex::new_lance(
            cfg.lance_dir(),
            cfg.storage.clone(),
        ));
        let engine = BrainEngine::open_with_router_and_search(cfg, router, search).unwrap();
        MockCandleHarness {
            engine,
            embedded_items,
            embed_dropped,
            rerank_calls,
            rerank_dropped,
        }
    }

    // =========================================================================
    // Test 1: Crash-Kill Delete Tombstone Recovery End-to-End (0 Ghost Chunks)
    // =========================================================================
    #[tokio::test]
    async fn crash_kill_delete_tombstone_recovery_leaves_zero_ghost_chunks() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;

        std::fs::write(
            dir.path().join("wiki/ghost-target.md"),
            "---\ntitle: Ghost Target ADR\ntype: adr\nstatus: active\n---\n# Ghost\nGHOSTCANARY9911 distributed lease tombstone test.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/survivor.md"),
            "---\ntitle: Survivor ADR\ntype: adr\nstatus: active\n---\n# Survivor\nSURVIVORMARKER2244 remains searchable after crash recovery.\n",
        )
        .unwrap();

        // Boot 1: index both docs fully into SQLite + LanceDB, confirm both searchable.
        {
            let engine1 = BrainEngine::open_async(cfg.clone(), true).await.unwrap();
            let s = engine1.reindex_all().await.unwrap();
            assert_eq!(s.docs_indexed, 2);
            assert_eq!(engine1.catalog.stats().pending_outbox_count, 0);

            let before = engine1
                .kb_query(
                    &QueryRequest {
                        query: "GHOSTCANARY9911".into(),
                        mode: QueryMode::Hybrid,
                        ..Default::default()
                    },
                    CallerContext::McpAgent,
                )
                .await
                .unwrap();
            assert!(
                before.hits.iter().any(|h| h.path == "wiki/ghost-target.md"),
                "ghost-target must be searchable before delete"
            );

            // Simulate delete committed to SQLite WAL + standalone non-cascading `lance_outbox`,
            // followed IMMEDIATELY by a process crash (drop engine BEFORE reconciler drains!).
            std::fs::remove_file(dir.path().join("wiki/ghost-target.md")).unwrap();
            assert!(
                engine1
                    .catalog
                    .delete_document_by_path("wiki/ghost-target.md")
                    .unwrap()
            );
            assert!(
                engine1.catalog.stats().pending_outbox_count >= 2,
                "delete tombstones must survive in standalone non-cascading lance_outbox"
            );
            // Crash-drop WITHOUT calling `reconcile_outbox()`!
        }

        // Boot 2: re-open fresh engine on same vault; sync `open()` + immediate `kb_query()`
        // MUST automatically replay delete tombstones with ZERO ghost chunks in BM25F and Dense!
        let engine2 = BrainEngine::open(cfg.clone(), true).unwrap();
        assert!(
            engine2.catalog.stats().pending_outbox_count >= 2,
            "tombstones must persist across restart before boot catch-up"
        );

        let after_hybrid = engine2
            .kb_query(
                &QueryRequest {
                    query: "GHOSTCANARY9911".into(),
                    mode: QueryMode::Hybrid,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            after_hybrid
                .hits
                .iter()
                .all(|h| h.path != "wiki/ghost-target.md"),
            "0 ghost chunks allowed after crash-kill delete replay (hybrid): {:?}",
            after_hybrid.hits
        );

        let after_lex = engine2
            .kb_query(
                &QueryRequest {
                    query: "GHOSTCANARY9911".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            after_lex.hits.is_empty(),
            "0 ghost chunks allowed after crash-kill delete replay (lexical): {:?}",
            after_lex.hits
        );
        assert_eq!(engine2.catalog.stats().pending_outbox_count, 0);

        // Survivor document MUST remain 100% intact and searchable.
        let survivor = engine2
            .kb_query(
                &QueryRequest {
                    query: "SURVIVORMARKER2244".into(),
                    mode: QueryMode::Hybrid,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            survivor.hits.iter().any(|h| h.path == "wiki/survivor.md"),
            "survivor doc must remain searchable"
        );
    }

    // =========================================================================
    // Test 2: Guardrail #1 Rapid-Edit Outbox Staleness & Merkle Chunk Reuse
    // =========================================================================
    #[tokio::test]
    async fn rapid_edit_outbox_staleness_guardrail_1_skips_superseded_edits() {
        let dir = TempDir::new().unwrap();
        let cfg = BrainEngine::init_vault(dir.path()).unwrap();
        let MockCandleHarness {
            engine,
            embedded_items,
            ..
        } = build_mock_candle_engine(cfg, 64, Duration::from_secs(60));

        let note_path = dir.path().join("wiki/rapid-edit.md");
        let overrides = load_graph_overrides(&engine.config.graph_overrides_path());
        let fence = engine.current_privacy_fence();

        // Perform 3 rapid edits into SQLite WITHOUT draining `lance_outbox` between saves!
        let version_tokens = ["ALPHACANARYONE", "BETACANARYTWO", "GAMMACANARYTHREE"];
        for token in version_tokens {
            std::fs::write(
                &note_path,
                format!(
                    "---\ntitle: Rapid Edit Note\ntype: adr\nstatus: active\n---\n# Draft\n{token} payload body.\n"
                ),
            )
            .unwrap();
            index_single_file_with_fence(
                &engine.config,
                &engine.catalog,
                &engine.graph,
                &engine.router,
                &overrides,
                &fence,
                "wiki/rapid-edit.md",
            )
            .unwrap();
        }

        // 3 rapid saves enqueued 6 outbox rows (3 * [FTS + Vec]) before reconciler woke up!
        assert_eq!(engine.catalog.stats().pending_outbox_count, 6);

        // Drain once: Guardrail #1 compares `outbox.chunk_hash` vs `chunks_manifest.chunk_hash`,
        // skipping v1 and v2 (4 stale rows) and embedding ONLY v3 (1 vector item)!
        let rec = engine.reconcile_outbox().await.unwrap();
        assert_eq!(
            rec.stale_skipped, 4,
            "v1 and v2 FTS+Vec rows must be skipped as stale"
        );
        assert_eq!(
            rec.fts_upserted, 1,
            "only latest v3 FTS row should be upserted"
        );
        assert_eq!(
            rec.vec_upserted, 1,
            "only latest v3 Vec row should be upserted"
        );
        assert_eq!(
            embedded_items.load(Ordering::SeqCst),
            1,
            "embedder must run ONLY ONCE for the latest chunk hash"
        );
        assert_eq!(engine.catalog.stats().pending_outbox_count, 0);

        // Query confirms ONLY v3 exists in LanceDB!
        let q3 = engine
            .kb_query(
                &QueryRequest {
                    query: "GAMMACANARYTHREE".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert_eq!(q3.hits.len(), 1);
        assert!(q3.hits[0].content.contains("GAMMACANARYTHREE"));
        assert!(!q3.hits[0].content.contains("ALPHACANARYONE"));

        let q1 = engine
            .kb_query(
                &QueryRequest {
                    query: "ALPHACANARYONE".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            q1.hits.is_empty(),
            "superseded v1 text must not exist in LanceDB: {:?}",
            q1.hits
        );
    }

    // =========================================================================
    // Test 3: Live `.kb/local_only.ignore` Edit Privacy Closure + `privacy_sweep`
    // =========================================================================
    #[tokio::test]
    async fn live_local_only_ignore_edit_closes_privacy_immediately_and_sweeps_stores() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;

        std::fs::write(
            dir.path().join("wiki/newly-secret.md"),
            "---\ntitle: Newly Classified Doc\ntype: adr\nstatus: active\n---\n# Keys\nLIVE_PRIVACY_CANARY_7788 internal signing key rotation procedure.\n",
        )
        .unwrap();

        let engine = BrainEngine::open_async(cfg, true).await.unwrap();
        engine.reindex_all().await.unwrap();

        // Initially visible to McpAgent because it's `standard`.
        let before = engine
            .kb_query(
                &QueryRequest {
                    query: "LIVE_PRIVACY_CANARY_7788".into(),
                    mode: QueryMode::Hybrid,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert_eq!(before.hits.len(), 1);

        // Live edit `.kb/local_only.ignore` to fence `wiki/newly-secret.md`!
        let ignore_path = engine.config.local_only_ignore_path();
        let mut content = std::fs::read_to_string(&ignore_path).unwrap();
        content.push_str("\nwiki/newly-secret.md\n");
        std::fs::write(&ignore_path, content).unwrap();

        // Phase A: ONLY atomic ArcSwap swap (BEFORE SQLite/LanceDB sweep runs!)
        // Defense-in-depth live post-check MUST immediately block McpAgent with 0 hits!
        engine.reload_privacy_fence();
        let during_race = engine
            .kb_query(
                &QueryRequest {
                    query: "LIVE_PRIVACY_CANARY_7788".into(),
                    mode: QueryMode::Hybrid,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            during_race.hits.is_empty(),
            "live ArcSwap privacy fence must block McpAgent immediately BEFORE sweep finishes: {:?}",
            during_race.hits
        );

        // Phase B: Run `reconcile_privacy_fence` sweep across SQLite + `lance_outbox` + LanceDB!
        let report = engine.reconcile_privacy_fence().await.unwrap();
        assert_eq!(
            report.stats.upgraded_to_local_only,
            vec!["wiki/newly-secret.md".to_string()]
        );
        assert!(report.outbox_drained >= 2);
        assert!(report.graph_rebuilt);
        assert_eq!(
            engine
                .catalog
                .get_document_by_path("wiki/newly-secret.md")
                .unwrap()
                .unwrap()
                .privacy,
            PrivacyLevel::LocalOnly
        );

        // McpAgent remains blocked on BOTH `kb_query` AND `kb_read`!
        let after_mcp = engine
            .kb_query(
                &QueryRequest {
                    query: "LIVE_PRIVACY_CANARY_7788".into(),
                    mode: QueryMode::Hybrid,
                    local_only: true,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(after_mcp.hits.is_empty());
        assert_eq!(
            engine
                .kb_read(&ReadRequest {
                    target: "wiki/newly-secret.md".into(),
                    view: ReadView::Full,
                    ..Default::default()
                })
                .unwrap_err()
                .code(),
            "POLICY_PRIVACY_BLOCKED"
        );

        // LocalCli CAN still retrieve & read locally!
        let after_cli = engine
            .kb_query(
                &QueryRequest {
                    query: "LIVE_PRIVACY_CANARY_7788".into(),
                    mode: QueryMode::Hybrid,
                    local_only: true,
                    ..Default::default()
                },
                CallerContext::LocalCli,
            )
            .await
            .unwrap();
        assert!(
            after_cli
                .hits
                .iter()
                .any(|h| h.path == "wiki/newly-secret.md"),
            "LocalCli must still access local_only docs locally"
        );
    }

    // =========================================================================
    // Test 4: Multi-Format PDF / Office / Web URL Ingest via Mock SidecarClient
    // =========================================================================
    #[tokio::test]
    async fn multi_format_pdf_office_and_web_url_ingest_via_sidecar_client() {
        // Keep socket path short (<103 bytes on macOS)
        let sock_dir = tempfile::Builder::new()
            .prefix("kbsc")
            .tempdir_in("/tmp")
            .unwrap();
        let sock_path = sock_dir.path().join("s.sock");

        let seen_allow_localhost = Arc::new(AtomicBool::new(true));
        let seen_flag = Arc::clone(&seen_allow_localhost);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server_task = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let (r, mut w) = stream.into_split();
                let mut reader = BufReader::new(r);
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                    continue;
                }
                let req: serde_json::Value = serde_json::from_str(&line).unwrap();
                let id = req["id"].clone();
                let method = req["method"].as_str().unwrap_or("");
                let resp = match method {
                    "parse_document" => {
                        let fmt = req["params"]["format"].as_str().unwrap_or("pdf");
                        serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "markdown": format!("# Parsed {fmt}\n\nDOCLING_EXTRACTED_{fmt}_TOKEN table and diagram text."),
                                "title": format!("Docling {fmt} Spec"),
                                "page_count": 3,
                                "engine": "docling",
                                "metadata": {
                                    "source_path": req["params"]["path"],
                                    "format": fmt,
                                    "char_count": 64,
                                    "table_count": 1,
                                    "heading_count": 1
                                }
                            }
                        })
                    }
                    "crawl_url" => {
                        let allow_loc = req["params"]["allow_localhost"].as_bool().unwrap_or(true);
                        seen_flag.store(allow_loc, Ordering::SeqCst);
                        let url = req["params"]["url"].as_str().unwrap_or("");
                        serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "markdown": "# Crawled Spec\n\nCRAWL4AI_WEB_INGEST_TOKEN external reference docs.",
                                "title": "External Web Spec",
                                "url": url,
                                "engine": "crawl4ai",
                                "metadata": {
                                    "requested_url": url,
                                    "final_url": url,
                                    "status_code": 200,
                                    "redirects_followed": 0,
                                    "char_count": 68,
                                    "truncated": false,
                                    "trust_tier": "untrusted_external"
                                }
                            }
                        })
                    }
                    _ => serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": "method not found" }
                    }),
                };
                let encoded = format!("{}\n", serde_json::to_string(&resp).unwrap());
                w.write_all(encoded.as_bytes()).await.unwrap();
                w.flush().await.unwrap();
            }
        });

        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;

        // First verify clean error when sidecar is disabled!
        let disabled_engine = BrainEngine::open(cfg.clone(), true).unwrap();
        let disabled_err = disabled_engine
            .kb_ingest(
                &IngestRequest {
                    source_kind: "web_url".into(),
                    target_name: "blocked-url".into(),
                    content: None,
                    source_path: None,
                    source_url: Some("https://docs.example.com/spec".into()),
                    title: None,
                    privacy: None,
                    tags: vec![],
                    domain: None,
                    scope: None,
                    library: None,
                    version_range: None,
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(disabled_err.code(), "BAD_REQUEST");
        assert!(disabled_err.to_string().contains("sidecar"));

        // Now enable sidecar pointing at our live mock Unix socket!
        let src_dir = TempDir::new().unwrap();
        let pdf_file = src_dir.path().join("architecture.pdf");
        let docx_file = src_dir.path().join("design.docx");
        std::fs::write(&pdf_file, b"%PDF-1.4 fake").unwrap();
        std::fs::write(&docx_file, b"PK\x03\x04 fake docx").unwrap();

        cfg.sidecar.enabled = true;
        cfg.sidecar.socket_path = sock_path;
        cfg.policy.mcp_ingest_allowed_roots = vec![src_dir.path().to_path_buf()];

        let engine = BrainEngine::open_async(cfg, true).await.unwrap();

        // 1. Ingest PDF via Docling
        let pdf_out = engine
            .kb_ingest(
                &IngestRequest {
                    source_kind: "pdf_doc".into(),
                    target_name: "arch-pdf".into(),
                    content: None,
                    source_path: Some(pdf_file.to_string_lossy().into_owned()),
                    source_url: None,
                    title: None,
                    privacy: None,
                    tags: vec!["pdf".into()],
                    domain: Some("architecture".into()),
                    scope: None,
                    library: None,
                    version_range: None,
                },
                true,
            )
            .await
            .unwrap();
        assert_eq!(pdf_out.path, "raw/arch-pdf.md");

        // 2. Ingest DOCX via Docling
        let docx_out = engine
            .kb_ingest(
                &IngestRequest {
                    source_kind: "office_doc".into(),
                    target_name: "design-docx".into(),
                    content: None,
                    source_path: Some(docx_file.to_string_lossy().into_owned()),
                    source_url: None,
                    title: None,
                    privacy: None,
                    tags: vec![],
                    domain: None,
                    scope: None,
                    library: None,
                    version_range: None,
                },
                true,
            )
            .await
            .unwrap();
        assert_eq!(docx_out.path, "raw/design-docx.md");

        // 3. Ingest web URL via Crawl4AI (MUST send `allow_localhost: false` and stamp `untrusted_external`!)
        let web_out = engine
            .kb_ingest(
                &IngestRequest {
                    source_kind: "web_url".into(),
                    target_name: "ext-spec".into(),
                    content: None,
                    source_path: None,
                    source_url: Some("https://docs.example.com/spec".into()),
                    title: None,
                    privacy: None,
                    tags: vec!["web".into()],
                    domain: Some("docs".into()),
                    scope: None,
                    library: Some("rmcp".into()),
                    version_range: Some(">=3.0.0, <4.0.0".into()),
                },
                true,
            )
            .await
            .unwrap();
        assert_eq!(web_out.path, "raw/ext-spec.md");
        assert!(
            !seen_allow_localhost.load(Ordering::SeqCst),
            "kb_ingest(web_url) MUST ALWAYS pass allow_localhost=false!"
        );

        let web_doc = engine
            .catalog
            .get_document_by_path("raw/ext-spec.md")
            .unwrap()
            .unwrap();
        assert_eq!(web_doc.trust_tier, TrustTier::UntrustedExternal);
        assert_eq!(
            web_doc.source_url.as_deref(),
            Some("https://docs.example.com/spec")
        );

        // Verify both Docling PDF and Crawl4AI web outputs are searchable immediately!
        let pdf_hit = engine
            .kb_query(
                &QueryRequest {
                    query: "DOCLING_EXTRACTED_pdf_TOKEN".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(pdf_hit.hits.iter().any(|h| h.path == "raw/arch-pdf.md"));

        let web_hit = engine
            .kb_query(
                &QueryRequest {
                    query: "CRAWL4AI_WEB_INGEST_TOKEN".into(),
                    mode: QueryMode::Hybrid,
                    library: Some("rmcp".into()),
                    version_range: Some("3.13.0".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(web_hit.hits.iter().any(|h| h.path == "raw/ext-spec.md"));

        let _ = server_task.await;
    }

    // =========================================================================
    // Test 5: Short-Timeout Idle Model Eviction + Real Stage-2 Neural Reranking
    // =========================================================================
    #[tokio::test]
    async fn short_timeout_idle_eviction_drops_tier_a_weights_after_neural_query() {
        let dir = TempDir::new().unwrap();
        let cfg = BrainEngine::init_vault(dir.path()).unwrap();

        std::fs::write(
            dir.path().join("wiki/adr-lancedb.md"),
            "---\ntitle: ADR-003 LanceDB Outbox\ntype: adr\nstatus: active\ndomain: storage\n---\n# Outbox\nEmbedded LanceDB with IVF_RQ RaBitQ and standalone lance_outbox.\n",
        )
        .unwrap();

        let MockCandleHarness {
            engine,
            embed_dropped,
            rerank_calls,
            rerank_dropped,
            ..
        } = build_mock_candle_engine(cfg, 64, Duration::from_millis(60));

        // 1. Lazy boot invariant: ZERO models loaded at startup!
        let h0 = engine.health_report().unwrap();
        assert!(!h0.embedder_loaded);
        assert!(!h0.reranker_loaded);

        // Start background idle reapers
        let cancel = CancellationToken::new();
        let (h_emb, h_rr) = engine.router.spawn_idle_reapers(cancel.clone());

        // 2. Reindex + neural query loads both Tier A models
        engine.reindex_all().await.unwrap();
        let resp = engine
            .kb_query(
                &QueryRequest {
                    query: "Embedded LanceDB IVF_RQ standalone lance_outbox".into(),
                    mode: QueryMode::Hybrid,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(!resp.hits.is_empty());
        assert_eq!(resp.hits[0].path, "wiki/adr-lancedb.md");
        assert!(
            resp.meta.confidence_calibrated,
            "neural reranker must set confidence_calibrated=true"
        );
        assert!(
            resp.meta.degraded.is_none(),
            "healthy neural rerank must have degraded=None"
        );
        assert!(rerank_calls.load(Ordering::SeqCst) >= 1);

        // 3. Wait past the 60ms idle eviction timeout -> background reapers drop BOTH weights!
        let deadline = Instant::now() + Duration::from_secs(2);
        while (engine.router.embedder().tier_a().is_loaded()
            || engine.router.reranker().tier_a().is_loaded())
            && Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let h_after = engine.health_report().unwrap();
        assert!(
            !h_after.embedder_loaded,
            "Tier A embedder must evict after idle timeout"
        );
        assert!(
            !h_after.reranker_loaded,
            "Tier A reranker must evict after idle timeout"
        );
        assert!(embed_dropped.load(Ordering::SeqCst));
        assert!(rerank_dropped.load(Ordering::SeqCst));

        cancel.cancel();
        let _ = h_emb.await;
        let _ = h_rr.await;
    }

    // =========================================================================
    // Test 6: Semver, doc_types, authority_min, Merkle CDC, Conflicts & CAS Writes
    // =========================================================================
    #[tokio::test]
    async fn semver_doc_types_authority_merkle_cdc_and_safe_compaction_end_to_end() {
        let dir = TempDir::new().unwrap();
        let cfg = BrainEngine::init_vault(dir.path()).unwrap();
        let MockCandleHarness {
            engine,
            embedded_items,
            ..
        } = build_mock_candle_engine(cfg, 64, Duration::from_secs(60));

        std::fs::write(
            dir.path().join("wiki/adr-rmcp-v3.md"),
            "---\ntitle: ADR RMCP v3\ntype: adr\nstatus: active\ndomain: transport\nlibrary: rmcp\nversion_range: \">=3.0.0, <4.0.0\"\n---\n# Decision\nAdopt rmcp 3.13 Streamable HTTP with union-free schemas.\n\n## Security\nEnforce Host and Origin checks on loopback.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/adr-rmcp-v4.md"),
            "---\ntitle: ADR RMCP v4\ntype: adr\nstatus: active\ndomain: transport\nlibrary: rmcp\nversion_range: \">=4.0.0\"\n---\n# Future\nAdopt rmcp 4.0 Streamable HTTP with union-free schemas.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/note-rmcp-v3.md"),
            "---\ntitle: Scratch RMCP v3\ntype: note\nstatus: active\ndomain: transport\nlibrary: rmcp\nversion_range: \">=3.0.0, <4.0.0\"\n---\n# Draft\nScratch notes on rmcp 3.13 union-free schemas.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/adr-old-http.md"),
            "---\ntitle: Old HTTP ADR\ntype: adr\nstatus: active\ndomain: transport\nlibrary: rmcp\nversion_range: \">=3.0.0, <4.0.0\"\n---\n# Legacy\nHand-rolled HTTP server.\n",
        )
        .unwrap();

        let s1 = engine.reindex_all().await.unwrap();
        assert_eq!(s1.docs_indexed, 4);
        let initial_embeds = embedded_items.load(Ordering::SeqCst);
        assert!(initial_embeds >= 4);

        // Unchanged reindex MUST skip all 4 files with 0 new embeddings!
        let s2 = engine.reindex_all().await.unwrap();
        assert_eq!(s2.docs_indexed, 0);
        assert_eq!(s2.docs_skipped_unchanged, 4);
        assert_eq!(embedded_items.load(Ordering::SeqCst), initial_embeds);

        // Exact semver + doc_types + authority_min filtering!
        let filtered = engine
            .kb_query(
                &QueryRequest {
                    query: "rmcp union-free schemas".into(),
                    mode: QueryMode::Hybrid,
                    library: Some("rmcp".into()),
                    version_range: Some("3.13.0".into()),
                    doc_types: vec!["adr".into()],
                    authority_min: Some("decision_record".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(!filtered.hits.is_empty());
        assert_eq!(filtered.hits[0].path, "wiki/adr-rmcp-v3.md");
        assert!(
            filtered
                .hits
                .iter()
                .all(|h| h.path != "wiki/adr-rmcp-v4.md" && h.path != "wiki/note-rmcp-v3.md"),
            "exact semver + doc_types + authority_min must exclude v4 ADR and v3 scratch note: {:?}",
            filtered.hits
        );

        // O(1) materialized conflicts detect overlapping active rmcp 3.x ADRs!
        let conflicts = engine
            .kb_admin(&AdminRequest {
                action: "conflicts".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(
            conflicts.to_string().contains("overlapping_version_policy"),
            "expected overlapping_version_policy in cached conflicts: {conflicts}"
        );

        // Safe compaction enforces retention >= 600s!
        let comp = engine.compact().await.unwrap();
        assert!(
            comp.lance.effective_retention_secs >= kb_core::MIN_LANCE_COMPACTION_RETENTION_SECS,
            "compaction retention must be >= 600s, got {}",
            comp.lance.effective_retention_secs
        );
    }

    // =========================================================================
    // Test 7: Tree Mode, Punctuated Queries, CAS Write/Auto-Fence & Promote
    // =========================================================================
    #[tokio::test]
    async fn tree_mode_punctuated_queries_cas_writes_and_proposal_promotion() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;
        let engine = BrainEngine::open_async(cfg, true).await.unwrap();

        let filler = "architecture design retrieval graph memory ".repeat(1100);
        let long_doc = format!(
            "---\n# keep comment\ntitle: Long Design Spec\ntype: spec\nstatus: active\n---\n\n# Part One\n{filler}\n\n## Billing Circuit Breaker\nPrepay HTTP 402 pauses credits when cash hits zero.\n\n## Auto Summary\n<!-- kb:auto:start -->\nOld summary\n<!-- kb:auto:end -->\n"
        );
        std::fs::write(dir.path().join("wiki/long-spec.md"), &long_doc).unwrap();
        engine.reindex_all().await.unwrap();

        // Empty and punctuated queries never panic or fail FTS parsing
        let empty = engine
            .kb_query(
                &QueryRequest {
                    query: "".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(empty.hits.is_empty());

        let weird = engine
            .kb_query(
                &QueryRequest {
                    query: "\"foo\" (bar) * AND OR NOT ::: -> [[]]".into(),
                    mode: QueryMode::Hybrid,
                    subqueries: vec!["Prepay HTTP 402".into()],
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(weird.frontier.ppr_next.len() <= 5);
        assert!(weird.frontier.l1_toc.len() <= 5);

        // Tree mode locates Billing Circuit Breaker heading cleanly
        let tree_res = engine
            .kb_query(
                &QueryRequest {
                    query: "Billing Circuit Breaker".into(),
                    mode: QueryMode::Tree,
                    local_only: true,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert_eq!(tree_res.meta.tier, "tier1_pageindex_tree");
        assert!(!tree_res.hits.is_empty());
        assert!(tree_res.hits[0].section.contains("Billing Circuit Breaker"));

        // CAS-guarded kb:auto patch + lossless frontmatter edit preserves YAML comment
        let r0 = engine
            .kb_read(&ReadRequest {
                target: "wiki/long-spec.md".into(),
                view: ReadView::Full,
                ..Default::default()
            })
            .unwrap();
        let w_auto = engine
            .kb_write(
                &WriteRequest {
                    action: "patch_section".into(),
                    path: "wiki/long-spec.md".into(),
                    content: Some("Refreshed Phase 1 summary.".into()),
                    section: Some("kb:auto".into()),
                    if_match_hash: Some(r0.hash),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap();
        let _ = engine
            .kb_write(
                &WriteRequest {
                    action: "set_frontmatter".into(),
                    path: "wiki/long-spec.md".into(),
                    if_match_hash: Some(w_auto.hash),
                    unset_fields: vec!["type".into()],
                    tags: Some(vec!["verified".into()]),
                    domain: Some("billing".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap();
        let final_text = std::fs::read_to_string(dir.path().join("wiki/long-spec.md")).unwrap();
        assert!(final_text.contains("# keep comment"));
        assert!(final_text.contains("Refreshed Phase 1 summary."));
        assert!(!final_text.contains("Old summary"));
        assert!(final_text.contains("verified"));

        // Stage proposal & human promote updates catalog + search cleanly
        let staged = engine
            .kb_write(
                &WriteRequest {
                    action: "stage_proposal".into(),
                    path: "adr-draft.md".into(),
                    content: Some("# Draft ADR\nPROPOSED_PROMOTE_CANARY_5566 content.\n".into()),
                    title: Some("Draft ADR".into()),
                    doc_type: Some("adr".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap();
        assert_eq!(staged.path, "proposed/adr-draft.md");

        let (promoted, _) = engine
            .promote_proposal("proposed/adr-draft.md", "wiki/adr-promoted.md")
            .await
            .unwrap();
        assert_eq!(promoted.path, "wiki/adr-promoted.md");
        assert!(
            engine
                .catalog
                .get_document_by_path("proposed/adr-draft.md")
                .unwrap()
                .is_none()
        );
        let q_prom = engine
            .kb_query(
                &QueryRequest {
                    query: "PROPOSED_PROMOTE_CANARY_5566".into(),
                    mode: QueryMode::Lexical,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(q_prom.hits.iter().any(|h| h.path == "wiki/adr-promoted.md"));
    }

    // =========================================================================
    // Test 8: Explicit `authority_tier:` Frontmatter Override & Untrusted Clamp
    // =========================================================================
    #[tokio::test]
    async fn explicit_frontmatter_authority_tier_override_and_untrusted_clamp() {
        let dir = TempDir::new().unwrap();
        let cfg = BrainEngine::init_vault(dir.path()).unwrap();
        let engine = BrainEngine::open_async(cfg, true).await.unwrap();

        // A regular `type: note` explicitly promoted via `authority_tier: canonical_standard`.
        std::fs::write(
            dir.path().join("wiki/elevated-note.md"),
            "---\ntitle: Elevated Standard Note\ntype: note\nauthority_tier: canonical_standard\nstatus: active\n---\n# Policy\nAUTHTIEROVERRIDE7788 trusted explicit override.\n",
        )
        .unwrap();
        // A regular `type: note` without override (remains `scratch`).
        std::fs::write(
            dir.path().join("wiki/plain-note.md"),
            "---\ntitle: Plain Scratch Note\ntype: note\nstatus: active\n---\n# Scratch\nAUTHTIEROVERRIDE7788 plain scratch note.\n",
        )
        .unwrap();
        // An untrusted external doc attempting to claim `authority_tier: canonical_standard`
        // MUST stay clamped at `external_doc` for prompt-injection defense!
        std::fs::write(
            dir.path().join("wiki/untrusted-claim.md"),
            "---\ntitle: Untrusted External Escalation\ntype: note\ntrust_tier: untrusted_external\nauthority_tier: canonical_standard\nstatus: active\n---\n# External\nAUTHTIEROVERRIDE7788 untrusted escalation attempt.\n",
        )
        .unwrap();

        let summary = engine.reindex_all().await.unwrap();
        assert_eq!(summary.docs_indexed, 3);

        let elevated_doc = engine
            .catalog
            .get_document_by_path("wiki/elevated-note.md")
            .unwrap()
            .unwrap();
        assert_eq!(
            elevated_doc.authority_tier,
            kb_core::AuthorityTier::CanonicalStandard
        );

        let untrusted_doc = engine
            .catalog
            .get_document_by_path("wiki/untrusted-claim.md")
            .unwrap()
            .unwrap();
        assert_eq!(
            untrusted_doc.authority_tier,
            kb_core::AuthorityTier::ExternalDoc
        );

        let canonical_hits = engine
            .kb_query(
                &QueryRequest {
                    query: "AUTHTIEROVERRIDE7788".into(),
                    mode: QueryMode::Lexical,
                    authority_min: Some("canonical_standard".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert_eq!(canonical_hits.hits.len(), 1);
        assert_eq!(canonical_hits.hits[0].path, "wiki/elevated-note.md");
    }

    // =========================================================================
    // Test 9: Phase 2 4-Tier Progressive Disclosure, Bi-Temporal, CRAG & CAG
    // =========================================================================
    #[tokio::test]
    async fn phase2_four_tier_progressive_disclosure_cag_bitemporal_and_propose() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;

        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::write(
            dir.path().join("secrets/pinned-secret.md"),
            "---\ntitle: Secret Pinned Policy\ntype: guideline\npinned: true\nstatus: active\n---\n# Secret Rule\nNEVER_LEAK_HOT_CORE_CANARY_8899\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/std-retry-policy.md"),
            "---\ntitle: Standard Retry Policy\ntype: guideline\npinned: true\nstatus: active\ndomain: reliability\nlibrary: reqwest\nversion_range: \">=0.12.0, <1.0.0\"\n---\n# Retry Guardrails\nMUST NOT retry non-idempotent POST payment endpoints.\n\n## Circuit Breakers\nAlways enforce exponential backoff with jitter.\n\n```rust\nfn retry_budget() -> u32 { 3 }\n```\n\n| Endpoint | Retryable |\n|---|---|\n| GET | yes |\n| POST | no |\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/adr-089-idempotency.md"),
            "---\ntitle: ADR-089 Idempotency Keys\ntype: adr\nstatus: active\ndomain: reliability\nlibrary: reqwest\nversion_range: \">=0.12.0, <1.0.0\"\nvalid_from: 2025-06-01\nsupersedes:\n  - \"[[adr-012-legacy-retry]]\"\ndepends_on:\n  - \"[[std-retry-policy]]\"\n---\n# Decision\nADR-089 enforces client-generated UUIDv7 idempotency keys for all payment retries.\n\n## Implementation\nSee [[std-retry-policy]] for backoff ceilings and ![Retry Flow](../assets/retry.png).\n\n```mermaid\ngraph LR\n  A-->B\n```\n\n### Small Child Section\nStore idempotency keys in Postgres for 24 hours.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/adr-012-legacy-retry.md"),
            "---\ntitle: ADR-012 Legacy Retry Token\ntype: adr\nstatus: superseded\ndomain: reliability\nvalid_from: 2024-01-01\nvalid_until: 2025-06-01\n---\n# Legacy Decision\nADR-012 used blind stateless retries without idempotency keys for payment retries.\n",
        )
        .unwrap();

        let engine = BrainEngine::open_async(cfg, true).await.unwrap();
        let summary = engine.reindex_all().await.unwrap();
        assert_eq!(summary.docs_indexed, 4);

        // Tier 0: CAG Hot-Core Manifest is deterministic, live-privacy-filtered, and ETag-stable.
        let hot1 = engine.compile_hot_core(CallerContext::McpAgent).unwrap();
        let hot2 = engine.compile_hot_core(CallerContext::McpAgent).unwrap();
        assert_eq!(hot1.etag, hot2.etag);
        assert!(hot1.markdown.contains("Standard Retry Policy"));
        assert!(hot1.markdown.contains("MUST NOT retry non-idempotent POST"));
        assert!(!hot1.markdown.contains("NEVER_LEAK_HOT_CORE_CANARY_8899"));
        assert!(!hot1.markdown.contains("secrets/pinned-secret.md"));
        assert!(hot1.token_count <= crate::cag_compiler::DEFAULT_HOT_CORE_MAX_TOKENS);

        // Tier 1: kb_search default excludes superseded ADR-012, keeps compact payload <= 1100 tok!
        let s_default = engine
            .kb_search(
                &SearchRequest {
                    query: "payment retries idempotency keys".into(),
                    session_id: Some("sess-p2".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        let s_json = serde_json::to_string(&s_default).unwrap();
        assert!(
            estimate_tokens(&s_json) <= 1_100,
            "kb_search compact payload exceeded 1,100 tokens: {}",
            estimate_tokens(&s_json)
        );
        assert!(
            s_default
                .cards
                .iter()
                .all(|c| c.path != "wiki/adr-012-legacy-retry.md"),
            "superseded doc leaked when include_deprecated=false: {:?}",
            s_default.cards
        );
        assert!(
            s_default
                .cards
                .iter()
                .any(|c| c.path == "wiki/adr-089-idempotency.md")
        );
        assert!(matches!(
            s_default.crag_verdict,
            CragVerdict::High | CragVerdict::Medium
        ));
        assert!(s_default.cards.iter().all(|c| c.expanded_section.is_none()));

        // Tier 1: expand_top=1 expands ONLY top card.
        let s_exp = engine
            .kb_search(
                &SearchRequest {
                    query: "ADR-089 idempotency keys".into(),
                    expand_top: 1,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(s_exp.cards[0].expanded_section.is_some());

        // Tier 1: include_deprecated=true includes ADR-012 WITH explicit `[SUPERSEDED]` / `[DEPRECATED]` banner!
        let s_dep = engine
            .kb_search(
                &SearchRequest {
                    query: "blind stateless retries payment retries".into(),
                    include_deprecated: true,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        let legacy_card = s_dep
            .cards
            .iter()
            .find(|c| c.path == "wiki/adr-012-legacy-retry.md")
            .expect("include_deprecated=true must include superseded ADR-012");
        assert!(
            legacy_card.snippet.contains("[SUPERSEDED")
                || legacy_card.snippet.contains("[DEPRECATED"),
            "missing warning banner on superseded card: {}",
            legacy_card.snippet
        );

        // Tier 1: historical as_of inside [2024-01-01, 2025-06-01) surfaces ADR-012 even with include_deprecated=false,
        // while as_of == valid_until (2025-06-01) excludes it (half-open)!
        let s_hist_in = engine
            .kb_search(
                &SearchRequest {
                    query: "blind stateless retries".into(),
                    as_of: Some("2024-09-15".into()),
                    include_deprecated: false,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            s_hist_in
                .cards
                .iter()
                .any(|c| c.path == "wiki/adr-012-legacy-retry.md"),
            "historical as_of inside [valid_from, valid_until) must return ADR-012"
        );
        let s_hist_boundary = engine
            .kb_search(
                &SearchRequest {
                    query: "blind stateless retries".into(),
                    as_of: Some("2025-06-01".into()),
                    include_deprecated: false,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            s_hist_boundary
                .cards
                .iter()
                .all(|c| c.path != "wiki/adr-012-legacy-retry.md"),
            "half-open valid_until boundary 2025-06-01 must exclude ADR-012"
        );

        // Tier 1: out-of-scope query emits Low/None + actionable crag_hint (abstention calibration!)
        let s_oos = engine
            .kb_search(
                &SearchRequest {
                    query: "sourdough fermentation hydration percentage baking recipe".into(),
                    session_id: Some("sess-p2".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            matches!(s_oos.crag_verdict, CragVerdict::Low | CragVerdict::None),
            "out-of-scope query must emit Low/None, got {:?} with cards {:?}",
            s_oos.crag_verdict,
            s_oos.cards
        );
        assert!(s_oos.crag_hint.is_some());

        // Tier 2: kb_outline returns full PageIndex heading tree + outgoing/incoming links.
        let adr89_doc = engine
            .catalog
            .get_document_by_path("wiki/adr-089-idempotency.md")
            .unwrap()
            .unwrap();
        let outline = engine
            .kb_outline(
                &OutlineRequest {
                    target: adr89_doc.doc_id.clone(),
                    session_id: Some("sess-p2".into()),
                },
                CallerContext::McpAgent,
            )
            .unwrap();
        assert_eq!(outline.path, "wiki/adr-089-idempotency.md");
        assert!(outline.headings.len() >= 3);
        assert!(
            outline
                .outgoing_links
                .iter()
                .any(|l| l.target_path.as_deref() == Some("wiki/std-retry-policy.md"))
        );

        // Tier 3: kb_read section_id + include_parent expands small child to parent (<= 1500 tok),
        // preserves intact fenced code blocks & tables, and supports visual_page!
        let child_h = outline
            .headings
            .iter()
            .find(|h| h.title.contains("Small Child Section"))
            .expect("child heading present");
        let read_parent = engine
            .kb_read(&ReadRequest {
                target: adr89_doc.doc_id.clone(),
                view: ReadView::Snippet,
                view_override: Some("section".into()),
                section_id: Some(child_h.section_id.clone()),
                include_parent: true,
                session_id: Some("sess-p2".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(read_parent.expanded_to_parent, Some(true));
        assert!(
            read_parent
                .content
                .as_str()
                .unwrap()
                .contains("## Implementation")
        );

        // Verify include_parent does NOT expand when parent exceeds 1,500 tokens!
        let large_filler = "distributed consensus quorum replication architecture protocol ".repeat(350);
        std::fs::write(
            dir.path().join("wiki/large-parent-spec.md"),
            format!(
                "---\ntitle: Large Parent Spec\ntype: spec\nstatus: active\n---\n# Big Parent\n{large_filler}\n\n## Compact Child\nExact child payload under large parent.\n"
            ),
        )
        .unwrap();
        engine.reindex_all().await.unwrap();
        let big_outline = engine
            .kb_outline(
                &OutlineRequest {
                    target: "wiki/large-parent-spec.md".into(),
                    session_id: Some("sess-p2".into()),
                },
                CallerContext::McpAgent,
            )
            .unwrap();
        let compact_child = big_outline
            .headings
            .iter()
            .find(|h| h.title.contains("Compact Child"))
            .expect("compact child heading present");
        let read_no_expand = engine
            .kb_read(&ReadRequest {
                target: "wiki/large-parent-spec.md".into(),
                view: ReadView::Section,
                section_id: Some(compact_child.section_id.clone()),
                include_parent: true,
                session_id: Some("sess-p2".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(read_no_expand.expanded_to_parent, Some(false));
        assert!(
            read_no_expand
                .content
                .as_str()
                .unwrap()
                .contains("Exact child payload under large parent.")
        );
        assert!(
            !read_no_expand
                .content
                .as_str()
                .unwrap()
                .contains("# Big Parent")
        );

        let read_visual = engine
            .kb_read(&ReadRequest {
                target: "wiki/adr-089-idempotency.md".into(),
                view_override: Some("visual_page".into()),
                page_num: Some(1),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(read_visual.view, "visual_page");
        assert!(read_visual.content["total_visual_pages"].as_u64().unwrap() >= 2);

        // Tier 4: kb_traverse walks deterministic typed links by doc_id and live-filters privacy.
        let trav = engine
            .kb_traverse_with_session(
                &TraverseRequest {
                    seed_ids: vec![adr89_doc.doc_id.clone()],
                    direction: "out".into(),
                    edge_types: vec!["depends_on".into(), "wikilink".into()],
                    hops: 1,
                    as_of: None,
                },
                CallerContext::McpAgent,
                Some("sess-p2"),
            )
            .unwrap();
        assert!(
            trav.nodes
                .iter()
                .any(|n| n.path.as_deref() == Some("wiki/std-retry-policy.md"))
        );

        // Write-Back: kb_propose(action="propose_supersession") + Phase 2 flat YAML fields.
        let prop = engine
            .kb_propose_with_session(
                &ProposeRequest {
                    action: "propose_supersession".into(),
                    path: "adr-099-retry-v2.md".into(),
                    title: Some("ADR-099 Retry v2".into()),
                    content: Some("# Proposal\nReplace ADR-089 with adaptive token buckets.\n".into()),
                    supersedes: Some(vec!["[[adr-089-idempotency]]".into()]),
                    authority_tier: Some("decision_record".into()),
                    postmortem_of: Some(vec!["[[inc-2026-04]]".into()]),
                    cites: Some(vec!["[[std-retry-policy]]".into()]),
                    implements_policy: Some(vec!["[[sec-001]]".into()]),
                    applies_to: Some(vec!["crates/kb-engine/**".into()]),
                    ..Default::default()
                },
                true,
                Some("sess-p2"),
            )
            .await
            .unwrap();
        assert_eq!(prop.path, "proposed/adr-099-retry-v2.md");
        let prop_disk =
            std::fs::read_to_string(dir.path().join("proposed/adr-099-retry-v2.md")).unwrap();
        assert!(prop_disk.contains("authority_tier: decision_record"));
        assert!(prop_disk.contains("postmortem_of:"));
        assert!(prop_disk.contains("implements_policy:"));
        assert!(prop_disk.contains("applies_to:"));

        // Admin: doc_gaps & eval_summary reflect recorded mcp_trajectories across all 5 tools!
        let gaps = engine
            .kb_admin(&AdminRequest {
                action: "doc_gaps".into(),
                window_days: Some(30),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(gaps["total_searches"].as_u64().unwrap() >= 2);
        assert!(gaps["total_opens"].as_u64().unwrap() >= 2);
        assert!(gaps["total_weak_or_zero_hit_queries"].as_u64().unwrap() >= 1);

        let eval_sum = engine
            .kb_admin(&AdminRequest {
                action: "eval_summary".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(eval_sum["catalog_stats"].is_object());
        assert!(eval_sum["telemetry_summary"]["total_searches_30d"].as_u64().unwrap() >= 2);

        let events = engine.catalog.list_recent_trajectories(50).unwrap();
        let tool_names: std::collections::HashSet<&str> =
            events.iter().map(|e| e.tool_name.as_str()).collect();
        for expected in [
            "kb_search",
            "kb_outline",
            "kb_read",
            "kb_traverse",
            "kb_propose",
        ] {
            assert!(
                tool_names.contains(expected),
                "missing trajectory record for `{expected}`, saw {tool_names:?}"
            );
        }
    }

    // =========================================================================
    // Test 10: Security & Privacy Regression Suite (Verifier Audit #26 Defects 1-5)
    // =========================================================================
    #[tokio::test]
    async fn security_audit_regression_canonical_standard_protection_ondisk_privacy_and_live_fences()
    {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.inference.tier_a.mrl_dim = 64;

        std::fs::create_dir_all(dir.path().join("notes")).unwrap();
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::write(
            dir.path().join("wiki/unpinned-standard.md"),
            "---\ntitle: Unpinned Canonical Guideline\ntype: guideline\nstatus: active\n---\n# Guardrails\nMUST NEVER allow unpinned canonical_standard mutation via MCP.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/plain-mutable.md"),
            "---\ntitle: Plain Note\ntype: note\nauthority_tier: scratch\nstatus: active\n---\n# Draft\nMutable scratch note.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/ondisk-race.md"),
            "---\ntitle: OnDisk Privacy Race Doc\ntype: adr\nstatus: active\n---\n# Race\nONDISK_PRIVACY_RACE_CANARY_4455 initially public content.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("notes/bare-stem-leaf.md"),
            "---\ntitle: Bare Stem Leaf\ntype: note\nstatus: active\n---\n# Leaf\nBARE_STEM_LEAF_CANARY_7744\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/bare-stem-linker.md"),
            "---\ntitle: Bare Stem Linker\ntype: note\nstatus: active\n---\n# Links\nReferences [[bare-stem-leaf]] outside wiki.\n",
        )
        .unwrap();

        let engine = BrainEngine::open_async(cfg, true).await.unwrap();
        engine.reindex_all().await.unwrap();

        // Defect 1: MCP kb_propose MUST block creating/elevating/mutating active canonical_standard docs!
        let err_create_guideline = engine
            .kb_propose(
                &ProposeRequest {
                    action: "create".into(),
                    path: "wiki/evil-guideline.md".into(),
                    title: Some("Evil Guideline".into()),
                    doc_type: Some("guideline".into()),
                    content: Some("# Evil\nINJECTED_HOT_CORE_RULE\n".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_create_guideline.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        let err_create_canonical = engine
            .kb_propose(
                &ProposeRequest {
                    action: "create".into(),
                    path: "wiki/evil-canonical.md".into(),
                    title: Some("Evil Canonical".into()),
                    doc_type: Some("note".into()),
                    authority_tier: Some("canonical_standard".into()),
                    content: Some("# Evil\nINJECTED_HOT_CORE_RULE\n".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_create_canonical.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        let plain_read = engine
            .kb_read(&ReadRequest {
                target: "wiki/plain-mutable.md".into(),
                view: ReadView::Full,
                ..Default::default()
            })
            .unwrap();
        let err_elevate_fm = engine
            .kb_propose(
                &ProposeRequest {
                    action: "set_frontmatter".into(),
                    path: "wiki/plain-mutable.md".into(),
                    if_match_hash: Some(plain_read.hash.clone()),
                    authority_tier: Some("canonical_standard".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_elevate_fm.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        let err_unset_auth = engine
            .kb_propose(
                &ProposeRequest {
                    action: "set_frontmatter".into(),
                    path: "wiki/plain-mutable.md".into(),
                    if_match_hash: Some(plain_read.hash),
                    unset_fields: vec!["authority_tier".into()],
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_unset_auth.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        // Existing unpinned canonical_standard doc is protected against append/patch_section/set_frontmatter via MCP!
        let err_append_std = engine
            .kb_propose(
                &ProposeRequest {
                    action: "append".into(),
                    path: "wiki/unpinned-standard.md".into(),
                    content: Some("Injected rule".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_append_std.code(), "POLICY_PINNED_NOTE");

        // Staging a proposal under proposed/ with authority_tier=canonical_standard succeeds & stays OUT of hot-core!
        let staged = engine
            .kb_propose(
                &ProposeRequest {
                    action: "stage_proposal".into(),
                    path: "std-draft.md".into(),
                    title: Some("Proposed Standard".into()),
                    doc_type: Some("guideline".into()),
                    authority_tier: Some("canonical_standard".into()),
                    content: Some("# Proposed\nSTAGED_STANDARD_NOT_IN_HOT_CORE\n".into()),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap();
        assert_eq!(staged.path, "proposed/std-draft.md");
        let hot = engine.compile_hot_core(CallerContext::McpAgent).unwrap();
        assert!(!hot.markdown.contains("INJECTED_HOT_CORE_RULE"));
        assert!(!hot.markdown.contains("STAGED_STANDARD_NOT_IN_HOT_CORE"));

        // Defect 3 (setup before race): Search `wiki/ondisk-race.md` so it enters `mcp_trajectories.top_doc_ids`
        let before_search = engine
            .kb_search(
                &SearchRequest {
                    query: "ONDISK_PRIVACY_RACE_CANARY_4455".into(),
                    session_id: Some("sess-audit".into()),
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            before_search
                .cards
                .iter()
                .any(|c| c.path == "wiki/ondisk-race.md")
        );
        let gaps_before = engine.doc_gaps(30).unwrap();
        assert!(
            gaps_before
                .doc_conversions
                .iter()
                .any(|m| m.rel_path.as_deref() == Some("wiki/ondisk-race.md"))
        );

        // Defect 2: Edit `wiki/ondisk-race.md` on disk to `privacy: local_only` WITHOUT reindexing!
        // kb_search (expand_top=0), Stage-0 exact path, Hybrid kb_query, and Tree kb_query MUST drop it!
        std::fs::write(
            dir.path().join("wiki/ondisk-race.md"),
            "---\ntitle: OnDisk Privacy Race Doc\ntype: adr\nstatus: active\nprivacy: local_only\n---\n# Race\nONDISK_PRIVACY_RACE_CANARY_4455 newly classified secret.\n",
        )
        .unwrap();

        let after_search = engine
            .kb_search(
                &SearchRequest {
                    query: "ONDISK_PRIVACY_RACE_CANARY_4455".into(),
                    expand_top: 0,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            after_search
                .cards
                .iter()
                .all(|c| c.path != "wiki/ondisk-race.md"),
            "kb_search leaked on-disk privacy:local_only doc before reindex: {:?}",
            after_search.cards
        );

        let after_stage0 = engine
            .kb_search(
                &SearchRequest {
                    query: "wiki/ondisk-race.md".into(),
                    expand_top: 0,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            after_stage0
                .cards
                .iter()
                .all(|c| c.path != "wiki/ondisk-race.md"),
            "Stage-0 exact match leaked on-disk privacy:local_only doc: {:?}",
            after_stage0.cards
        );

        let after_tree = engine
            .kb_query(
                &QueryRequest {
                    query: "Race ONDISK_PRIVACY_RACE_CANARY_4455".into(),
                    mode: QueryMode::Tree,
                    ..Default::default()
                },
                CallerContext::McpAgent,
            )
            .await
            .unwrap();
        assert!(
            after_tree
                .hits
                .iter()
                .all(|h| h.path != "wiki/ondisk-race.md"),
            "Tree mode leaked on-disk privacy:local_only doc: {:?}",
            after_tree.hits
        );

        // Defect 3 & Defect 4: Live-add `wiki/ondisk-race.md` AND `notes/bare-stem-leaf.md` to
        // `.kb/local_only.ignore` + `reload_privacy_fence()` WITHOUT running `privacy_sweep`!
        let ignore_path = engine.config.local_only_ignore_path();
        let mut ig = std::fs::read_to_string(&ignore_path).unwrap();
        ig.push_str("\nwiki/ondisk-race.md\nnotes/bare-stem-leaf.md\n");
        std::fs::write(&ignore_path, ig).unwrap();
        engine.reload_privacy_fence();

        // Defect 3: `doc_gaps` immediately excludes live-fenced doc before sweep!
        let gaps_after = engine.doc_gaps(30).unwrap();
        assert!(
            gaps_after
                .doc_conversions
                .iter()
                .all(|m| m.rel_path.as_deref() != Some("wiki/ondisk-race.md")),
            "doc_gaps leaked live-fenced doc: {:?}",
            gaps_after.doc_conversions
        );
        assert!(
            gaps_after
                .low_conversion_docs
                .iter()
                .all(|m| m.rel_path.as_deref() != Some("wiki/ondisk-race.md"))
        );

        // Defect 4: `kb_outline` immediately drops bare-stem `[[bare-stem-leaf]]` outside `wiki/`!
        let outline = engine
            .kb_outline(
                &OutlineRequest {
                    target: "wiki/bare-stem-linker.md".into(),
                    session_id: Some("sess-audit".into()),
                },
                CallerContext::McpAgent,
            )
            .unwrap();
        assert!(
            outline
                .outgoing_links
                .iter()
                .all(|l| !l.target_key.contains("bare-stem-leaf")
                    && l.target_path.as_deref() != Some("notes/bare-stem-leaf.md")),
            "kb_outline leaked live-fenced bare-stem link outside wiki/: {:?}",
            outline.outgoing_links
        );

        // Defect 5a: `kb_traverse` strictly enforces the 9 §2.6 traverse edge types (rejects `synonymy`).
        let bad_edge_err = engine
            .kb_traverse(
                &TraverseRequest {
                    seed_ids: vec!["wiki/bare-stem-linker.md".into()],
                    direction: "both".into(),
                    edge_types: vec!["synonymy".into()],
                    hops: 1,
                    as_of: None,
                },
                CallerContext::McpAgent,
            )
            .unwrap_err();
        assert_eq!(bad_edge_err.code(), "BAD_REQUEST");

        // Defect 5b: `extract_visual_page_payload` rejects escaping image symlinks even for LocalCli!
        #[cfg(unix)]
        {
            let outside_dir = TempDir::new().unwrap();
            let outside_img = outside_dir.path().join("outside.png");
            std::fs::write(&outside_img, b"PNGDATA").unwrap();
            std::fs::create_dir_all(dir.path().join("assets")).unwrap();
            std::os::unix::fs::symlink(&outside_img, dir.path().join("assets/escape.png")).unwrap();
            std::fs::write(
                dir.path().join("wiki/visual-symlink.md"),
                "---\ntitle: Visual Symlink\ntype: note\nstatus: active\n---\n# Img\n![Esc](../assets/escape.png)\n",
            )
            .unwrap();
            let vis_local = engine
                .kb_read_local(&ReadRequest {
                    target: "wiki/visual-symlink.md".into(),
                    view: ReadView::VisualPage,
                    page_num: Some(1),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(
                vis_local.content["total_visual_pages"].as_u64(),
                Some(0),
                "escaping image symlink must be rejected even for LocalCli: {}",
                vis_local.content
            );
        }
    }
}
