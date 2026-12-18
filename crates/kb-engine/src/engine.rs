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
    CallerContext, ChunkRecord, DEFAULT_LOCAL_ONLY_IGNORE_CONTENT, DocStatus, FlatYamlValue,
    Frontmatter, HeadingNode, InferenceTier, KbConfig, KbError, KbResult, LocalOnlyPrivacyFence,
    PolicyVerificationReport, PrivacyLevel, QueryResponse, ReadView, SpendLedger, SpendStatus,
    TelemetryStore, TrustTier, blake3_hex, canonical_vault_rel_path, extract_section,
    is_forbidden_config_or_override_path, is_markdown_path, normalize_vault_path,
    parse_date_to_epoch, parse_frontmatter, parse_markdown, patch_auto_fence,
    patch_frontmatter_lossless, patch_section, render_frontmatter, resolve_vault_path,
    split_frontmatter, validate_mcp_read_path, validate_mcp_write_path,
};
use kb_models::{
    CandleQwen3Reranker, CandleRerankFactory, EmbedderRouter, PolicyRouter, RerankerRouter,
    SidecarClient, apply_graph_overrides, load_graph_overrides, parse_canonical_claims_markdown,
};
use kb_store::{
    CatalogDocument, CatalogSqliteStore, CatalogStats, CompactionStats, CsrEdge, EdgeKind,
    ExpandOptions, GraphExpansionResult, LiveGraph, NodeKind, VaultWriter, WriteLoopBreaker,
    WriteOutcome, spawn_vault_watcher,
};
use parking_lot::Mutex;
use percent_encoding::percent_decode_str;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::indexer::{
    IndexSummary, hydrate_live_graph_from_catalog, index_single_file_with_fence, reindex_vault,
    reindex_vault_cancellable,
};
use crate::jobs::{JobManager, JobRecord};
use crate::privacy_sweep::{PrivacySweepReport, reload_privacy_fence_atomic, run_privacy_sweep};
use crate::query::{QueryRequest, execute_query, materialize_visible_conflicts, recall_hybrid_rrf};
use crate::reconciler::{
    LazySearchIndex, ReconcileSummary, reconcile_outbox_all, reconcile_tombstones_only,
    run_ann_synonymy_refresh, run_safe_lance_optimize,
};

// =============================================================================
// Tool Request / Response Payloads (Strictly Flat, Zero Union Types)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRequest {
    pub target: String,
    #[serde(default)]
    pub view: ReadView,
    pub section: Option<String>,
    pub line_start: Option<usize>,
    pub line_end: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadResponse {
    pub path: String,
    pub uri: String,
    pub view: String,
    pub hash: String,
    pub content: serde_json::Value,
    pub line_start: Option<usize>,
    pub line_end: Option<usize>,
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

fn default_dir() -> String {
    "both".to_string()
}
fn default_hops() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteRequest {
    pub action: String,
    pub path: String,
    pub content: Option<String>,
    pub section: Option<String>,
    pub if_match_hash: Option<String>,
    #[serde(default)]
    pub unset_fields: Vec<String>,
    // Strictly flat Obsidian-native frontmatter patch fields
    pub title: Option<String>,
    #[serde(rename = "type")]
    pub doc_type: Option<String>,
    pub status: Option<String>,
    pub trust_tier: Option<String>,
    pub pinned: Option<bool>,
    pub privacy: Option<String>,
    pub tags: Option<Vec<String>>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub supersedes: Option<Vec<String>>,
    pub depends_on: Option<Vec<String>>,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub source_url: Option<String>,
}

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdminRequest {
    pub action: String, // "status" | "health" | "spend" | "conflicts" | "verify_policy" | "reindex" | "compact" | "clear_billing_paused"
    pub job_id: Option<String>,
    pub as_of: Option<String>,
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

    // =========================================================================
    // Tool 2: kb_read (accepts vault paths OR kb:// URIs; always returns blake3 hash)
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
        self.touch_activity();
        let (rel_path, uri_view_override) = parse_kb_target(&req.target)?;
        if rel_path == "_status" {
            let health = self.health_report()?;
            let serialized = serde_json::to_string(&health).unwrap_or_default();
            return Ok(ReadResponse {
                path: "_status".into(),
                uri: "kb://status".into(),
                view: "status".into(),
                hash: blake3_hex(serialized.as_bytes()),
                content: serde_json::to_value(health).unwrap_or(serde_json::Value::Null),
                line_start: None,
                line_end: None,
            });
        }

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
            if self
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

        let raw = std::fs::read_to_string(&abs)?;
        if is_mcp_agent
            && (is_indexable_text_path(&norm) || is_indexable_text_path(&canon_rel))
            && split_frontmatter(&raw).0.is_some()
        {
            match parse_frontmatter(&raw) {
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
        let hash = blake3_hex(raw.as_bytes());
        let view = uri_view_override.unwrap_or(req.view);

        let (content, l_start, l_end) = match view {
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
                let catalog_headings: Vec<HeadingNode> =
                    if let Some(doc) = self.catalog.get_document_by_path(&norm)? {
                        self.catalog
                            .list_doc_headings(&doc.doc_id)?
                            .into_iter()
                            .map(|h| HeadingNode {
                                level: h.level,
                                title: h.title,
                                disambiguated_path: h.breadcrumb,
                                line_start: h.line_start,
                                line_end: h.line_end,
                                token_estimate: h.token_count,
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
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
                    serde_json::to_value(claims).map_err(|e| KbError::Internal(e.to_string()))?,
                    None,
                    None,
                )
            }
            ReadView::Snippet | ReadView::Section | ReadView::Lines | ReadView::VisualPage => {
                if let Some(ref sec) = req.section {
                    let parsed = parse_markdown(&raw)?;
                    let (ls, le, txt) = extract_section(&raw, &parsed, sec, &norm)?;
                    (serde_json::Value::String(txt), Some(ls), Some(le))
                } else {
                    let all_lines: Vec<&str> = raw.lines().collect();
                    let ls = req.line_start.unwrap_or(1).max(1);
                    let le = req
                        .line_end
                        .unwrap_or_else(|| (ls + 79).min(all_lines.len().max(1)))
                        .min(all_lines.len().max(1));
                    let s_idx = ls.saturating_sub(1).min(all_lines.len());
                    let e_idx = le.min(all_lines.len());
                    let slice = if s_idx < e_idx {
                        all_lines[s_idx..e_idx].join("\n")
                    } else {
                        String::new()
                    };
                    (serde_json::Value::String(slice), Some(ls), Some(le))
                }
            }
        };

        Ok(ReadResponse {
            path: norm.clone(),
            uri: format!("kb://doc/{norm}"),
            view: format!("{view:?}").to_ascii_lowercase(),
            hash,
            content,
            line_start: l_start,
            line_end: l_end,
        })
    }

    // =========================================================================
    // Tool 3: kb_graph (1–2 hop expansion from frontier seed_ids[], max 5)
    // =========================================================================
    pub fn kb_graph(&self, req: &GraphRequest) -> KbResult<GraphExpansionResult> {
        self.touch_activity();
        if req.seed_ids.is_empty() {
            return Err(KbError::BadRequest("seed_ids must not be empty".into()));
        }
        let edge_kinds: Vec<EdgeKind> = req.edge_types.iter().map(|s| EdgeKind::parse(s)).collect();
        let as_of_epoch = parse_optional_as_of(req.as_of.as_deref())?;
        let fence = self.current_privacy_fence();
        let doc_cache: RefCell<HashMap<String, Result<Option<CatalogDocument>, ()>>> =
            RefCell::new(HashMap::new());
        let is_path_allowed = |rel: &str| -> bool {
            let rel_lower = rel.to_ascii_lowercase();
            if rel_lower.starts_with("proposed/")
                || fence.is_local_only(rel)
                || is_forbidden_config_or_override_path(rel)
            {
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
                    doc.status != DocStatus::Proposed
                        && doc.privacy != PrivacyLevel::LocalOnly
                        && doc.trust_tier != TrustTier::UntrustedExternal
                }
                Ok(None) => !rel_lower.starts_with("raw/"),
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
        Ok(snap.expand_hops_filtered(
            &req.seed_ids,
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
        ))
    }

    // =========================================================================
    // Tool 4: kb_write (CAS-guarded, fail-closed pinned & trust elevation)
    // =========================================================================
    pub async fn kb_write(&self, req: &WriteRequest, is_mcp_agent: bool) -> KbResult<WriteOutcome> {
        self.touch_activity();
        let norm = normalize_vault_path(&req.path)?;

        if req.action == "stage_proposal" {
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
            fm.doc_type.get_or_insert_with(|| "proposal".to_string());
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
        let outcome = self
            .writer
            .update_markdown(&norm, req.if_match_hash.as_deref(), is_mcp_agent, |before| {
                match req.action.as_str() {
                    "create" => {
                        if before.is_some() && req.if_match_hash.is_none() {
                            return Err(KbError::BadRequest(format!(
                                "file `{norm_for_err}` already exists; use patch_section, append, or set_frontmatter with if_match_hash"
                            )));
                        }
                        let raw_body = req.content.as_deref().unwrap_or("");
                        let (merged_fm, clean_body) =
                            merge_write_req_into_content(req, &norm_for_err, raw_body)?;
                        Ok(format!("{}{}", render_frontmatter(&merged_fm), clean_body))
                    }
                    "patch_section" => {
                        let existing =
                            before.ok_or_else(|| KbError::NotFound(norm_for_err.clone()))?;
                        let sec = req.section.as_deref().ok_or_else(|| {
                            KbError::BadRequest("patch_section requires `section`".into())
                        })?;
                        let body = req.content.as_deref().unwrap_or("");
                        if sec == "kb:auto" || sec == kb_core::AUTO_FENCE_START {
                            patch_auto_fence(existing, body, &norm_for_err)
                        } else {
                            patch_section(existing, sec, body, &norm_for_err)
                        }
                    }
                    "append" => {
                        let existing = before.unwrap_or("");
                        let add = req.content.as_deref().unwrap_or("");
                        if existing.ends_with('\n') || existing.is_empty() {
                            Ok(format!("{existing}{add}\n"))
                        } else {
                            Ok(format!("{existing}\n{add}\n"))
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
                                        "trust_tier" | "pinned" | "source_url"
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
                        patch_frontmatter_lossless(existing, &sets, &req.unset_fields)
                    }
                    other => Err(KbError::BadRequest(format!(
                        "unsupported kb_write action `{other}`"
                    ))),
                }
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
        let mut out = vec![(
            "kb://status".to_string(),
            "KB Daemon Health & Stats".to_string(),
            "application/json".to_string(),
        )];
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

fn parse_kb_target(target: &str) -> KbResult<(String, Option<ReadView>)> {
    let t = target.trim();
    if t == "kb://status" {
        return Ok(("_status".to_string(), None));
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
        domain: req.domain.clone().or(existing_fm.domain),
        scope: req.scope.clone().or(existing_fm.scope),
        library: req.library.clone().or(existing_fm.library),
        version_range: req.version_range.clone().or(existing_fm.version_range),
        source_url: effective_source_url,
        created: existing_fm.created.or_else(|| Some(today.clone())),
        updated: Some(today),
        ..Default::default()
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

    use kb_core::{PolicyConfig, QueryMode};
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
                    section: None,
                    line_start: None,
                    line_end: None,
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
                job_id: None,
                as_of: None,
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
                section: None,
                line_start: None,
                line_end: None,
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
                    unset_fields: vec![],
                    title: None,
                    doc_type: None,
                    status: None,
                    trust_tier: None,
                    pinned: None,
                    privacy: None,
                    tags: None,
                    valid_from: None,
                    valid_until: None,
                    supersedes: None,
                    depends_on: None,
                    domain: None,
                    scope: None,
                    library: None,
                    version_range: None,
                    source_url: None,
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
                    content: None,
                    section: None,
                    if_match_hash: Some(w_auto.hash),
                    unset_fields: vec!["type".into()],
                    title: None,
                    doc_type: None,
                    status: None,
                    trust_tier: None,
                    pinned: None,
                    privacy: None,
                    tags: Some(vec!["verified".into()]),
                    valid_from: None,
                    valid_until: None,
                    supersedes: None,
                    depends_on: None,
                    domain: Some("billing".into()),
                    scope: None,
                    library: None,
                    version_range: None,
                    source_url: None,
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
                    section: None,
                    if_match_hash: None,
                    unset_fields: vec![],
                    title: Some("Draft ADR".into()),
                    doc_type: Some("adr".into()),
                    status: None,
                    trust_tier: None,
                    pinned: None,
                    privacy: None,
                    tags: None,
                    valid_from: None,
                    valid_until: None,
                    supersedes: None,
                    depends_on: None,
                    domain: None,
                    scope: None,
                    library: None,
                    version_range: None,
                    source_url: None,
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
}
