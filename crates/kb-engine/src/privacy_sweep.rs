//! Live `.kb/local_only.ignore` privacy fence swap & immediate dual-plane reconciliation sweep.
//!
//! Closing the live-edit privacy race window (Blueprint §2.4 / §4.3 #2):
//! 1. On `.kb/local_only.ignore` change (or explicit `reconcile_privacy_fence`), atomically swap
//!    `ArcSwap<LocalOnlyPrivacyFence>` FIRST so all concurrent `kb_query`, `kb_read`, `kb_graph`,
//!    and `PolicyRouter` calls observe the updated fence instantaneously (0 disk reload per query).
//! 2. Sweep SQLite WAL (`documents.privacy`, `links.source_privacy`, `temporal_conflicts_cache`)
//!    and atomically enqueue `OutboxOp::UpdatePrivacy` rows into standalone `lance_outbox`.
//! 3. If Standard and LocalOnly occupy distinct vector spaces (e.g. Profile C2 `voyage-context-3`
//!    vs local `Qwen3`), migrate flipped documents cleanly out of the cloud space.
//! 4. Drain pending privacy/tombstone rows into `SearchIndex` immediately with `checkout_latest()`.
//! 5. Rebuild `LiveGraph` (and scrub `_git_cochange` / ANN `_synonymy`) if any paths flipped.

use std::sync::Arc;

use arc_swap::ArcSwap;
use kb_core::{KbConfig, KbResult, LocalOnlyPrivacyFence, PrivacyLevel};
use kb_models::{PolicyRouter, load_graph_overrides};
use kb_store::{CatalogSqliteStore, LiveGraph, PrivacySweepStats, SearchIndex};
use serde::{Deserialize, Serialize};

use crate::indexer::{index_single_file_with_fence, rebuild_live_graph_with_extras};
use crate::reconciler::{
    collect_known_vec_spaces, reconcile_outbox_all, reconcile_tombstones_only,
    run_ann_synonymy_refresh,
};

/// Result summary returned by [`run_privacy_sweep`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrivacySweepReport {
    pub stats: PrivacySweepStats,
    pub outbox_drained: usize,
    pub space_migrated_docs: usize,
    pub graph_rebuilt: bool,
}

/// Reload `.kb/local_only.ignore` from disk and atomically swap the cached `ArcSwap` fence.
///
/// Readers on the hot query path ONLY call `privacy_fence.load_full()` (zero per-query disk I/O).
pub fn reload_privacy_fence_atomic(
    config: &KbConfig,
    privacy_fence: &ArcSwap<LocalOnlyPrivacyFence>,
) -> Arc<LocalOnlyPrivacyFence> {
    let loaded = Arc::new(LocalOnlyPrivacyFence::load_for_vault(
        &config.vault_root,
        &config.local_only_ignore_path(),
    ));
    privacy_fence.store(Arc::clone(&loaded));
    loaded
}

/// Atomically reload `.kb/local_only.ignore`, sweep SQLite WAL + `lance_outbox`, drain
/// LanceDB privacy updates immediately, and scrub `LiveGraph` if any document's privacy changed.
pub async fn run_privacy_sweep<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence_slot: &ArcSwap<LocalOnlyPrivacyFence>,
) -> KbResult<PrivacySweepReport> {
    // Step 1: Atomic ArcSwap FIRST — closes live-edit window instantaneously for concurrent readers.
    let fresh = reload_privacy_fence_atomic(config, privacy_fence_slot);

    // Step 2: Sweep SQLite WAL catalog and enqueue `OutboxOp::UpdatePrivacy` rows atomically.
    let known_spaces = collect_known_vec_spaces(search, router).await?;
    let stats = catalog.reconcile_privacy_with_fence(&fresh, &known_spaces)?;

    // Step 3: If Standard and LocalOnly use separate vector spaces (Profile C2), migrate any
    // affected documents across vector partitions cleanly so LocalOnly vectors never remain in
    // a cloud-indexed table.
    let std_space = router
        .embedder()
        .active_embedding_space_id(PrivacyLevel::Standard);
    let local_space = router
        .embedder()
        .active_embedding_space_id(PrivacyLevel::LocalOnly);
    let mut space_migrated_docs = 0usize;

    if !stats.affected_paths.is_empty() && std_space != local_space {
        let overrides = load_graph_overrides(&config.graph_overrides_path());
        for rel in &stats.affected_paths {
            if index_single_file_with_fence(config, catalog, graph, router, &overrides, &fresh, rel)
                .is_ok()
            {
                space_migrated_docs += 1;
            }
        }
    }

    // Step 4: Drain LanceDB privacy updates (and any space-migration upserts/deletes) immediately.
    let rec = if space_migrated_docs > 0 {
        reconcile_outbox_all(config, catalog, search, router, &fresh, None).await?
    } else {
        reconcile_tombstones_only(config, catalog, search, router).await?
    };

    // Step 5: Scrub `LiveGraph` (stem aliases, optional Git co-change, and ANN synonymy) if any
    // document changed privacy state.
    let mut graph_rebuilt = false;
    if !stats.affected_paths.is_empty() {
        let _ = rebuild_live_graph_with_extras(
            config,
            catalog,
            graph,
            &fresh,
            config.storage.enable_git_cochange,
        )
        .await?;
        let _ = run_ann_synonymy_refresh(config, catalog, search, graph, router, &fresh).await;
        let _ = graph.compact_now();
        graph_rebuilt = true;
    }

    Ok(PrivacySweepReport {
        stats,
        outbox_drained: rec.outbox_acked,
        space_migrated_docs,
        graph_rebuilt,
    })
}
