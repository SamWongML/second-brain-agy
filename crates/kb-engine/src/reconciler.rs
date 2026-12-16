//! Unbounded crash-safe `lance_outbox` reconciler, `LazySearchIndex` wrapper (Guardrail #3),
//! Guardrail #1 rapid-edit staleness checks, privacy-partitioned embedding routing,
//! `checkout_latest()` visibility refresh, safe `>= 600s` compaction, and O(log E) ANN synonymy.
//!
//! **Guardrail #3 (Strict Isolation):** Zero `arrow_*` or `lancedb` imports appear anywhere in
//! `kb-engine`; all search plane calls execute strictly through `kb_store::SearchIndex`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use kb_core::{
    DocStatus, KbConfig, KbError, KbResult, LocalOnlyPrivacyFence, OutboxOp, OutboxTableKind,
    PrivacyLevel, StorageConfig,
};
use kb_models::{
    PolicyRouter, apply_graph_overrides, load_graph_overrides, parse_canonical_claims_markdown,
};
use kb_store::{
    AnnSynonymyConfig, BoxFuture, CatalogOutboxRow, CatalogSqliteStore, ClaimNeighbor,
    CompactionStats, FtsHit, IndexChunkDoc, IndexClaimRecord, IndexSearchFilter, IndexVectorRecord,
    LanceSearchIndex, LiveGraph, SearchIndex, VecHit, discover_ann_synonymy_edges,
};
use serde::{Deserialize, Serialize};
use tokio::sync::OnceCell;
use tokio_util::sync::CancellationToken;

/// Default batch size per SQLite `lance_outbox` fetch (unbounded loop — NO 5,000-item cap).
pub const DEFAULT_OUTBOX_BATCH_SIZE: usize = 64;

/// Transient JSON payload stored in `lance_outbox.staged_payload_json` for `ClaimsVec` upserts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedClaimPayload {
    pub claim_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub evidence_span: Option<String>,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
}

/// Summary returned by [`reconcile_outbox_batch`], [`reconcile_outbox_all`], and
/// [`reconcile_tombstones_only`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconcileSummary {
    pub batches_processed: usize,
    pub fts_upserted: usize,
    pub vec_upserted: usize,
    pub claims_upserted: usize,
    pub deletes_applied: usize,
    pub privacy_updates_applied: usize,
    pub stale_skipped: usize,
    pub outbox_acked: usize,
}

impl ReconcileSummary {
    pub fn merge(&mut self, other: Self) {
        self.batches_processed += other.batches_processed;
        self.fts_upserted += other.fts_upserted;
        self.vec_upserted += other.vec_upserted;
        self.claims_upserted += other.claims_upserted;
        self.deletes_applied += other.deletes_applied;
        self.privacy_updates_applied += other.privacy_updates_applied;
        self.stale_skipped += other.stale_skipped;
        self.outbox_acked += other.outbox_acked;
    }

    pub fn total_applied(&self) -> usize {
        self.fts_upserted
            + self.vec_upserted
            + self.claims_upserted
            + self.deletes_applied
            + self.privacy_updates_applied
            + self.stale_skipped
    }
}

// =============================================================================
// Lazy Single-Flight `SearchIndex` Handle (Sync-Open Safe + Guardrail #3)
// =============================================================================

enum SearchIndexBackend {
    Lance {
        dir: PathBuf,
        storage_config: StorageConfig,
    },
    Custom(Arc<dyn SearchIndex>),
}

/// Async-lazy, single-flight [`SearchIndex`] handle.
///
/// Allows `BrainEngine::open` to remain synchronous (safe inside current-thread `#[tokio::test]`
/// and multi-thread `#[tokio::main]` runtimes) while opening Embedded LanceDB exactly once on
/// first async use (or eagerly via `BrainEngine::open_async`).
pub struct LazySearchIndex {
    backend: SearchIndexBackend,
    cell: OnceCell<Arc<dyn SearchIndex>>,
}

impl LazySearchIndex {
    /// Create a lazy Embedded LanceDB search index rooted at `dir` (typically `.kb/search.lance`).
    pub fn new_lance(dir: PathBuf, storage_config: StorageConfig) -> Self {
        Self {
            backend: SearchIndexBackend::Lance {
                dir,
                storage_config,
            },
            cell: OnceCell::new(),
        }
    }

    /// Wrap an already-initialized custom [`SearchIndex`] (ideal for unit/mock tests).
    pub fn from_ready(index: Arc<dyn SearchIndex>) -> Self {
        let cell = OnceCell::new();
        let _ = cell.set(Arc::clone(&index));
        Self {
            backend: SearchIndexBackend::Custom(index),
            cell,
        }
    }

    /// Returns `true` if the underlying search index has already been initialized.
    pub fn is_initialized(&self) -> bool {
        self.cell.initialized()
    }

    /// Ensure the underlying search index is open and ready.
    pub async fn ensure_open(&self) -> KbResult<Arc<dyn SearchIndex>> {
        self.get_or_init().await
    }

    async fn get_or_init(&self) -> KbResult<Arc<dyn SearchIndex>> {
        let idx = self
            .cell
            .get_or_try_init(|| async {
                match &self.backend {
                    SearchIndexBackend::Lance {
                        dir,
                        storage_config,
                    } => {
                        let lance = LanceSearchIndex::open(dir, storage_config.clone()).await?;
                        Ok::<Arc<dyn SearchIndex>, KbError>(Arc::new(lance))
                    }
                    SearchIndexBackend::Custom(custom) => Ok(Arc::clone(custom)),
                }
            })
            .await?;
        Ok(Arc::clone(idx))
    }
}

impl SearchIndex for LazySearchIndex {
    fn upsert_fts_chunks<'a>(
        &'a self,
        chunks: &'a [IndexChunkDoc],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.upsert_fts_chunks(chunks).await
        })
    }

    fn delete_fts_by_chunk_ids<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.delete_fts_by_chunk_ids(chunk_ids).await
        })
    }

    fn delete_fts_by_doc_id<'a>(&'a self, doc_id: &'a str) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.delete_fts_by_doc_id(doc_id).await
        })
    }

    fn upsert_vec_chunks<'a>(
        &'a self,
        space_id: &'a str,
        records: &'a [IndexVectorRecord],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.upsert_vec_chunks(space_id, records).await
        })
    }

    fn delete_vec_by_chunk_ids<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.delete_vec_by_chunk_ids(space_id, chunk_ids).await
        })
    }

    fn delete_vec_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.delete_vec_by_doc_id(space_id, doc_id).await
        })
    }

    fn update_privacy_for_doc<'a>(
        &'a self,
        doc_id: &'a str,
        privacy: PrivacyLevel,
        spaces: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.update_privacy_for_doc(doc_id, privacy, spaces).await
        })
    }

    fn search_fts<'a>(
        &'a self,
        query: &'a str,
        filter: &'a IndexSearchFilter,
        limit: usize,
    ) -> BoxFuture<'a, KbResult<Vec<FtsHit>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.search_fts(query, filter, limit).await
        })
    }

    fn search_vec<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        filter: &'a IndexSearchFilter,
        limit: usize,
        include_vectors: bool,
    ) -> BoxFuture<'a, KbResult<Vec<VecHit>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.search_vec(space_id, query_vec, filter, limit, include_vectors)
                .await
        })
    }

    fn fetch_vectors<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, Vec<f32>>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.fetch_vectors(space_id, chunk_ids).await
        })
    }

    fn fetch_fts_bodies<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, String>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.fetch_fts_bodies(chunk_ids).await
        })
    }

    fn list_vec_spaces<'a>(&'a self) -> BoxFuture<'a, KbResult<Vec<String>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.list_vec_spaces().await
        })
    }

    fn upsert_claims<'a>(
        &'a self,
        space_id: &'a str,
        claims: &'a [IndexClaimRecord],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.upsert_claims(space_id, claims).await
        })
    }

    fn delete_claims_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.delete_claims_by_doc_id(space_id, doc_id).await
        })
    }

    fn search_claim_neighbors<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        k: usize,
        min_cosine: f32,
    ) -> BoxFuture<'a, KbResult<Vec<ClaimNeighbor>>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.search_claim_neighbors(space_id, query_vec, k, min_cosine)
                .await
        })
    }

    fn checkout_latest<'a>(&'a self) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.checkout_latest().await
        })
    }

    fn optimize_safe<'a>(
        &'a self,
        retention_secs: u64,
    ) -> BoxFuture<'a, KbResult<CompactionStats>> {
        Box::pin(async move {
            let idx = self.get_or_init().await?;
            idx.optimize_safe(retention_secs).await
        })
    }
}

// =============================================================================
// Unbounded Causal Outbox Reconciler (Guardrail #1 + Zero Cloud Egress)
// =============================================================================

/// Collect all known LanceDB vector spaces (discovered from disk + configured active/local spaces).
pub async fn collect_known_vec_spaces<S: SearchIndex + ?Sized>(
    search: &S,
    router: &PolicyRouter,
) -> KbResult<Vec<String>> {
    let mut set: HashSet<String> = search
        .list_vec_spaces()
        .await
        .unwrap_or_default()
        .into_iter()
        .collect();
    set.insert(
        router
            .embedder()
            .active_embedding_space_id(PrivacyLevel::Standard),
    );
    set.insert(
        router
            .embedder()
            .active_embedding_space_id(PrivacyLevel::LocalOnly),
    );
    let mut out: Vec<String> = set.into_iter().filter(|s| !s.is_empty()).collect();
    out.sort();
    Ok(out)
}

#[derive(Default)]
struct PendingUpsertSegment {
    touched_docs: HashSet<String>,
    fts_upserts: Vec<(i64, IndexChunkDoc)>,
    vec_upserts: Vec<(i64, Option<String>, IndexChunkDoc)>,
    claim_upserts: Vec<(i64, Option<String>, StagedClaimPayload)>,
    stale_ack_ids: Vec<i64>,
}

impl PendingUpsertSegment {
    fn is_empty(&self) -> bool {
        self.fts_upserts.is_empty()
            && self.vec_upserts.is_empty()
            && self.claim_upserts.is_empty()
            && self.stale_ack_ids.is_empty()
    }
}

/// Drain ALL pending `lance_outbox` rows idempotently in unbounded batches until empty (or cancelled).
///
/// Guarantees:
/// - **No 5,000-item cap:** drains arbitrarily large backlogs cleanly.
/// - **Guardrail #1:** verifies `outbox.chunk_hash == chunks_manifest.chunk_hash` BEFORE embedding,
///   skipping superseded rapid edits and reading transient staged payloads safely if a file moved.
/// - **Zero cloud egress for `local_only`:** live-checks `privacy_fence` before embedding and routes
///   all `local_only` chunks strictly to local Tier A/B embedders.
/// - **Immediate reader visibility:** calls `search.checkout_latest().await?` after flushing.
pub async fn reconcile_outbox_all<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
    cancel: Option<&CancellationToken>,
) -> KbResult<ReconcileSummary> {
    let mut total = ReconcileSummary::default();
    let batch_size = config
        .inference
        .tier_a
        .batch_size
        .max(DEFAULT_OUTBOX_BATCH_SIZE);

    loop {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(KbError::Internal("outbox reconciliation cancelled".into()));
        }
        let batch_summary = reconcile_outbox_batch(
            config,
            catalog,
            search,
            router,
            privacy_fence,
            batch_size,
            cancel,
        )
        .await?;

        if batch_summary.outbox_acked == 0 {
            break;
        }
        total.merge(batch_summary);
    }

    if total.outbox_acked > 0 {
        search.checkout_latest().await?;
    }
    Ok(total)
}

/// Drain up to `batch_size` rows from `lance_outbox` preserving strict per-document causal order.
#[allow(clippy::too_many_arguments)]
pub async fn reconcile_outbox_batch<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
    batch_size: usize,
    cancel: Option<&CancellationToken>,
) -> KbResult<ReconcileSummary> {
    let rows = catalog.fetch_pending_outbox(batch_size.max(1))?;
    if rows.is_empty() {
        return Ok(ReconcileSummary::default());
    }

    let mut summary = ReconcileSummary {
        batches_processed: 1,
        ..Default::default()
    };
    let mut segment = PendingUpsertSegment::default();
    let mut cached_spaces: Option<Vec<String>> = None;

    for row in rows {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            if !segment.is_empty() {
                flush_upsert_segment(
                    catalog,
                    search,
                    router,
                    privacy_fence,
                    &mut segment,
                    &mut summary,
                )
                .await?;
            }
            return Err(KbError::Internal("outbox reconciliation cancelled".into()));
        }

        match row.entry.op {
            OutboxOp::Upsert => match row.entry.table_kind {
                OutboxTableKind::ChunksFts | OutboxTableKind::ChunksVec => {
                    // Guardrail #1: verify freshness against `chunks_manifest.chunk_hash` and
                    // resolve staged payload (or canonical byte range fallback) BEFORE embedding!
                    match catalog.resolve_outbox_chunk_doc(&row, &config.vault_root)? {
                        None => {
                            summary.stale_skipped += 1;
                            segment.stale_ack_ids.push(row.entry.outbox_id);
                        }
                        Some(mut chunk_doc) => {
                            // Refresh privacy live against the current ArcSwap privacy fence.
                            chunk_doc.privacy = privacy_fence
                                .effective_privacy(&chunk_doc.rel_path, chunk_doc.privacy);
                            segment.touched_docs.insert(row.entry.doc_id.clone());
                            if row.entry.table_kind == OutboxTableKind::ChunksFts {
                                segment.fts_upserts.push((row.entry.outbox_id, chunk_doc));
                            } else {
                                segment.vec_upserts.push((
                                    row.entry.outbox_id,
                                    row.entry.embedding_space_id.clone(),
                                    chunk_doc,
                                ));
                            }
                        }
                    }
                }
                OutboxTableKind::ClaimsVec => {
                    if catalog.get_document_by_id(&row.entry.doc_id)?.is_none() {
                        summary.stale_skipped += 1;
                        segment.stale_ack_ids.push(row.entry.outbox_id);
                        continue;
                    }
                    let Some(ref raw_json) = row.staged_payload_json else {
                        summary.stale_skipped += 1;
                        segment.stale_ack_ids.push(row.entry.outbox_id);
                        continue;
                    };
                    match serde_json::from_str::<StagedClaimPayload>(raw_json) {
                        Ok(mut claim) => {
                            claim.privacy =
                                privacy_fence.effective_privacy(&claim.rel_path, claim.privacy);
                            segment.touched_docs.insert(row.entry.doc_id.clone());
                            segment.claim_upserts.push((
                                row.entry.outbox_id,
                                row.entry.embedding_space_id.clone(),
                                claim,
                            ));
                        }
                        Err(e) => {
                            tracing::warn!(
                                outbox_id = row.entry.outbox_id,
                                error = %e,
                                "skipping malformed staged claim payload in lance_outbox"
                            );
                            summary.stale_skipped += 1;
                            segment.stale_ack_ids.push(row.entry.outbox_id);
                        }
                    }
                }
                OutboxTableKind::VisualPages => {
                    // Phase 3 visual_pages_v2 reserved; ack cleanly if ever encountered in Phase 1.
                    summary.stale_skipped += 1;
                    segment.stale_ack_ids.push(row.entry.outbox_id);
                }
            },

            OutboxOp::Delete | OutboxOp::UpdatePrivacy => {
                // Preserve strict causal ordering: flush any buffered upserts touching this doc first.
                if segment.touched_docs.contains(&row.entry.doc_id)
                    || !segment.stale_ack_ids.is_empty()
                {
                    flush_upsert_segment(
                        catalog,
                        search,
                        router,
                        privacy_fence,
                        &mut segment,
                        &mut summary,
                    )
                    .await?;
                }

                let spaces = match cached_spaces.as_ref() {
                    Some(s) => s.clone(),
                    None => {
                        let discovered = collect_known_vec_spaces(search, router).await?;
                        cached_spaces = Some(discovered.clone());
                        discovered
                    }
                };

                if let Err(err) =
                    apply_tombstone_or_privacy_row(catalog, search, &row, &spaces, &mut summary)
                        .await
                {
                    let _ = catalog.increment_outbox_attempts(&[row.entry.outbox_id]);
                    return Err(err);
                }

                let acked = catalog.ack_outbox_ids(&[row.entry.outbox_id])?;
                summary.outbox_acked += acked;
            }
        }
    }

    if !segment.is_empty() {
        flush_upsert_segment(
            catalog,
            search,
            router,
            privacy_fence,
            &mut segment,
            &mut summary,
        )
        .await?;
    }

    search.checkout_latest().await?;
    Ok(summary)
}

/// Fast zero-embedding boot/query tombstone catch-up: replays all pending `Delete`,
/// `UpdatePrivacy`, and stale `Upsert` rows from `lance_outbox` so readers NEVER observe ghost
/// chunks or stale privacy flags even before vector embedding catches up.
pub async fn reconcile_tombstones_only<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    router: &PolicyRouter,
) -> KbResult<ReconcileSummary> {
    let rows = catalog.fetch_pending_outbox(4096)?;
    if rows.is_empty() {
        return Ok(ReconcileSummary::default());
    }

    let mut summary = ReconcileSummary::default();
    let mut ack_ids: Vec<i64> = Vec::new();
    let mut cached_spaces: Option<Vec<String>> = None;

    for row in rows {
        match row.entry.op {
            OutboxOp::Delete | OutboxOp::UpdatePrivacy => {
                let spaces = match cached_spaces.as_ref() {
                    Some(s) => s.clone(),
                    None => {
                        let discovered = collect_known_vec_spaces(search, router).await?;
                        cached_spaces = Some(discovered.clone());
                        discovered
                    }
                };
                if let Err(err) =
                    apply_tombstone_or_privacy_row(catalog, search, &row, &spaces, &mut summary)
                        .await
                {
                    let _ = catalog.increment_outbox_attempts(&[row.entry.outbox_id]);
                    return Err(err);
                }
                ack_ids.push(row.entry.outbox_id);
            }
            OutboxOp::Upsert => {
                // Quickly ACK already-superseded/deleted upserts (Guardrail #1), leaving fresh
                // upserts intact for the full reconciler.
                let is_fresh = match row.entry.table_kind {
                    OutboxTableKind::ChunksFts | OutboxTableKind::ChunksVec => {
                        catalog.is_outbox_entry_fresh(&row.entry)?
                    }
                    OutboxTableKind::ClaimsVec => {
                        catalog.get_document_by_id(&row.entry.doc_id)?.is_some()
                    }
                    OutboxTableKind::VisualPages => false,
                };
                if !is_fresh {
                    summary.stale_skipped += 1;
                    ack_ids.push(row.entry.outbox_id);
                }
            }
        }
    }

    if !ack_ids.is_empty() {
        search.checkout_latest().await?;
        summary.outbox_acked = catalog.ack_outbox_ids(&ack_ids)?;
        summary.batches_processed = 1;
    }

    let _ = config;
    Ok(summary)
}

async fn apply_tombstone_or_privacy_row<S: SearchIndex + ?Sized>(
    catalog: &CatalogSqliteStore,
    search: &S,
    row: &CatalogOutboxRow,
    known_spaces: &[String],
    summary: &mut ReconcileSummary,
) -> KbResult<()> {
    match row.entry.op {
        OutboxOp::Delete => {
            match row.entry.table_kind {
                OutboxTableKind::ChunksFts => {
                    if row.is_doc_level_delete() {
                        search.delete_fts_by_doc_id(&row.entry.doc_id).await?;
                    } else {
                        search
                            .delete_fts_by_chunk_ids(std::slice::from_ref(&row.entry.target_id))
                            .await?;
                    }
                }
                OutboxTableKind::ChunksVec => {
                    let target_spaces: Vec<String> = match row.entry.embedding_space_id.as_deref() {
                        Some(sp) if !sp.is_empty() => vec![sp.to_string()],
                        _ => known_spaces.to_vec(),
                    };
                    for sp in &target_spaces {
                        if row.is_doc_level_delete() {
                            search.delete_vec_by_doc_id(sp, &row.entry.doc_id).await?;
                        } else {
                            search
                                .delete_vec_by_chunk_ids(
                                    sp,
                                    std::slice::from_ref(&row.entry.target_id),
                                )
                                .await?;
                        }
                    }
                }
                OutboxTableKind::ClaimsVec => {
                    let target_spaces: Vec<String> = match row.entry.embedding_space_id.as_deref() {
                        Some(sp) if !sp.is_empty() => vec![sp.to_string()],
                        _ => known_spaces.to_vec(),
                    };
                    for sp in &target_spaces {
                        search
                            .delete_claims_by_doc_id(sp, &row.entry.doc_id)
                            .await?;
                    }
                }
                OutboxTableKind::VisualPages => {}
            }
            summary.deletes_applied += 1;
            Ok(())
        }
        OutboxOp::UpdatePrivacy => {
            let privacy = row.parse_staged_privacy().unwrap_or_else(|| {
                catalog
                    .get_document_by_id(&row.entry.doc_id)
                    .ok()
                    .flatten()
                    .map(|d| d.privacy)
                    // Fail closed to LocalOnly if privacy cannot be determined.
                    .unwrap_or(PrivacyLevel::LocalOnly)
            });
            let mut target_spaces: Vec<String> = known_spaces.to_vec();
            if let Some(sp) = row.entry.embedding_space_id.as_deref()
                && !sp.is_empty()
                && !target_spaces.iter().any(|s| s == sp)
            {
                target_spaces.push(sp.to_string());
            }
            search
                .update_privacy_for_doc(&row.entry.doc_id, privacy, &target_spaces)
                .await?;
            summary.privacy_updates_applied += 1;
            Ok(())
        }
        OutboxOp::Upsert => Ok(()),
    }
}

async fn flush_upsert_segment<S: SearchIndex + ?Sized>(
    catalog: &CatalogSqliteStore,
    search: &S,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
    segment: &mut PendingUpsertSegment,
    summary: &mut ReconcileSummary,
) -> KbResult<()> {
    let mut ack_ids: Vec<i64> = std::mem::take(&mut segment.stale_ack_ids);

    // 1. Flush unified FTS upserts (`chunks_fts_v2`)
    let fts_items = std::mem::take(&mut segment.fts_upserts);
    if !fts_items.is_empty() {
        let ids: Vec<i64> = fts_items.iter().map(|(id, _)| *id).collect();
        let docs: Vec<IndexChunkDoc> = fts_items.into_iter().map(|(_, d)| d).collect();
        match search.upsert_fts_chunks(&docs).await {
            Ok(n) => {
                summary.fts_upserted += n;
                ack_ids.extend(ids);
            }
            Err(err) => {
                let _ = catalog.increment_outbox_attempts(&ids);
                return Err(err);
            }
        }
    }

    // 2. Flush privacy-partitioned dense vector upserts (`chunks_vec__<space_id>`).
    // Group by `(doc_id, effective_privacy)` so:
    // - `local_only` docs strictly route to local Tier A/B (ZERO cloud egress!)
    // - Profile C2 (`voyage-context-3`) receives all chunks of a standard doc together!
    let vec_items = std::mem::take(&mut segment.vec_upserts);
    if !vec_items.is_empty() {
        type DocGroupKey = (String, String, bool); // (doc_id, rel_path, is_local_only)
        let mut grouped: BTreeMap<DocGroupKey, Vec<(i64, Option<String>, IndexChunkDoc)>> =
            BTreeMap::new();
        for (oid, expected_space, mut doc) in vec_items {
            let eff_priv = privacy_fence.effective_privacy(&doc.rel_path, doc.privacy);
            doc.privacy = eff_priv;
            grouped
                .entry((
                    doc.doc_id.clone(),
                    doc.rel_path.clone(),
                    eff_priv == PrivacyLevel::LocalOnly,
                ))
                .or_default()
                .push((oid, expected_space, doc));
        }

        let mut records_by_space: BTreeMap<String, Vec<IndexVectorRecord>> = BTreeMap::new();
        let mut migrated_deletes: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut vec_ack_ids: Vec<i64> = Vec::new();

        for ((_doc_id, rel_path, is_local_only), group) in grouped {
            let eff_priv = if is_local_only {
                PrivacyLevel::LocalOnly
            } else {
                PrivacyLevel::Standard
            };
            let group_outbox_ids: Vec<i64> = group.iter().map(|(id, _, _)| *id).collect();
            let texts: Vec<String> = group.iter().map(|(_, _, d)| d.body.clone()).collect();

            let routed = match router
                .embedder()
                .embed_texts(&texts, false, eff_priv, Some(&rel_path))
                .await
            {
                Ok(r) => r,
                Err(err) => {
                    let _ = catalog.increment_outbox_attempts(&group_outbox_ids);
                    return Err(err);
                }
            };

            if routed.vectors.len() != group.len() {
                let _ = catalog.increment_outbox_attempts(&group_outbox_ids);
                return Err(KbError::Internal(format!(
                    "embedder returned {} vectors for {} outbox chunks",
                    routed.vectors.len(),
                    group.len()
                )));
            }

            for ((oid, expected_space, chunk_doc), vector) in
                group.into_iter().zip(routed.vectors.into_iter())
            {
                if let Some(old_space) = expected_space
                    && !old_space.is_empty()
                    && old_space != routed.embedding_space_id
                {
                    migrated_deletes
                        .entry(old_space)
                        .or_default()
                        .push(chunk_doc.chunk_id.clone());
                }
                let rec = IndexVectorRecord::from_chunk_doc(
                    &chunk_doc,
                    routed.embedding_space_id.clone(),
                    vector,
                );
                records_by_space
                    .entry(routed.embedding_space_id.clone())
                    .or_default()
                    .push(rec);
                vec_ack_ids.push(oid);
            }
        }

        for (old_space, chunk_ids) in migrated_deletes {
            let _ = search.delete_vec_by_chunk_ids(&old_space, &chunk_ids).await;
        }

        for (space_id, records) in records_by_space {
            match search.upsert_vec_chunks(&space_id, &records).await {
                Ok(n) => {
                    summary.vec_upserted += n;
                }
                Err(err) => {
                    let _ = catalog.increment_outbox_attempts(&vec_ack_ids);
                    return Err(err);
                }
            }
        }
        ack_ids.extend(vec_ack_ids);
    }

    // 3. Flush structured claim vector upserts (`claims_vec__<space_id>`).
    let claim_items = std::mem::take(&mut segment.claim_upserts);
    if !claim_items.is_empty() {
        let mut by_priv: BTreeMap<(String, bool), Vec<(i64, StagedClaimPayload)>> = BTreeMap::new();
        for (oid, _space, mut claim) in claim_items {
            let eff_priv = privacy_fence.effective_privacy(&claim.rel_path, claim.privacy);
            claim.privacy = eff_priv;
            by_priv
                .entry((claim.rel_path.clone(), eff_priv == PrivacyLevel::LocalOnly))
                .or_default()
                .push((oid, claim));
        }

        let mut claim_records_by_space: BTreeMap<String, Vec<IndexClaimRecord>> = BTreeMap::new();
        let mut claim_ack_ids: Vec<i64> = Vec::new();

        for ((rel_path, is_local_only), group) in by_priv {
            let eff_priv = if is_local_only {
                PrivacyLevel::LocalOnly
            } else {
                PrivacyLevel::Standard
            };
            let group_ids: Vec<i64> = group.iter().map(|(id, _)| *id).collect();
            let texts: Vec<String> = group
                .iter()
                .map(|(_, c)| format!("{} {} {}", c.subject, c.predicate, c.object))
                .collect();
            let routed = match router
                .embedder()
                .embed_texts(&texts, false, eff_priv, Some(&rel_path))
                .await
            {
                Ok(r) => r,
                Err(err) => {
                    let _ = catalog.increment_outbox_attempts(&group_ids);
                    return Err(err);
                }
            };
            if routed.vectors.len() != group.len() {
                let _ = catalog.increment_outbox_attempts(&group_ids);
                return Err(KbError::Internal(format!(
                    "embedder returned {} vectors for {} claims",
                    routed.vectors.len(),
                    group.len()
                )));
            }
            for ((oid, c), vector) in group.into_iter().zip(routed.vectors.into_iter()) {
                claim_records_by_space
                    .entry(routed.embedding_space_id.clone())
                    .or_default()
                    .push(IndexClaimRecord {
                        claim_id: c.claim_id,
                        doc_id: c.doc_id,
                        rel_path: c.rel_path,
                        subject: c.subject,
                        predicate: c.predicate,
                        object: c.object,
                        evidence_span: c.evidence_span,
                        privacy: c.privacy,
                        status: c.status,
                        valid_from_epoch: c.valid_from_epoch,
                        valid_until_epoch: c.valid_until_epoch,
                        vector,
                    });
                claim_ack_ids.push(oid);
            }
        }

        for (space_id, records) in claim_records_by_space {
            match search.upsert_claims(&space_id, &records).await {
                Ok(n) => {
                    summary.claims_upserted += n;
                }
                Err(err) => {
                    let _ = catalog.increment_outbox_attempts(&claim_ack_ids);
                    return Err(err);
                }
            }
        }
        ack_ids.extend(claim_ack_ids);
    }

    segment.touched_docs.clear();

    if !ack_ids.is_empty() {
        summary.outbox_acked += catalog.ack_outbox_ids(&ack_ids)?;
    }

    Ok(())
}

// =============================================================================
// O(log E) ANN k-NN Synonymy Discovery During Idle Compaction / Reindex
// =============================================================================

/// Refresh `_synonymy` edges on [`LiveGraph`] via O(log E) LanceDB ANN k-NN lookup over
/// `claims_vec__<space>` (`k = 5`, cosine >= threshold), completely replacing v1's O(E²) scan.
///
/// Strictly excludes `local_only` and `proposed/` claims.
pub async fn run_ann_synonymy_refresh<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<usize> {
    let overrides = load_graph_overrides(&config.graph_overrides_path());
    let docs = catalog.list_all_documents()?;
    let mut claim_inputs: Vec<(String, String, kb_core::ClaimTriple)> = Vec::new();

    for doc in &docs {
        if doc.privacy == PrivacyLevel::LocalOnly
            || doc.status == DocStatus::Proposed
            || privacy_fence.is_local_only(&doc.rel_path)
            || !doc.rel_path.starts_with("wiki/claims/")
        {
            continue;
        }
        let abs = config.vault_root.join(&doc.rel_path);
        let Ok(raw) = std::fs::read_to_string(&abs) else {
            continue;
        };
        let (_, body) = kb_core::split_frontmatter(&raw);
        let parsed = parse_canonical_claims_markdown(
            &doc.rel_path,
            body,
            doc.valid_from_epoch,
            doc.valid_until_epoch,
        );
        let applied = apply_graph_overrides(parsed, &overrides, &doc.rel_path);
        for cl in applied {
            claim_inputs.push((doc.doc_id.clone(), doc.rel_path.clone(), cl));
        }
    }

    if claim_inputs.len() < 2 {
        graph.apply_doc_delta("_synonymy", Vec::new());
        return Ok(0);
    }

    let texts: Vec<String> = claim_inputs
        .iter()
        .map(|(_, _, c)| format!("{} {} {}", c.subject, c.predicate.as_str(), c.object))
        .collect();
    let routed = router
        .embedder()
        .embed_texts(&texts, false, PrivacyLevel::Standard, None)
        .await?;

    if routed.vectors.len() != claim_inputs.len() {
        return Ok(0);
    }

    let records: Vec<IndexClaimRecord> = claim_inputs
        .into_iter()
        .zip(routed.vectors.into_iter())
        .map(|((doc_id, rel_path, cl), vector)| IndexClaimRecord {
            claim_id: cl.claim_key,
            doc_id,
            rel_path,
            subject: cl.subject,
            predicate: cl.predicate.as_str().to_string(),
            object: cl.object,
            evidence_span: cl.evidence_span,
            privacy: PrivacyLevel::Standard,
            status: DocStatus::Active,
            valid_from_epoch: cl.valid_from_epoch,
            valid_until_epoch: cl.valid_until_epoch,
            vector,
        })
        .collect();

    let space_id = routed.embedding_space_id;
    let _ = search.upsert_claims(&space_id, &records).await?;

    let ann_cfg = AnnSynonymyConfig {
        k_neighbors: 5,
        min_cosine: config.storage.synonymy_cosine_threshold.clamp(0.75, 0.99),
        edge_weight: 0.70,
    };
    let syn_edges = discover_ann_synonymy_edges(search, &space_id, &records, ann_cfg).await?;
    let count = syn_edges.len();
    graph.apply_doc_delta("_synonymy", syn_edges);
    Ok(count)
}

/// Safe idle compaction helper enforcing `cleanup_older_than >= 600s` (NEVER `0s`).
pub async fn run_safe_lance_optimize<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    search: &S,
) -> KbResult<CompactionStats> {
    let retention = config.storage.effective_lance_compaction_retention_secs();
    search.optimize_safe(retention).await
}
