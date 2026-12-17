//! Embedded LanceDB Search Plane (`.kb/search.lance/`, `lancedb 0.41.0`).
//!
//! Architecture (ADR-003, §2.3B):
//! - Unified lexical table `chunks_fts_v2` with native columnar BM25F (`FtsIndexBuilder` on
//!   `title_headings_tags`, `ident_tokens`, `body`; queried via `CombinedFieldsQuery` with boosts
//!   `[3.0, 1.5, 1.0]`).
//! - Space-partitioned dense vector tables `chunks_vec__<space_id>` (`FixedSizeList<Float32, D>`)
//!   indexed via `IvfRqIndexBuilder` (`DistanceType::Cosine`, explicit `num_bits` `4` <500K /
//!   `1` >=500K via `StorageConfig::ivf_rq_bits_for_count`) and queried with `ApproxMode::Accurate`.
//! - Space-partitioned claim vector tables `claims_vec__<space_id>` powering O(log E) ANN k-NN
//!   synonymy discovery (`k=5`, cosine >= 0.88).
//! - Every write/delete/privacy-update batch calls `table.checkout_latest().await?`.
//! - `optimize_safe(retention_secs)` strictly clamps `retention_secs >= 600` (10 minutes, NEVER `0s`).
//! - **Guardrail #3 (STRICT):** ALL `arrow_array`, `arrow_schema`, and `lancedb` types remain
//!   100% private to this module; ZERO Arrow or LanceDB types appear in any `pub` signature.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int64Array, RecordBatch,
    RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures_util::TryStreamExt;
use kb_core::config::{is_valid_embedding_space_id, lance_vec_table_name};
use kb_core::taxonomy::normalize_taxonomy_slug;
use kb_core::{
    AuthorityTier, DocStatus, KbError, KbResult, MIN_LANCE_COMPACTION_RETENTION_SECS, PrivacyLevel,
    StorageConfig, TrustTier,
};
use lancedb::index::Index;
use lancedb::index::scalar::{CombinedFieldsQuery, FtsIndexBuilder, FtsQuery, FullTextSearchQuery};
use lancedb::index::vector::IvfRqIndexBuilder;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::{CompactionOptions, OptimizeAction, OptimizeOptions};
use lancedb::{ApproxMode, Connection, DistanceType, Table};
use tokio::sync::{Mutex, RwLock};

use crate::search_trait::{
    BoxFuture, ClaimNeighbor, CompactionStats, FtsHit, IndexChunkDoc, IndexClaimRecord,
    IndexVectorRecord, SearchFilter, SearchIndex, VecHit, passes_exact_post_filters,
};

/// Unified BM25F lexical table name inside `.kb/search.lance/`.
pub const FTS_TABLE_NAME: &str = "chunks_fts_v2";
/// Prefix for space-partitioned dense chunk vector tables (`chunks_vec__<space_id>`).
pub const VEC_TABLE_PREFIX: &str = "chunks_vec__";
/// Prefix for space-partitioned claim vector tables (`claims_vec__<space_id>`).
pub const CLAIMS_TABLE_PREFIX: &str = "claims_vec__";
/// Minimum row count required before training an IVF_RQ index (smaller tables use exact scan).
pub const IVF_RQ_MIN_ROWS: usize = 256;
/// Number of newly merged FTS rows before automatically running incremental `OptimizeAction::Index`
/// so bulk ingests never accumulate tens of thousands of unindexed linear-scanned FTS fragments.
pub const FTS_AUTO_INDEX_THRESHOLD: usize = 4_096;

const FTS_COLUMNS: [&str; 3] = ["title_headings_tags", "ident_tokens", "body"];
const FTS_BOOSTS: [f32; 3] = [3.0, 1.5, 1.0];

/// Embedded LanceDB implementation of [`SearchIndex`].
///
/// All LanceDB connections, table handles, and Arrow schemas are strictly private (Guardrail #3).
pub struct LanceSearchIndex {
    root_dir: PathBuf,
    db: Connection,
    tables: RwLock<HashMap<String, Table>>,
    ivf_bits_built: RwLock<HashMap<String, u32>>,
    unindexed_fts_rows: AtomicUsize,
    write_lock: Mutex<()>,
    storage_config: StorageConfig,
}

impl LanceSearchIndex {
    /// Open (or create) an embedded LanceDB search store at `dir` (typically `.kb/search.lance`).
    pub async fn open(dir: &Path, storage_config: StorageConfig) -> KbResult<Self> {
        std::fs::create_dir_all(dir)?;
        let uri = dir.to_string_lossy().to_string();
        let db = lancedb::connect(&uri)
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb connect `{uri}` failed: {e}")))?;

        Ok(Self {
            root_dir: dir.to_path_buf(),
            db,
            tables: RwLock::new(HashMap::new()),
            ivf_bits_built: RwLock::new(HashMap::new()),
            unindexed_fts_rows: AtomicUsize::new(0),
            write_lock: Mutex::new(()),
            storage_config,
        })
    }

    /// Open an embedded LanceDB search store with default [`StorageConfig`].
    pub async fn open_default(dir: &Path) -> KbResult<Self> {
        Self::open(dir, StorageConfig::default()).await
    }

    /// Path to the embedded LanceDB directory on disk.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Active [`StorageConfig`] governing IVF_RQ bit-width selection and retention floors.
    pub fn storage_config(&self) -> &StorageConfig {
        &self.storage_config
    }

    /// List all discovered `embedding_space_id` partitions currently present as `chunks_vec__*`.
    pub async fn list_vec_spaces(&self) -> KbResult<Vec<String>> {
        let names = self
            .db
            .table_names()
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb list tables failed: {e}")))?;
        let mut spaces: Vec<String> = names
            .into_iter()
            .filter_map(|n| n.strip_prefix(VEC_TABLE_PREFIX).map(str::to_string))
            .collect();
        spaces.sort();
        Ok(spaces)
    }

    async fn list_all_partition_spaces(&self) -> KbResult<Vec<String>> {
        let names = self
            .db
            .table_names()
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb list tables failed: {e}")))?;
        let mut spaces: HashSet<String> = HashSet::new();
        for name in names {
            if let Some(s) = name.strip_prefix(VEC_TABLE_PREFIX) {
                spaces.insert(s.to_string());
            } else if let Some(s) = name.strip_prefix(CLAIMS_TABLE_PREFIX) {
                spaces.insert(s.to_string());
            }
        }
        let mut sorted: Vec<String> = spaces.into_iter().collect();
        sorted.sort();
        Ok(sorted)
    }

    /// Ensure an `IVF_RQ` index exists on `chunks_vec__<space_id>` once the table reaches
    /// [`IVF_RQ_MIN_ROWS`]. Returns `Ok(true)` if an index was built/refreshed, `Ok(false)` if
    /// the table is missing or below the IVF training threshold (exact scan remains active).
    pub async fn ensure_ivf_rq_index(&self, space_id: &str) -> KbResult<bool> {
        let table_name = lance_vec_table_name(space_id)?;
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(false);
        };
        self.maybe_create_ivf_rq_index(&table, "vec_dense", true)
            .await
    }

    /// Ensure all 3 BM25F inverted indices exist on `chunks_fts_v2` and incrementally index any
    /// unindexed rows (`OptimizeAction::Index`), followed by `checkout_latest()`.
    pub async fn refresh_fts_index(&self) -> KbResult<bool> {
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? else {
            return Ok(false);
        };
        let created = ensure_fts_indices(&table).await?;
        if !created {
            let _ = table
                .optimize(OptimizeAction::Index(OptimizeOptions::merge(1024)))
                .await
                .map_err(|e| {
                    KbError::Storage(format!(
                        "lancedb FTS index optimize `{FTS_TABLE_NAME}` failed: {e}"
                    ))
                })?;
        }
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{FTS_TABLE_NAME}`: {e}"))
        })?;
        self.unindexed_fts_rows.store(0, Ordering::Release);
        Ok(true)
    }

    async fn open_existing_table(&self, name: &str) -> KbResult<Option<Table>> {
        if let Some(cached) = self.tables.read().await.get(name).cloned() {
            return Ok(Some(cached));
        }
        match self.db.open_table(name).execute().await {
            Ok(table) => {
                self.tables
                    .write()
                    .await
                    .insert(name.to_string(), table.clone());
                Ok(Some(table))
            }
            Err(lancedb::Error::TableNotFound { .. }) => Ok(None),
            Err(err) => Err(KbError::Storage(format!(
                "lancedb open_table `{name}` failed: {err}"
            ))),
        }
    }

    async fn ensure_fts_table(&self) -> KbResult<Table> {
        if let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? {
            return Ok(table);
        }
        let schema = fts_schema();
        let table = self
            .db
            .create_empty_table(FTS_TABLE_NAME, schema)
            .execute()
            .await
            .map_err(|e| {
                KbError::Storage(format!("lancedb create `{FTS_TABLE_NAME}` failed: {e}"))
            })?;

        // Do NOT create empty FTS indices on a 0-row table; `upsert_fts_chunks_impl` creates
        // them immediately after the first non-empty merge and incrementally refreshes them.
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{FTS_TABLE_NAME}`: {e}"))
        })?;
        self.tables
            .write()
            .await
            .insert(FTS_TABLE_NAME.to_string(), table.clone());
        Ok(table)
    }

    async fn ensure_vec_table(&self, space_id: &str, dim: usize) -> KbResult<Table> {
        if dim == 0 {
            return Err(KbError::BadRequest(
                "vector dimension must be greater than zero".into(),
            ));
        }
        let table_name = lance_vec_table_name(space_id)?;
        if let Some(table) = self.open_existing_table(&table_name).await? {
            verify_vector_column_dim(&table, "vec_dense", dim).await?;
            return Ok(table);
        }
        let schema = vec_schema(dim as i32);
        let table = self
            .db
            .create_empty_table(&table_name, schema)
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb create `{table_name}` failed: {e}")))?;
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{table_name}`: {e}"))
        })?;
        self.tables.write().await.insert(table_name, table.clone());
        Ok(table)
    }

    async fn ensure_claims_table(&self, space_id: &str, dim: usize) -> KbResult<Table> {
        if dim == 0 {
            return Err(KbError::BadRequest(
                "claim vector dimension must be greater than zero".into(),
            ));
        }
        let table_name = claims_vec_table_name(space_id)?;
        if let Some(table) = self.open_existing_table(&table_name).await? {
            verify_vector_column_dim(&table, "vec_claim", dim).await?;
            return Ok(table);
        }
        let schema = claims_schema(dim as i32);
        let table = self
            .db
            .create_empty_table(&table_name, schema)
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb create `{table_name}` failed: {e}")))?;
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{table_name}`: {e}"))
        })?;
        self.tables.write().await.insert(table_name, table.clone());
        Ok(table)
    }

    async fn maybe_create_ivf_rq_index(
        &self,
        table: &Table,
        vec_col: &str,
        force_replace: bool,
    ) -> KbResult<bool> {
        let row_count = table
            .count_rows(None)
            .await
            .map_err(|e| KbError::Storage(format!("lancedb count_rows failed: {e}")))?;
        if row_count < IVF_RQ_MIN_ROWS {
            return Ok(false);
        }

        let num_bits = self.storage_config.ivf_rq_bits_for_count(row_count);
        let cache_key = format!("{}::{vec_col}", table.name());

        if !force_replace {
            let indices = table
                .list_indices()
                .await
                .map_err(|e| KbError::Storage(format!("lancedb list_indices failed: {e}")))?;
            let has_index = indices
                .iter()
                .any(|idx| idx.columns.iter().any(|c| c == vec_col));
            if has_index {
                let recorded_bits = self.ivf_bits_built.read().await.get(&cache_key).copied();
                // Rebuild automatically if the table crossed `ivf_rq_large_threshold` (e.g. 4-bit -> 1-bit RaBitQ).
                if recorded_bits.is_none() || recorded_bits == Some(num_bits) {
                    self.ivf_bits_built
                        .write()
                        .await
                        .entry(cache_key)
                        .or_insert(num_bits);
                    return Ok(false);
                }
            }
        }

        let num_partitions = ((row_count as f64).sqrt().round() as u32).clamp(2, 512);
        let builder = IvfRqIndexBuilder::default()
            .distance_type(DistanceType::Cosine)
            .num_bits(num_bits)
            .num_partitions(num_partitions);

        table
            .create_index(&[vec_col], Index::IvfRq(builder))
            .replace(true)
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb create IvfRq index failed: {e}")))?;
        table
            .checkout_latest()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb checkout_latest after index: {e}")))?;
        self.ivf_bits_built
            .write()
            .await
            .insert(cache_key, num_bits);
        Ok(true)
    }

    async fn upsert_fts_chunks_impl(&self, chunks: &[IndexChunkDoc]) -> KbResult<usize> {
        if chunks.is_empty() {
            return Ok(0);
        }
        let deduped = dedup_last_by(chunks, |c| c.chunk_id.as_str());
        let _guard = self.write_lock.lock().await;
        let table = self.ensure_fts_table().await?;
        let batch = build_fts_batch(&deduped)?;
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);

        let mut merge = table.merge_insert(&["chunk_id"]);
        merge
            .when_matched_update_all(None)
            .when_not_matched_insert_all();
        merge.execute(Box::new(reader)).await.map_err(|e| {
            KbError::Storage(format!("lancedb merge_insert `{FTS_TABLE_NAME}`: {e}"))
        })?;

        let created = ensure_fts_indices(&table).await?;
        if created {
            self.unindexed_fts_rows.store(0, Ordering::Release);
        } else {
            let pending = self
                .unindexed_fts_rows
                .fetch_add(deduped.len(), Ordering::AcqRel)
                + deduped.len();
            if pending >= FTS_AUTO_INDEX_THRESHOLD {
                let _ = table
                    .optimize(OptimizeAction::Index(Default::default()))
                    .await
                    .map_err(|e| {
                        KbError::Storage(format!(
                            "lancedb incremental FTS index optimize `{FTS_TABLE_NAME}` failed: {e}"
                        ))
                    })?;
                self.unindexed_fts_rows.store(0, Ordering::Release);
            }
        }
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{FTS_TABLE_NAME}`: {e}"))
        })?;
        Ok(deduped.len())
    }

    async fn delete_fts_by_chunk_ids_impl(&self, chunk_ids: &[String]) -> KbResult<()> {
        if chunk_ids.is_empty() {
            return Ok(());
        }
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? else {
            return Ok(());
        };
        for batch in chunk_ids.chunks(500) {
            let pred = format!("chunk_id IN ({})", sql_in_list(batch));
            table
                .delete(&pred)
                .await
                .map_err(|e| KbError::Storage(format!("lancedb delete `{FTS_TABLE_NAME}`: {e}")))?;
        }
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{FTS_TABLE_NAME}`: {e}"))
        })?;
        Ok(())
    }

    async fn delete_fts_by_doc_id_impl(&self, doc_id: &str) -> KbResult<()> {
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? else {
            return Ok(());
        };
        let pred = format!("doc_id = {}", sql_escape_str(doc_id));
        table.delete(&pred).await.map_err(|e| {
            KbError::Storage(format!("lancedb delete doc `{doc_id}` from FTS: {e}"))
        })?;
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{FTS_TABLE_NAME}`: {e}"))
        })?;
        Ok(())
    }

    async fn upsert_vec_chunks_impl(
        &self,
        space_id: &str,
        records: &[IndexVectorRecord],
    ) -> KbResult<usize> {
        if records.is_empty() {
            return Ok(0);
        }
        let _ = lance_vec_table_name(space_id)?;
        let deduped = dedup_last_by(records, |r| r.chunk_id.as_str());
        let dim = deduped[0].vector.len();
        if dim == 0 {
            return Err(KbError::BadRequest(
                "cannot upsert empty vector into LanceDB".into(),
            ));
        }
        for rec in &deduped {
            if rec.vector.len() != dim {
                return Err(KbError::BadRequest(format!(
                    "inconsistent vector dimensions in space `{space_id}`: expected {dim}, got {}",
                    rec.vector.len()
                )));
            }
            if !rec.embedding_space_id.is_empty() && rec.embedding_space_id != space_id {
                return Err(KbError::BadRequest(format!(
                    "vector record space `{}` does not match target space `{space_id}`",
                    rec.embedding_space_id
                )));
            }
        }

        let _guard = self.write_lock.lock().await;
        let table = self.ensure_vec_table(space_id, dim).await?;
        let batch = build_vec_batch(space_id, dim as i32, &deduped)?;
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);

        let mut merge = table.merge_insert(&["chunk_id"]);
        merge
            .when_matched_update_all(None)
            .when_not_matched_insert_all();
        merge.execute(Box::new(reader)).await.map_err(|e| {
            KbError::Storage(format!(
                "lancedb merge_insert `chunks_vec__{space_id}` failed: {e}"
            ))
        })?;

        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest vec `{space_id}`: {e}"))
        })?;

        let _ = self
            .maybe_create_ivf_rq_index(&table, "vec_dense", false)
            .await?;
        Ok(deduped.len())
    }

    async fn delete_vec_by_chunk_ids_impl(
        &self,
        space_id: &str,
        chunk_ids: &[String],
    ) -> KbResult<()> {
        if chunk_ids.is_empty() {
            return Ok(());
        }
        let table_name = lance_vec_table_name(space_id)?;
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(());
        };
        for batch in chunk_ids.chunks(500) {
            let pred = format!("chunk_id IN ({})", sql_in_list(batch));
            table
                .delete(&pred)
                .await
                .map_err(|e| KbError::Storage(format!("lancedb delete `{table_name}`: {e}")))?;
        }
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{table_name}`: {e}"))
        })?;
        Ok(())
    }

    async fn delete_vec_by_doc_id_impl(&self, space_id: &str, doc_id: &str) -> KbResult<()> {
        let table_name = lance_vec_table_name(space_id)?;
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(());
        };
        let pred = format!("doc_id = {}", sql_escape_str(doc_id));
        table.delete(&pred).await.map_err(|e| {
            KbError::Storage(format!(
                "lancedb delete doc `{doc_id}` from `{table_name}`: {e}"
            ))
        })?;
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{table_name}`: {e}"))
        })?;
        Ok(())
    }

    async fn update_privacy_for_doc_impl(
        &self,
        doc_id: &str,
        privacy: PrivacyLevel,
        spaces: &[String],
    ) -> KbResult<()> {
        let _guard = self.write_lock.lock().await;
        let pred = format!("doc_id = {}", sql_escape_str(doc_id));
        let privacy_expr = sql_escape_str(privacy.as_str());

        if let Some(fts_table) = self.open_existing_table(FTS_TABLE_NAME).await? {
            fts_table
                .update()
                .only_if(pred.clone())
                .column("privacy", privacy_expr.clone())
                .execute()
                .await
                .map_err(|e| KbError::Storage(format!("lancedb update_privacy FTS: {e}")))?;
            fts_table
                .checkout_latest()
                .await
                .map_err(|e| KbError::Storage(format!("lancedb checkout_latest FTS: {e}")))?;
        }

        let target_spaces: Vec<String> = if spaces.is_empty() {
            self.list_all_partition_spaces().await?
        } else {
            spaces.to_vec()
        };

        for space in &target_spaces {
            if let Ok(vec_name) = lance_vec_table_name(space)
                && let Some(vec_table) = self.open_existing_table(&vec_name).await?
            {
                vec_table
                    .update()
                    .only_if(pred.clone())
                    .column("privacy", privacy_expr.clone())
                    .execute()
                    .await
                    .map_err(|e| {
                        KbError::Storage(format!("lancedb update_privacy `{vec_name}`: {e}"))
                    })?;
                vec_table.checkout_latest().await.map_err(|e| {
                    KbError::Storage(format!("lancedb checkout_latest `{vec_name}`: {e}"))
                })?;
            }
            if let Ok(claims_name) = claims_vec_table_name(space)
                && let Some(claims_table) = self.open_existing_table(&claims_name).await?
            {
                claims_table
                    .update()
                    .only_if(pred.clone())
                    .column("privacy", privacy_expr.clone())
                    .execute()
                    .await
                    .map_err(|e| {
                        KbError::Storage(format!("lancedb update_privacy `{claims_name}`: {e}"))
                    })?;
                claims_table.checkout_latest().await.map_err(|e| {
                    KbError::Storage(format!("lancedb checkout_latest `{claims_name}`: {e}"))
                })?;
            }
        }
        Ok(())
    }

    async fn search_fts_impl(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<FtsHit>> {
        filter.validate()?;
        let trimmed = query.trim();
        if limit == 0 || trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? else {
            return Ok(Vec::new());
        };

        let cfq = CombinedFieldsQuery::try_new(
            trimmed.to_string(),
            FTS_COLUMNS.iter().map(|s| (*s).to_string()).collect(),
        )
        .map_err(|e| KbError::Storage(format!("lancedb CombinedFieldsQuery init: {e}")))?
        .try_with_boosts(FTS_BOOSTS.to_vec())
        .map_err(|e| KbError::Storage(format!("lancedb CombinedFieldsQuery boosts: {e}")))?;

        let fts_query = FullTextSearchQuery::new_query(FtsQuery::CombinedFields(cfq));
        let fetch_limit = if filter.needs_post_filter_oversampling() {
            limit.saturating_mul(4).max(64)
        } else {
            limit
        };

        let mut q = table
            .query()
            .full_text_search(fts_query)
            .select(Select::Columns(
                [
                    "chunk_id",
                    "doc_id",
                    "rel_path",
                    "section_id",
                    "chunk_hash",
                    "privacy",
                    "status",
                    "trust_tier",
                    "doc_type",
                    "authority_tier",
                    "domain",
                    "scope",
                    "library",
                    "version_range",
                    "is_pinned_callout",
                ]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            ))
            .limit(fetch_limit);

        if let Some(sql) = build_sql_filter(filter)? {
            q = q.only_if(sql);
        }

        let batches: Vec<RecordBatch> = q
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb FTS execute failed: {e}")))?
            .try_collect()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb FTS stream failed: {e}")))?;

        let mut hits = Vec::new();
        for batch in &batches {
            decode_fts_batch(batch, filter, &mut hits)?;
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    async fn search_vec_impl(
        &self,
        space_id: &str,
        query_vec: &[f32],
        filter: &SearchFilter,
        limit: usize,
        include_vectors: bool,
    ) -> KbResult<Vec<VecHit>> {
        filter.validate()?;
        let table_name = lance_vec_table_name(space_id)?;
        if limit == 0 || query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(Vec::new());
        };

        let fetch_limit = if filter.needs_post_filter_oversampling() {
            limit.saturating_mul(4).max(64)
        } else {
            limit
        };

        let mut cols = vec![
            "chunk_id",
            "doc_id",
            "rel_path",
            "embedding_space_id",
            "privacy",
            "status",
            "trust_tier",
            "doc_type",
            "authority_tier",
            "domain",
            "scope",
            "library",
            "version_range",
        ];
        if include_vectors {
            cols.push("vec_dense");
        }

        let mut q = table
            .query()
            .nearest_to(query_vec)
            .map_err(|e| KbError::Storage(format!("lancedb nearest_to `{table_name}`: {e}")))?
            .column("vec_dense")
            .distance_type(DistanceType::Cosine)
            .approx_mode(ApproxMode::Accurate)
            .refine_factor(4)
            .select(Select::Columns(
                cols.into_iter().map(str::to_string).collect(),
            ))
            .limit(fetch_limit);

        if let Some(sql) = build_sql_filter(filter)? {
            q = q.only_if(sql);
        }

        let batches: Vec<RecordBatch> = q
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb vec execute `{table_name}`: {e}")))?
            .try_collect()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb vec stream `{table_name}`: {e}")))?;

        let mut hits = Vec::new();
        for batch in &batches {
            decode_vec_batch(batch, filter, include_vectors, &mut hits)?;
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    async fn fetch_fts_bodies_impl(
        &self,
        chunk_ids: &[String],
    ) -> KbResult<HashMap<String, String>> {
        if chunk_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let Some(table) = self.open_existing_table(FTS_TABLE_NAME).await? else {
            return Ok(HashMap::new());
        };

        let mut out = HashMap::with_capacity(chunk_ids.len());
        for group in chunk_ids.chunks(500) {
            let pred = format!("chunk_id IN ({})", sql_in_list(group));
            let batches: Vec<RecordBatch> = table
                .query()
                .only_if(pred)
                .select(Select::Columns(vec![
                    "chunk_id".to_string(),
                    "body".to_string(),
                ]))
                .execute()
                .await
                .map_err(|e| {
                    KbError::Storage(format!("lancedb fetch_fts_bodies `{FTS_TABLE_NAME}`: {e}"))
                })?
                .try_collect()
                .await
                .map_err(|e| {
                    KbError::Storage(format!(
                        "lancedb fetch_fts_bodies stream `{FTS_TABLE_NAME}`: {e}"
                    ))
                })?;

            for batch in &batches {
                let ids = required_str_col(batch, "chunk_id")?;
                let bodies = required_str_col(batch, "body")?;
                for row in 0..batch.num_rows() {
                    if !ids.is_null(row) && !bodies.is_null(row) {
                        out.insert(ids.value(row).to_string(), bodies.value(row).to_string());
                    }
                }
            }
        }
        Ok(out)
    }

    async fn fetch_vectors_impl(
        &self,
        space_id: &str,
        chunk_ids: &[String],
    ) -> KbResult<HashMap<String, Vec<f32>>> {
        if chunk_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let table_name = lance_vec_table_name(space_id)?;
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(HashMap::new());
        };

        let mut out = HashMap::with_capacity(chunk_ids.len());
        for group in chunk_ids.chunks(500) {
            let pred = format!("chunk_id IN ({})", sql_in_list(group));
            let batches: Vec<RecordBatch> = table
                .query()
                .only_if(pred)
                .select(Select::Columns(vec![
                    "chunk_id".to_string(),
                    "vec_dense".to_string(),
                ]))
                .execute()
                .await
                .map_err(|e| {
                    KbError::Storage(format!("lancedb fetch_vectors `{table_name}`: {e}"))
                })?
                .try_collect()
                .await
                .map_err(|e| {
                    KbError::Storage(format!("lancedb fetch_vectors stream `{table_name}`: {e}"))
                })?;

            for batch in &batches {
                let ids = required_str_col(batch, "chunk_id")?;
                let vecs = required_fsl_col(batch, "vec_dense")?;
                for row in 0..batch.num_rows() {
                    if let Some(vec) = extract_f32_row(vecs, row) {
                        out.insert(ids.value(row).to_string(), vec);
                    }
                }
            }
        }
        Ok(out)
    }

    async fn upsert_claims_impl(
        &self,
        space_id: &str,
        claims: &[IndexClaimRecord],
    ) -> KbResult<usize> {
        if claims.is_empty() {
            return Ok(0);
        }
        let _ = claims_vec_table_name(space_id)?;
        let deduped = dedup_last_by(claims, |c| c.claim_id.as_str());
        let dim = deduped[0].vector.len();
        if dim == 0 {
            return Err(KbError::BadRequest(
                "cannot upsert empty claim vector into LanceDB".into(),
            ));
        }
        for rec in &deduped {
            if rec.vector.len() != dim {
                return Err(KbError::BadRequest(format!(
                    "inconsistent claim vector dimensions in space `{space_id}`: expected {dim}, got {}",
                    rec.vector.len()
                )));
            }
        }

        let _guard = self.write_lock.lock().await;
        let table = self.ensure_claims_table(space_id, dim).await?;
        let batch = build_claims_batch(dim as i32, &deduped)?;
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);

        let mut merge = table.merge_insert(&["claim_id"]);
        merge
            .when_matched_update_all(None)
            .when_not_matched_insert_all();
        merge.execute(Box::new(reader)).await.map_err(|e| {
            KbError::Storage(format!(
                "lancedb merge_insert `claims_vec__{space_id}` failed: {e}"
            ))
        })?;

        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest claims `{space_id}`: {e}"))
        })?;
        let _ = self
            .maybe_create_ivf_rq_index(&table, "vec_claim", false)
            .await?;
        Ok(deduped.len())
    }

    async fn delete_claims_by_doc_id_impl(&self, space_id: &str, doc_id: &str) -> KbResult<()> {
        let table_name = claims_vec_table_name(space_id)?;
        let _guard = self.write_lock.lock().await;
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(());
        };
        let pred = format!("doc_id = {}", sql_escape_str(doc_id));
        table.delete(&pred).await.map_err(|e| {
            KbError::Storage(format!(
                "lancedb delete doc `{doc_id}` from `{table_name}`: {e}"
            ))
        })?;
        table.checkout_latest().await.map_err(|e| {
            KbError::Storage(format!("lancedb checkout_latest `{table_name}`: {e}"))
        })?;
        Ok(())
    }

    async fn search_claim_neighbors_impl(
        &self,
        space_id: &str,
        query_vec: &[f32],
        k: usize,
        min_cosine: f32,
    ) -> KbResult<Vec<ClaimNeighbor>> {
        let table_name = claims_vec_table_name(space_id)?;
        if k == 0 || query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let Some(table) = self.open_existing_table(&table_name).await? else {
            return Ok(Vec::new());
        };

        let batches: Vec<RecordBatch> = table
            .query()
            .nearest_to(query_vec)
            .map_err(|e| {
                KbError::Storage(format!("lancedb claims nearest_to `{table_name}`: {e}"))
            })?
            .column("vec_claim")
            .distance_type(DistanceType::Cosine)
            .approx_mode(ApproxMode::Accurate)
            .refine_factor(4)
            .only_if("privacy != 'local_only' AND status != 'proposed'")
            .select(Select::Columns(
                [
                    "claim_id",
                    "doc_id",
                    "rel_path",
                    "subject",
                    "predicate",
                    "object",
                    "evidence_span",
                    "privacy",
                    "status",
                ]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            ))
            .limit(k)
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb claims query `{table_name}`: {e}")))?
            .try_collect()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb claims stream `{table_name}`: {e}")))?;

        let mut neighbors = Vec::new();
        for batch in &batches {
            let claim_ids = required_str_col(batch, "claim_id")?;
            let doc_ids = required_str_col(batch, "doc_id")?;
            let rel_paths = required_str_col(batch, "rel_path")?;
            let subjects = required_str_col(batch, "subject")?;
            let predicates = required_str_col(batch, "predicate")?;
            let objects = required_str_col(batch, "object")?;
            let evidence = required_str_col(batch, "evidence_span")?;
            let privacies = required_str_col(batch, "privacy")?;
            let statuses = required_str_col(batch, "status")?;
            let dists = required_f32_col(batch, "_distance")?;

            for row in 0..batch.num_rows() {
                let distance = dists.value(row);
                let cosine = (1.0 - distance).clamp(-1.0, 1.0);
                if cosine < min_cosine {
                    continue;
                }
                neighbors.push(ClaimNeighbor {
                    claim_id: claim_ids.value(row).to_string(),
                    doc_id: doc_ids.value(row).to_string(),
                    rel_path: rel_paths.value(row).to_string(),
                    subject: subjects.value(row).to_string(),
                    predicate: predicates.value(row).to_string(),
                    object: objects.value(row).to_string(),
                    evidence_span: (!evidence.is_null(row))
                        .then(|| evidence.value(row).to_string()),
                    cosine,
                    privacy: PrivacyLevel::parse(privacies.value(row)),
                    status: DocStatus::parse(statuses.value(row)),
                });
            }
        }

        neighbors.sort_by(|a, b| {
            b.cosine
                .partial_cmp(&a.cosine)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.claim_id.cmp(&b.claim_id))
        });
        neighbors.truncate(k);
        Ok(neighbors)
    }

    async fn checkout_latest_impl(&self) -> KbResult<()> {
        let cached: Vec<Table> = self.tables.read().await.values().cloned().collect();
        for table in cached {
            table
                .checkout_latest()
                .await
                .map_err(|e| KbError::Storage(format!("lancedb checkout_latest: {e}")))?;
        }
        Ok(())
    }

    async fn optimize_safe_impl(&self, retention_secs: u64) -> KbResult<CompactionStats> {
        let safe_secs = retention_secs.max(MIN_LANCE_COMPACTION_RETENTION_SECS);
        let _guard = self.write_lock.lock().await;

        let table_names = self
            .db
            .table_names()
            .execute()
            .await
            .map_err(|e| KbError::Storage(format!("lancedb list tables for optimize: {e}")))?;

        let mut stats = CompactionStats {
            effective_retention_secs: safe_secs,
            ..Default::default()
        };

        for name in table_names {
            let Some(table) = self.open_existing_table(&name).await? else {
                continue;
            };

            if name == FTS_TABLE_NAME {
                let _ = ensure_fts_indices(&table).await?;
            } else if name.starts_with(VEC_TABLE_PREFIX) {
                let _ = self
                    .maybe_create_ivf_rq_index(&table, "vec_dense", false)
                    .await?;
            } else if name.starts_with(CLAIMS_TABLE_PREFIX) {
                let _ = self
                    .maybe_create_ivf_rq_index(&table, "vec_claim", false)
                    .await?;
            }

            let compact_res = table
                .optimize(OptimizeAction::Compact {
                    options: CompactionOptions::default(),
                    remap_options: None,
                })
                .await
                .map_err(|e| KbError::Storage(format!("lancedb compact `{name}` failed: {e}")))?;
            if let Some(c) = compact_res.compaction {
                stats.fragments_removed += c.fragments_removed;
                stats.fragments_added += c.fragments_added;
                stats.files_removed += c.files_removed;
            }

            let _ = table
                .optimize(OptimizeAction::Index(OptimizeOptions::merge(1024)))
                .await
                .map_err(|e| {
                    KbError::Storage(format!("lancedb index optimize `{name}` failed: {e}"))
                })?;
            if name == FTS_TABLE_NAME {
                self.unindexed_fts_rows.store(0, Ordering::Release);
            }

            let prune_res = table
                .optimize(OptimizeAction::Prune {
                    older_than: Some(chrono::Duration::seconds(safe_secs as i64)),
                    delete_unverified: Some(false),
                    error_if_tagged_old_versions: Some(false),
                })
                .await
                .map_err(|e| KbError::Storage(format!("lancedb prune `{name}` failed: {e}")))?;
            if let Some(p) = prune_res.prune {
                stats.bytes_removed = stats.bytes_removed.saturating_add(p.bytes_removed);
                stats.files_removed = stats.files_removed.saturating_add(
                    (p.data_files_removed
                        + p.transaction_files_removed
                        + p.index_files_removed
                        + p.deletion_files_removed) as usize,
                );
            }

            table
                .checkout_latest()
                .await
                .map_err(|e| KbError::Storage(format!("lancedb checkout_latest `{name}`: {e}")))?;
            stats.tables_optimized += 1;
        }

        Ok(stats)
    }
}

impl SearchIndex for LanceSearchIndex {
    fn upsert_fts_chunks<'a>(
        &'a self,
        chunks: &'a [IndexChunkDoc],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(self.upsert_fts_chunks_impl(chunks))
    }

    fn delete_fts_by_chunk_ids<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.delete_fts_by_chunk_ids_impl(chunk_ids))
    }

    fn delete_fts_by_doc_id<'a>(&'a self, doc_id: &'a str) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.delete_fts_by_doc_id_impl(doc_id))
    }

    fn upsert_vec_chunks<'a>(
        &'a self,
        space_id: &'a str,
        records: &'a [IndexVectorRecord],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(self.upsert_vec_chunks_impl(space_id, records))
    }

    fn delete_vec_by_chunk_ids<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.delete_vec_by_chunk_ids_impl(space_id, chunk_ids))
    }

    fn delete_vec_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.delete_vec_by_doc_id_impl(space_id, doc_id))
    }

    fn update_privacy_for_doc<'a>(
        &'a self,
        doc_id: &'a str,
        privacy: PrivacyLevel,
        spaces: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.update_privacy_for_doc_impl(doc_id, privacy, spaces))
    }

    fn search_fts<'a>(
        &'a self,
        query: &'a str,
        filter: &'a SearchFilter,
        limit: usize,
    ) -> BoxFuture<'a, KbResult<Vec<FtsHit>>> {
        Box::pin(self.search_fts_impl(query, filter, limit))
    }

    fn search_vec<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        filter: &'a SearchFilter,
        limit: usize,
        include_vectors: bool,
    ) -> BoxFuture<'a, KbResult<Vec<VecHit>>> {
        Box::pin(self.search_vec_impl(space_id, query_vec, filter, limit, include_vectors))
    }

    fn list_vec_spaces<'a>(&'a self) -> BoxFuture<'a, KbResult<Vec<String>>> {
        Box::pin(self.list_vec_spaces())
    }

    fn fetch_fts_bodies<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, String>>> {
        Box::pin(self.fetch_fts_bodies_impl(chunk_ids))
    }

    fn fetch_vectors<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, Vec<f32>>>> {
        Box::pin(self.fetch_vectors_impl(space_id, chunk_ids))
    }

    fn upsert_claims<'a>(
        &'a self,
        space_id: &'a str,
        claims: &'a [IndexClaimRecord],
    ) -> BoxFuture<'a, KbResult<usize>> {
        Box::pin(self.upsert_claims_impl(space_id, claims))
    }

    fn delete_claims_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.delete_claims_by_doc_id_impl(space_id, doc_id))
    }

    fn search_claim_neighbors<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        k: usize,
        min_cosine: f32,
    ) -> BoxFuture<'a, KbResult<Vec<ClaimNeighbor>>> {
        Box::pin(self.search_claim_neighbors_impl(space_id, query_vec, k, min_cosine))
    }

    fn checkout_latest<'a>(&'a self) -> BoxFuture<'a, KbResult<()>> {
        Box::pin(self.checkout_latest_impl())
    }

    fn optimize_safe<'a>(
        &'a self,
        retention_secs: u64,
    ) -> BoxFuture<'a, KbResult<CompactionStats>> {
        Box::pin(self.optimize_safe_impl(retention_secs))
    }
}

/// Validate and format the space-partitioned LanceDB claim vector table name (`claims_vec__<space>`).
pub fn claims_vec_table_name(embedding_space_id: &str) -> KbResult<String> {
    let id = embedding_space_id.trim();
    if !is_valid_embedding_space_id(id) {
        return Err(KbError::BadRequest(format!(
            "invalid embedding_space_id `{embedding_space_id}`: must match `^[a-z0-9][a-z0-9_]{{0,63}}$`"
        )));
    }
    Ok(format!("{CLAIMS_TABLE_PREFIX}{id}"))
}

// ---------------------------------------------------------------------------
// Private Arrow Schema Builders, Batch Encoders/Decoders & SQL Filter Helpers
// (Zero Arrow/LanceDB types cross the module boundary — Guardrail #3)
// ---------------------------------------------------------------------------

async fn ensure_fts_indices(table: &Table) -> KbResult<bool> {
    let existing = table
        .list_indices()
        .await
        .map_err(|e| KbError::Storage(format!("lancedb list_indices FTS: {e}")))?;
    let indexed_cols: HashSet<String> = existing
        .into_iter()
        .flat_map(|cfg| cfg.columns.into_iter())
        .collect();

    let mut created_any = false;
    for col in FTS_COLUMNS {
        if !indexed_cols.contains(col) {
            table
                .create_index(&[col], Index::FTS(FtsIndexBuilder::default()))
                .replace(true)
                .execute()
                .await
                .map_err(|e| {
                    KbError::Storage(format!("lancedb create FTS index on `{col}` failed: {e}"))
                })?;
            created_any = true;
        }
    }
    Ok(created_any)
}

async fn verify_vector_column_dim(table: &Table, col: &str, expected_dim: usize) -> KbResult<()> {
    let schema = table
        .schema()
        .await
        .map_err(|e| KbError::Storage(format!("lancedb schema fetch failed: {e}")))?;
    let field = schema
        .field_with_name(col)
        .map_err(|e| KbError::Storage(format!("missing vector column `{col}`: {e}")))?;
    if let DataType::FixedSizeList(_, actual_dim) = field.data_type()
        && *actual_dim as usize != expected_dim
    {
        return Err(KbError::BadRequest(format!(
            "vector column `{col}` dimension mismatch: table has {actual_dim}, caller supplied {expected_dim}"
        )));
    }
    Ok(())
}

fn fts_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("chunk_id", DataType::Utf8, false),
        Field::new("doc_id", DataType::Utf8, false),
        Field::new("rel_path", DataType::Utf8, false),
        Field::new("section_id", DataType::Utf8, false),
        Field::new("chunk_hash", DataType::Utf8, false),
        Field::new("title_headings_tags", DataType::Utf8, false),
        Field::new("ident_tokens", DataType::Utf8, false),
        Field::new("body", DataType::Utf8, false),
        Field::new("privacy", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("trust_tier", DataType::Utf8, false),
        Field::new("doc_type", DataType::Utf8, false),
        Field::new("authority_tier", DataType::Utf8, false),
        Field::new("domain", DataType::Utf8, true),
        Field::new("scope", DataType::Utf8, true),
        Field::new("library", DataType::Utf8, true),
        Field::new("version_range", DataType::Utf8, true),
        Field::new("version_min_num", DataType::Int64, true),
        Field::new("version_max_num", DataType::Int64, true),
        Field::new("valid_from_epoch", DataType::Int64, true),
        Field::new("valid_until_epoch", DataType::Int64, true),
        Field::new("is_pinned_callout", DataType::Boolean, false),
    ]))
}

fn vec_schema(dim: i32) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("chunk_id", DataType::Utf8, false),
        Field::new("doc_id", DataType::Utf8, false),
        Field::new("rel_path", DataType::Utf8, false),
        Field::new("embedding_space_id", DataType::Utf8, false),
        Field::new("privacy", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("trust_tier", DataType::Utf8, false),
        Field::new("doc_type", DataType::Utf8, false),
        Field::new("authority_tier", DataType::Utf8, false),
        Field::new("domain", DataType::Utf8, true),
        Field::new("scope", DataType::Utf8, true),
        Field::new("library", DataType::Utf8, true),
        Field::new("version_range", DataType::Utf8, true),
        Field::new("version_min_num", DataType::Int64, true),
        Field::new("version_max_num", DataType::Int64, true),
        Field::new("valid_from_epoch", DataType::Int64, true),
        Field::new("valid_until_epoch", DataType::Int64, true),
        Field::new(
            "vec_dense",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]))
}

fn claims_schema(dim: i32) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("claim_id", DataType::Utf8, false),
        Field::new("doc_id", DataType::Utf8, false),
        Field::new("rel_path", DataType::Utf8, false),
        Field::new("subject", DataType::Utf8, false),
        Field::new("predicate", DataType::Utf8, false),
        Field::new("object", DataType::Utf8, false),
        Field::new("evidence_span", DataType::Utf8, true),
        Field::new("privacy", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("valid_from_epoch", DataType::Int64, true),
        Field::new("valid_until_epoch", DataType::Int64, true),
        Field::new(
            "vec_claim",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]))
}

fn build_fts_batch(chunks: &[&IndexChunkDoc]) -> KbResult<RecordBatch> {
    let schema = fts_schema();
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.chunk_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.doc_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.rel_path.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.section_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.chunk_hash.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.title_headings_tags.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.ident_tokens.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.body.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.privacy.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.status.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.trust_tier.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.doc_type.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            chunks.iter().map(|c| c.authority_tier.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            chunks.iter().map(|c| c.domain.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            chunks.iter().map(|c| c.scope.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            chunks.iter().map(|c| c.library.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            chunks.iter().map(|c| c.version_range.as_deref()),
        )),
        Arc::new(Int64Array::from_iter(
            chunks.iter().map(|c| c.version_min_num),
        )),
        Arc::new(Int64Array::from_iter(
            chunks.iter().map(|c| c.version_max_num),
        )),
        Arc::new(Int64Array::from_iter(
            chunks.iter().map(|c| c.valid_from_epoch),
        )),
        Arc::new(Int64Array::from_iter(
            chunks.iter().map(|c| c.valid_until_epoch),
        )),
        Arc::new(BooleanArray::from_iter(
            chunks.iter().map(|c| Some(c.is_pinned_callout)),
        )),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| KbError::Storage(format!("arrow FTS RecordBatch error: {e}")))
}

fn build_vec_batch(
    space_id: &str,
    dim: i32,
    records: &[&IndexVectorRecord],
) -> KbResult<RecordBatch> {
    let schema = vec_schema(dim);
    let vec_arr = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        records
            .iter()
            .map(|r| Some(r.vector.iter().copied().map(Some).collect::<Vec<_>>())),
        dim,
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.chunk_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.doc_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.rel_path.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|_| space_id),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.privacy.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.status.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.trust_tier.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.doc_type.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.authority_tier.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.domain.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.scope.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.library.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.version_range.as_deref()),
        )),
        Arc::new(Int64Array::from_iter(
            records.iter().map(|r| r.version_min_num),
        )),
        Arc::new(Int64Array::from_iter(
            records.iter().map(|r| r.version_max_num),
        )),
        Arc::new(Int64Array::from_iter(
            records.iter().map(|r| r.valid_from_epoch),
        )),
        Arc::new(Int64Array::from_iter(
            records.iter().map(|r| r.valid_until_epoch),
        )),
        Arc::new(vec_arr),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| KbError::Storage(format!("arrow vec RecordBatch error: {e}")))
}

fn build_claims_batch(dim: i32, claims: &[&IndexClaimRecord]) -> KbResult<RecordBatch> {
    let schema = claims_schema(dim);
    let vec_arr = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        claims
            .iter()
            .map(|c| Some(c.vector.iter().copied().map(Some).collect::<Vec<_>>())),
        dim,
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.claim_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.doc_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.rel_path.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.subject.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.predicate.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.object.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            claims.iter().map(|c| c.evidence_span.as_deref()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.privacy.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            claims.iter().map(|c| c.status.as_str()),
        )),
        Arc::new(Int64Array::from_iter(
            claims.iter().map(|c| c.valid_from_epoch),
        )),
        Arc::new(Int64Array::from_iter(
            claims.iter().map(|c| c.valid_until_epoch),
        )),
        Arc::new(vec_arr),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| KbError::Storage(format!("arrow claims RecordBatch error: {e}")))
}

fn decode_fts_batch(
    batch: &RecordBatch,
    filter: &SearchFilter,
    out: &mut Vec<FtsHit>,
) -> KbResult<()> {
    let chunk_ids = required_str_col(batch, "chunk_id")?;
    let doc_ids = required_str_col(batch, "doc_id")?;
    let rel_paths = required_str_col(batch, "rel_path")?;
    let section_ids = required_str_col(batch, "section_id")?;
    let chunk_hashes = required_str_col(batch, "chunk_hash")?;
    let privacies = required_str_col(batch, "privacy")?;
    let statuses = required_str_col(batch, "status")?;
    let trusts = required_str_col(batch, "trust_tier")?;
    let doc_types = required_str_col(batch, "doc_type")?;
    let auths = required_str_col(batch, "authority_tier")?;
    let domains = required_str_col(batch, "domain")?;
    let scopes = required_str_col(batch, "scope")?;
    let libraries = required_str_col(batch, "library")?;
    let version_ranges = required_str_col(batch, "version_range")?;
    let pinned_callouts = required_bool_col(batch, "is_pinned_callout")?;
    let scores = required_f32_col(batch, "_score")?;

    for row in 0..batch.num_rows() {
        let rel_path = rel_paths.value(row);
        let privacy = PrivacyLevel::parse(privacies.value(row));
        let authority_tier = AuthorityTier::parse(auths.value(row));
        let doc_type = doc_types.value(row);
        let version_range =
            (!version_ranges.is_null(row)).then(|| version_ranges.value(row).to_string());

        if !passes_exact_post_filters(
            rel_path,
            privacy,
            version_range.as_deref(),
            authority_tier,
            doc_type,
            filter,
        )? {
            continue;
        }

        out.push(FtsHit {
            chunk_id: chunk_ids.value(row).to_string(),
            doc_id: doc_ids.value(row).to_string(),
            rel_path: rel_path.to_string(),
            section_id: section_ids.value(row).to_string(),
            chunk_hash: chunk_hashes.value(row).to_string(),
            score: scores.value(row),
            privacy,
            status: DocStatus::parse(statuses.value(row)),
            trust_tier: TrustTier::parse(trusts.value(row)),
            doc_type: doc_type.to_string(),
            authority_tier,
            domain: (!domains.is_null(row)).then(|| domains.value(row).to_string()),
            scope: (!scopes.is_null(row)).then(|| scopes.value(row).to_string()),
            library: (!libraries.is_null(row)).then(|| libraries.value(row).to_string()),
            version_range,
            is_pinned_callout: pinned_callouts.value(row),
        });
    }
    Ok(())
}

fn decode_vec_batch(
    batch: &RecordBatch,
    filter: &SearchFilter,
    include_vectors: bool,
    out: &mut Vec<VecHit>,
) -> KbResult<()> {
    let chunk_ids = required_str_col(batch, "chunk_id")?;
    let doc_ids = required_str_col(batch, "doc_id")?;
    let rel_paths = required_str_col(batch, "rel_path")?;
    let spaces = required_str_col(batch, "embedding_space_id")?;
    let privacies = required_str_col(batch, "privacy")?;
    let statuses = required_str_col(batch, "status")?;
    let trusts = required_str_col(batch, "trust_tier")?;
    let doc_types = required_str_col(batch, "doc_type")?;
    let auths = required_str_col(batch, "authority_tier")?;
    let domains = required_str_col(batch, "domain")?;
    let scopes = required_str_col(batch, "scope")?;
    let libraries = required_str_col(batch, "library")?;
    let version_ranges = required_str_col(batch, "version_range")?;
    let distances = required_f32_col(batch, "_distance")?;
    let vec_col = if include_vectors {
        Some(required_fsl_col(batch, "vec_dense")?)
    } else {
        None
    };

    for row in 0..batch.num_rows() {
        let rel_path = rel_paths.value(row);
        let privacy = PrivacyLevel::parse(privacies.value(row));
        let authority_tier = AuthorityTier::parse(auths.value(row));
        let doc_type = doc_types.value(row);
        let version_range =
            (!version_ranges.is_null(row)).then(|| version_ranges.value(row).to_string());

        if !passes_exact_post_filters(
            rel_path,
            privacy,
            version_range.as_deref(),
            authority_tier,
            doc_type,
            filter,
        )? {
            continue;
        }

        let distance = distances.value(row);
        let score = (1.0 - distance).clamp(-1.0, 1.0);
        let vector = vec_col.and_then(|arr| extract_f32_row(arr, row));

        out.push(VecHit {
            chunk_id: chunk_ids.value(row).to_string(),
            doc_id: doc_ids.value(row).to_string(),
            rel_path: rel_path.to_string(),
            embedding_space_id: spaces.value(row).to_string(),
            score,
            distance,
            privacy,
            status: DocStatus::parse(statuses.value(row)),
            trust_tier: TrustTier::parse(trusts.value(row)),
            doc_type: doc_type.to_string(),
            authority_tier,
            domain: (!domains.is_null(row)).then(|| domains.value(row).to_string()),
            scope: (!scopes.is_null(row)).then(|| scopes.value(row).to_string()),
            library: (!libraries.is_null(row)).then(|| libraries.value(row).to_string()),
            version_range,
            vector,
        });
    }
    Ok(())
}

fn build_sql_filter(filter: &SearchFilter) -> KbResult<Option<String>> {
    let mut clauses: Vec<String> = Vec::new();

    if filter.exclude_local_only {
        clauses.push("privacy != 'local_only'".to_string());
    }
    if let Some(privacy) = filter.privacy {
        clauses.push(format!("privacy = {}", sql_escape_str(privacy.as_str())));
    }

    if let Some(status) = filter.status {
        clauses.push(format!("status = {}", sql_escape_str(status.as_str())));
    } else {
        if !filter.include_proposed {
            clauses.push("status != 'proposed'".to_string());
        }
        if !filter.include_deprecated {
            clauses.push("status NOT IN ('deprecated', 'superseded')".to_string());
        }
    }

    if let Some(trust) = filter.trust_tier {
        clauses.push(format!("trust_tier = {}", sql_escape_str(trust.as_str())));
    }

    if let Some(as_of) = filter.as_of {
        clauses.push(format!(
            "(valid_from_epoch IS NULL OR valid_from_epoch <= {as_of}) AND (valid_until_epoch IS NULL OR valid_until_epoch >= {as_of})"
        ));
    }

    if let Some(ref domain) = filter.domain
        && let Some(slug) = normalize_taxonomy_slug(domain)
    {
        clauses.push(format!("domain = {}", sql_escape_str(&slug)));
    }
    if let Some(ref scope) = filter.scope
        && let Some(slug) = normalize_taxonomy_slug(scope)
    {
        clauses.push(format!("scope = {}", sql_escape_str(&slug)));
    }
    if let Some(ref library) = filter.library
        && let Some(slug) = normalize_taxonomy_slug(library)
    {
        clauses.push(format!("library = {}", sql_escape_str(&slug)));
    }

    if let Some(target_num) = filter.effective_version_target_num()? {
        clauses.push(format!(
            "(version_min_num IS NOT NULL AND version_max_num IS NOT NULL AND version_min_num <= {target_num} AND version_max_num >= {target_num})"
        ));
    }

    if !filter.doc_types.is_empty() {
        let escaped: Vec<String> = filter
            .doc_types
            .iter()
            .map(|d| sql_escape_str(&d.trim().to_ascii_lowercase()))
            .collect();
        clauses.push(format!("doc_type IN ({})", escaped.join(", ")));
    }

    if let Some(min_auth) = filter.authority_min {
        const ALL_TIERS: [AuthorityTier; 6] = [
            AuthorityTier::Scratch,
            AuthorityTier::ExternalDoc,
            AuthorityTier::OperationalMemory,
            AuthorityTier::ArchitectureSpec,
            AuthorityTier::DecisionRecord,
            AuthorityTier::CanonicalStandard,
        ];
        let allowed: Vec<String> = ALL_TIERS
            .iter()
            .filter(|&&t| t >= min_auth)
            .map(|t| sql_escape_str(t.as_str()))
            .collect();
        clauses.push(format!("authority_tier IN ({})", allowed.join(", ")));
    }

    if clauses.is_empty() {
        Ok(None)
    } else {
        Ok(Some(clauses.join(" AND ")))
    }
}

fn sql_escape_str(raw: &str) -> String {
    let escaped = raw.replace('\'', "''");
    format!("'{escaped}'")
}

fn sql_in_list(items: &[String]) -> String {
    items
        .iter()
        .map(|s| sql_escape_str(s))
        .collect::<Vec<_>>()
        .join(", ")
}

fn dedup_last_by<'a, T, F>(items: &'a [T], key_fn: F) -> Vec<&'a T>
where
    F: Fn(&'a T) -> &'a str,
{
    let mut last_idx: HashMap<&'a str, usize> = HashMap::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        last_idx.insert(key_fn(item), idx);
    }
    let mut out = Vec::with_capacity(last_idx.len());
    for (idx, item) in items.iter().enumerate() {
        if last_idx.get(key_fn(item)) == Some(&idx) {
            out.push(item);
        }
    }
    out
}

fn required_str_col<'a>(batch: &'a RecordBatch, name: &str) -> KbResult<&'a StringArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| KbError::Storage(format!("missing arrow column `{name}`")))?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| KbError::Storage(format!("arrow column `{name}` is not Utf8")))
}

fn required_bool_col<'a>(batch: &'a RecordBatch, name: &str) -> KbResult<&'a BooleanArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| KbError::Storage(format!("missing arrow column `{name}`")))?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| KbError::Storage(format!("arrow column `{name}` is not Boolean")))
}

fn required_f32_col<'a>(batch: &'a RecordBatch, name: &str) -> KbResult<&'a Float32Array> {
    batch
        .column_by_name(name)
        .ok_or_else(|| KbError::Storage(format!("missing arrow column `{name}`")))?
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| KbError::Storage(format!("arrow column `{name}` is not Float32")))
}

fn required_fsl_col<'a>(batch: &'a RecordBatch, name: &str) -> KbResult<&'a FixedSizeListArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| KbError::Storage(format!("missing arrow column `{name}`")))?
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| KbError::Storage(format!("arrow column `{name}` is not FixedSizeList")))
}

fn extract_f32_row(arr: &FixedSizeListArray, row: usize) -> Option<Vec<f32>> {
    if arr.is_null(row) {
        return None;
    }
    let val = arr.value(row);
    let f32s = val.as_any().downcast_ref::<Float32Array>()?;
    Some(f32s.values().to_vec())
}
