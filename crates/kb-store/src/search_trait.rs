//! Backend-agnostic async search plane contract (`trait SearchIndex`) and pure-Rust DTOs.
//!
//! **Guardrail #3 (Strict Isolation):** Zero `arrow_*` or `lancedb` types may appear in this
//! module or in any public signature exported by `kb-store`. All columnar Arrow / LanceDB
//! conversions remain strictly encapsulated inside `lance_index.rs`.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use kb_core::taxonomy::{
    matches_version_range, normalize_taxonomy_slug, pack_version_str, version_range_bounds,
};
use kb_core::{
    AuthorityTier, ChunkRecord, DocStatus, DocumentRecord, KbError, KbResult,
    LocalOnlyPrivacyFence, PrivacyLevel, TrustTier,
};
use serde::{Deserialize, Serialize};

/// Object-safe boxed async future alias used by [`SearchIndex`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Live defense-in-depth path predicate returning `true` if `rel_path` is permitted to be returned.
pub type LivePrivacyPredicate = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Pure-Rust lexical document payload upserted into `chunks_fts_v2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexChunkDoc {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub section_id: String,
    pub chunk_hash: String,
    pub title_headings_tags: String,
    pub ident_tokens: String,
    pub body: String,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub version_min_num: Option<i64>,
    pub version_max_num: Option<i64>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub is_pinned_callout: bool,
}

impl IndexChunkDoc {
    /// Construct an [`IndexChunkDoc`] from canonical `kb-core` document and chunk records.
    pub fn from_records(
        doc: &DocumentRecord,
        chunk: &ChunkRecord,
        section_id: impl Into<String>,
    ) -> Self {
        let bounds = doc
            .version_range
            .as_deref()
            .and_then(|raw| version_range_bounds(raw).ok());
        Self {
            chunk_id: chunk.chunk_id.clone(),
            doc_id: doc.doc_id.clone(),
            rel_path: doc.rel_path.clone(),
            section_id: section_id.into(),
            chunk_hash: chunk.content_hash.clone(),
            title_headings_tags: chunk.title_headings_tags.clone(),
            ident_tokens: chunk.ident_tokens.clone(),
            body: chunk.prose.clone(),
            privacy: chunk.privacy,
            status: chunk.status,
            trust_tier: chunk.trust_tier,
            doc_type: doc.doc_type.clone(),
            authority_tier: doc.effective_authority_tier(),
            domain: doc.domain.as_deref().and_then(normalize_taxonomy_slug),
            scope: doc.scope.as_deref().and_then(normalize_taxonomy_slug),
            library: doc.library.as_deref().and_then(normalize_taxonomy_slug),
            version_range: doc.version_range.clone(),
            version_min_num: bounds.map(|b| b.version_min_num),
            version_max_num: bounds.map(|b| b.version_max_num),
            valid_from_epoch: chunk.valid_from_epoch.or(doc.valid_from_epoch),
            valid_until_epoch: chunk.valid_until_epoch.or(doc.valid_until_epoch),
            is_pinned_callout: chunk.is_pinned_callout,
        }
    }
}

/// Pure-Rust dense vector payload upserted into space-partitioned `chunks_vec__<space_id>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexVectorRecord {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub embedding_space_id: String,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub version_min_num: Option<i64>,
    pub version_max_num: Option<i64>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub vector: Vec<f32>,
}

impl IndexVectorRecord {
    /// Construct an [`IndexVectorRecord`] sharing metadata with an [`IndexChunkDoc`].
    pub fn from_chunk_doc(
        chunk_doc: &IndexChunkDoc,
        embedding_space_id: impl Into<String>,
        vector: Vec<f32>,
    ) -> Self {
        Self {
            chunk_id: chunk_doc.chunk_id.clone(),
            doc_id: chunk_doc.doc_id.clone(),
            rel_path: chunk_doc.rel_path.clone(),
            embedding_space_id: embedding_space_id.into(),
            privacy: chunk_doc.privacy,
            status: chunk_doc.status,
            trust_tier: chunk_doc.trust_tier,
            doc_type: chunk_doc.doc_type.clone(),
            authority_tier: chunk_doc.authority_tier,
            domain: chunk_doc.domain.clone(),
            scope: chunk_doc.scope.clone(),
            library: chunk_doc.library.clone(),
            version_range: chunk_doc.version_range.clone(),
            version_min_num: chunk_doc.version_min_num,
            version_max_num: chunk_doc.version_max_num,
            valid_from_epoch: chunk_doc.valid_from_epoch,
            valid_until_epoch: chunk_doc.valid_until_epoch,
            vector,
        }
    }
}

/// Pure-Rust structured claim vector payload upserted into `claims_vec__<space_id>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexClaimRecord {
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
    pub vector: Vec<f32>,
}

/// Query-time filter predicate applied across SQL pre-filtering and exact Rust post-filtering.
#[derive(Clone, Default)]
pub struct SearchFilter {
    /// Exact privacy match when specified (e.g. `Some(PrivacyLevel::Standard)`).
    pub privacy: Option<PrivacyLevel>,
    /// Defense-in-depth fail-closed privacy flag (always `true` for `CallerContext::McpAgent`).
    pub exclude_local_only: bool,
    /// Optional explicit lifecycle status filter (overrides `include_proposed`/`include_deprecated`).
    pub status: Option<DocStatus>,
    /// Include `status = 'proposed'` documents (default `false`).
    pub include_proposed: bool,
    /// Include `status IN ('deprecated', 'superseded')` documents (default `false`).
    pub include_deprecated: bool,
    /// Optional trust tier filter.
    pub trust_tier: Option<TrustTier>,
    /// Optional bi-temporal snapshot epoch (`valid_from <= as_of <= valid_until`).
    pub as_of: Option<i64>,
    /// Optional normalized domain slug filter.
    pub domain: Option<String>,
    /// Optional normalized scope slug filter.
    pub scope: Option<String>,
    /// Optional normalized library slug filter.
    pub library: Option<String>,
    /// Optional target semver string checked via exact Rust `semver::VersionReq::matches` post-filter.
    pub version_query: Option<String>,
    /// Optional integer-packed version (`major*1_000_000 + minor*1_000 + patch`) for SQL range pre-filter.
    /// When `None` and `version_query` is `Some`, derived automatically via `pack_version_str`.
    pub version_target_num: Option<i64>,
    /// Optional minimum authority tier floor (inclusive).
    pub authority_min: Option<AuthorityTier>,
    /// Optional document type allow-list (empty = allow all).
    pub doc_types: Vec<String>,
    /// Optional live defense-in-depth privacy callback returning `true` iff `rel_path` is permitted.
    /// Closes the live `.kb/local_only.ignore` edit race window before LanceDB sweep completes.
    pub live_privacy_predicate: Option<LivePrivacyPredicate>,
}

impl fmt::Debug for SearchFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearchFilter")
            .field("privacy", &self.privacy)
            .field("exclude_local_only", &self.exclude_local_only)
            .field("status", &self.status)
            .field("include_proposed", &self.include_proposed)
            .field("include_deprecated", &self.include_deprecated)
            .field("trust_tier", &self.trust_tier)
            .field("as_of", &self.as_of)
            .field("domain", &self.domain)
            .field("scope", &self.scope)
            .field("library", &self.library)
            .field("version_query", &self.version_query)
            .field("version_target_num", &self.version_target_num)
            .field("authority_min", &self.authority_min)
            .field("doc_types", &self.doc_types)
            .field(
                "live_privacy_predicate",
                &self.live_privacy_predicate.as_ref().map(|_| "<fn>"),
            )
            .finish()
    }
}

impl SearchFilter {
    /// Attach an exact target semver query and pre-compute its packed integer SQL pre-filter bound.
    pub fn with_version_query(mut self, version: impl Into<String>) -> KbResult<Self> {
        let raw = version.into();
        let packed = pack_version_str(&raw)?;
        self.version_query = Some(raw);
        self.version_target_num = Some(packed);
        Ok(self)
    }

    /// Attach a live [`LocalOnlyPrivacyFence`] post-filter predicate and enable `exclude_local_only`.
    pub fn with_live_privacy_fence(mut self, fence: Arc<LocalOnlyPrivacyFence>) -> Self {
        self.exclude_local_only = true;
        self.live_privacy_predicate = Some(Arc::new(move |rel_path: &str| {
            !fence.is_local_only(rel_path)
        }));
        self
    }

    /// Attach an arbitrary live path-level privacy predicate (`true` = allow, `false` = drop).
    pub fn with_live_privacy_predicate<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.live_privacy_predicate = Some(Arc::new(predicate));
        self
    }

    /// Resolve the integer-packed target version for SQL range pre-filtering.
    pub fn effective_version_target_num(&self) -> KbResult<Option<i64>> {
        if let Some(num) = self.version_target_num {
            return Ok(Some(num));
        }
        if let Some(ref raw) = self.version_query {
            return Ok(Some(pack_version_str(raw)?));
        }
        Ok(None)
    }

    /// Validate any caller-provided version query up-front before running backend queries.
    pub fn validate(&self) -> KbResult<()> {
        if let Some(ref raw) = self.version_query {
            let _ = pack_version_str(raw)?;
        }
        Ok(())
    }

    /// Returns `true` when post-filtering may drop SQL candidates (requires oversampling).
    pub fn needs_post_filter_oversampling(&self) -> bool {
        self.version_query.is_some()
            || self.live_privacy_predicate.is_some()
            || self.authority_min.is_some()
            || !self.doc_types.is_empty()
    }
}

/// Evaluate all mandatory Rust-side post-filters (live privacy callback, exact `semver::VersionReq`,
/// authority floor, and document type filter).
pub fn passes_exact_post_filters(
    rel_path: &str,
    privacy: PrivacyLevel,
    version_range: Option<&str>,
    authority_tier: AuthorityTier,
    doc_type: &str,
    filter: &SearchFilter,
) -> KbResult<bool> {
    if filter.exclude_local_only && privacy == PrivacyLevel::LocalOnly {
        return Ok(false);
    }
    if let Some(req_privacy) = filter.privacy
        && privacy != req_privacy
    {
        return Ok(false);
    }
    if let Some(ref pred) = filter.live_privacy_predicate
        && !pred(rel_path)
    {
        return Ok(false);
    }
    if let Some(min_auth) = filter.authority_min
        && authority_tier < min_auth
    {
        return Ok(false);
    }
    if !filter.doc_types.is_empty()
        && !filter
            .doc_types
            .iter()
            .any(|dt| dt.eq_ignore_ascii_case(doc_type))
    {
        return Ok(false);
    }
    if let Some(ref target_ver) = filter.version_query {
        let Some(range) = version_range.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(false);
        };
        match matches_version_range(range, target_ver) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(KbError::BadRequest(_)) => return Ok(false),
            Err(err) => return Err(err),
        }
    }
    Ok(true)
}

/// BM25F full-text search hit returned by [`SearchIndex::search_fts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FtsHit {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub section_id: String,
    pub chunk_hash: String,
    pub score: f32,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub is_pinned_callout: bool,
}

/// Dense ANN vector hit returned by [`SearchIndex::search_vec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VecHit {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub embedding_space_id: String,
    /// Cosine similarity (`1.0 - cosine_distance`), higher is more similar.
    pub score: f32,
    /// Raw cosine distance (`1.0 - cosine_similarity`).
    pub distance: f32,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    /// Populated only when `include_vectors == true` (for Stage-4 same-space cosine dedup).
    pub vector: Option<Vec<f32>>,
}

/// ANN k-NN claim neighbor returned by [`SearchIndex::search_claim_neighbors`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimNeighbor {
    pub claim_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub evidence_span: Option<String>,
    /// Cosine similarity (`1.0 - cosine_distance`).
    pub cosine: f32,
    pub privacy: PrivacyLevel,
    pub status: DocStatus,
}

/// Summary returned by [`SearchIndex::optimize_safe`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionStats {
    pub tables_optimized: usize,
    pub fragments_removed: usize,
    pub fragments_added: usize,
    pub files_removed: usize,
    pub bytes_removed: u64,
    /// Actual retention window enforced (guaranteed `>= 600` seconds).
    pub effective_retention_secs: u64,
}

/// Async search plane abstraction isolating `kb-engine` from Embedded LanceDB & Arrow internals.
pub trait SearchIndex: Send + Sync {
    /// Idempotently upsert lexical chunks into unified `chunks_fts_v2` and call `checkout_latest()`.
    fn upsert_fts_chunks<'a>(
        &'a self,
        chunks: &'a [IndexChunkDoc],
    ) -> BoxFuture<'a, KbResult<usize>>;

    /// Delete specific chunk IDs from `chunks_fts_v2` and call `checkout_latest()`.
    fn delete_fts_by_chunk_ids<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>>;

    /// Delete all FTS chunks belonging to `doc_id` and call `checkout_latest()`.
    fn delete_fts_by_doc_id<'a>(&'a self, doc_id: &'a str) -> BoxFuture<'a, KbResult<()>>;

    /// Idempotently upsert dense vectors into space-partitioned `chunks_vec__<space_id>` and call `checkout_latest()`.
    fn upsert_vec_chunks<'a>(
        &'a self,
        space_id: &'a str,
        records: &'a [IndexVectorRecord],
    ) -> BoxFuture<'a, KbResult<usize>>;

    /// Delete specific chunk IDs from `chunks_vec__<space_id>` and call `checkout_latest()`.
    fn delete_vec_by_chunk_ids<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>>;

    /// Delete all vectors belonging to `doc_id` from `chunks_vec__<space_id>` and call `checkout_latest()`.
    fn delete_vec_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>>;

    /// Update the `privacy` column for all rows of `doc_id` across `chunks_fts_v2`,
    /// the given `chunks_vec__<space>` tables, and matching `claims_vec__<space>` tables,
    /// followed by `checkout_latest()`.
    fn update_privacy_for_doc<'a>(
        &'a self,
        doc_id: &'a str,
        privacy: PrivacyLevel,
        spaces: &'a [String],
    ) -> BoxFuture<'a, KbResult<()>>;

    /// Run BM25F (`title_headings_tags` 3.0x, `ident_tokens` 1.5x, `body` 1.0x) search with
    /// SQL pre-filters plus mandatory Rust exact semver & live privacy post-filters.
    fn search_fts<'a>(
        &'a self,
        query: &'a str,
        filter: &'a SearchFilter,
        limit: usize,
    ) -> BoxFuture<'a, KbResult<Vec<FtsHit>>>;

    /// Run space-partitioned dense ANN (`IVF_RQ`, `ApproxMode::Accurate`) search with SQL
    /// pre-filters plus mandatory Rust exact semver & live privacy post-filters.
    fn search_vec<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        filter: &'a SearchFilter,
        limit: usize,
        include_vectors: bool,
    ) -> BoxFuture<'a, KbResult<Vec<VecHit>>>;

    /// List all discovered `embedding_space_id` partitions currently present as `chunks_vec__*`.
    fn list_vec_spaces<'a>(&'a self) -> BoxFuture<'a, KbResult<Vec<String>>>;

    /// Fetch stored lexical `body` text for specific `chunk_ids` from `chunks_fts_v2` in a single
    /// columnar lookup (complements canonical disk `(byte_start..byte_end)` reads for reranking & benchmarks).
    fn fetch_fts_bodies<'a>(
        &'a self,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, String>>>;

    /// Fetch dense vectors for specific `chunk_ids` within `space_id` (Stage-4 same-space cosine dedup).
    fn fetch_vectors<'a>(
        &'a self,
        space_id: &'a str,
        chunk_ids: &'a [String],
    ) -> BoxFuture<'a, KbResult<HashMap<String, Vec<f32>>>>;

    /// Idempotently upsert structured claim vectors into `claims_vec__<space_id>` and call `checkout_latest()`.
    fn upsert_claims<'a>(
        &'a self,
        space_id: &'a str,
        claims: &'a [IndexClaimRecord],
    ) -> BoxFuture<'a, KbResult<usize>>;

    /// Delete all claim vectors belonging to `doc_id` from `claims_vec__<space_id>` and call `checkout_latest()`.
    fn delete_claims_by_doc_id<'a>(
        &'a self,
        space_id: &'a str,
        doc_id: &'a str,
    ) -> BoxFuture<'a, KbResult<()>>;

    /// O(log E) ANN k-NN claim neighbor lookup (`cosine >= min_cosine`) replacing O(E^2) synonymy loops.
    fn search_claim_neighbors<'a>(
        &'a self,
        space_id: &'a str,
        query_vec: &'a [f32],
        k: usize,
        min_cosine: f32,
    ) -> BoxFuture<'a, KbResult<Vec<ClaimNeighbor>>>;

    /// Refresh all cached table handles to their latest committed snapshot.
    fn checkout_latest<'a>(&'a self) -> BoxFuture<'a, KbResult<()>>;

    /// Safely compact files and prune versions older than `retention_secs.max(600)` (NEVER `0s`).
    fn optimize_safe<'a>(&'a self, retention_secs: u64)
    -> BoxFuture<'a, KbResult<CompactionStats>>;
}
