//! Phase 2 Zero-O(N) 6-Stage Hybrid Retrieval & 4-Tier Compact Search Pipeline (`query.rs`).
//!
//! Eliminates all v1 query bottlenecks (Blueprint §2.5 & §2.6):
//! - **Stage 0 (<2 ms):** O(1) `ArcSwap<LocalOnlyPrivacyFence>` snapshot (ZERO disk reload) +
//!   O(1) atomic `CatalogStats` (ZERO `COUNT(*)`) + exact path/`[[wikilink]]`/canonical ID bypass +
//!   `semver` validation + `doc_types`/`authority_min`/`include_deprecated` bi-temporal filtering.
//! - **Stage 1 (Concurrent `tokio::join!`):** LanceDB `CombinedFieldsQuery` BM25F (`3.0x/1.5x/1.0x`),
//!   space-partitioned `IVF_RQ` dense ANN (`ApproxMode::Accurate`), and mandatory live Rust
//!   `privacy_fence` & exact `semver::VersionReq::matches` post-filters.
//! - **Stage 2 (<1 ms):** Distribution-Based Score Fusion (**DBSF**, $\mu \pm 3\sigma$) or
//!   tuned **Convex Combination** (`config.ranking.fusion_mode`).
//! - **Stage 3 (1–3 ms):** Lock-free `ArcSwap` Andersen-Chung-Lang sparse push-PPR
//!   (`alpha = 0.15`, `epsilon = 1e-4`) with pre-PPR live privacy & bi-temporal masks +
//!   `AuthorityTier` prior boost.
//! - **Stage 4:** Real Stage-2 neural reranking via `PolicyRouter` (Tier A Candle Qwen3-Reranker,
//!   Tier B MLX, Tier C Voyage `rerank-2.5` — NEVER silent lexical fallback, always sets
//!   explicit `degraded_reason` on fallback) + calibrated deterministic fallback scoring +
//!   mandatory live privacy gate BEFORE cloud rerank + space-safe semantic deduplication
//!   (`cosine > 0.88` within same space, token Jaccard across distinct spaces) + sibling span
//!   coalescing.
//! - **Stage 5 (<1 ms):** Calibrated CRAG confidence gate (`high`/`medium`/`low`/`none` +
//!   actionable `crag_hint`) + O(1) `temporal_conflicts_cache` lookup for returned docs +
//!   Tier-1 compact decision cards (`<= 1,100` tokens avg when `expand_top == 0`) +
//!   `mcp_trajectories` recording + structured OpenTelemetry `tracing::info_span!` instrumentation.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use kb_core::taxonomy::{
    VersionRangeSpec, matches_version_range, normalize_taxonomy_slug, parse_semver_version,
};
use kb_core::{
    AuthorityTier, CachedTemporalConflict, CallerContext, ChunkRecord, CorpusKind, CragVerdict,
    DocStatus, FrontierHandles, FrontierPprNode, FrontierTocStub, FusionMode, InferenceTier,
    KbConfig, KbError, KbResult, LocalOnlyPrivacyFence, PrivacyLevel, QueryHit, QueryMeta,
    QueryMode, QueryResponse, QueryTelemetryEvent, SpendLedger, TelemetryStore, TemporalConflict,
    TrustTier, blake3_hex, canonical_vault_rel_path, estimate_tokens,
    is_forbidden_config_or_override_path, parse_atx_heading, parse_date_to_epoch,
    parse_frontmatter, pretokenize_identifiers, resolve_vault_path, split_frontmatter,
    tokenize_with_identifiers, truncate_to_token_budget, validate_mcp_read_path,
};
use kb_models::{PolicyRouter, RerankCandidate, cmp_score_desc};
use kb_store::{
    CatalogChunkManifest, CatalogDocument, CatalogHeading, CatalogSqliteStore, CsrEdge,
    IndexSearchFilter, LiveGraph, McpTrajectoryEvent, NodeId, NodeKind, SearchIndex, cosine_f32,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::Instrument;

/// Semantic deduplication similarity ceiling (Blueprint §2.5 Stage 4).
const SEMANTIC_DEDUP_THRESHOLD: f32 = 0.88;

/// Maximum top candidates sent into Stage-4 neural reranking & space-safe dedup.
const STAGE4_RERANK_TOP_K: usize = 32;

/// Target upper token bound for compact Tier-1 `kb_search` JSON payload when `expand_top == 0`.
const COMPACT_SEARCH_RESPONSE_TARGET_TOKENS: usize = 1_050;

/// Maximum token size for an inline `expanded_section` on `kb_search(expand_top > 0)`.
const EXPANDED_SECTION_MAX_TOKENS: usize = 1_500;

/// Phase 2 Tier-1 compact search request (`kb_search` MCP tool, CLI `kb search`, `/daemon/proxy`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub subqueries: Vec<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub library: Option<String>,
    /// Target concrete semver (e.g. `"3.8.0"`) or semver range expression (e.g. `">=3.0.0, <4.0.0"`).
    #[serde(default)]
    pub version: Option<String>,
    /// Optional alias for `version` (used when `version` is absent).
    #[serde(default)]
    pub version_range: Option<String>,
    #[serde(default)]
    pub doc_types: Vec<String>,
    #[serde(default)]
    pub authority_min: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub as_of: Option<String>,
    /// Include `deprecated`/`superseded` docs with warning banners (default `false`).
    #[serde(default)]
    pub include_deprecated: bool,
    /// Include staged `proposed/` proposals (default `false`).
    #[serde(default)]
    pub include_proposed: bool,
    /// Optional visual diagram/page toggle (`None` = auto).
    #[serde(default)]
    pub include_visual: Option<bool>,
    /// Maximum compact cards (`1..=15`, default `8`).
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Inline intact parent section for top `0..=2` cards (default `0` to prevent context rot).
    #[serde(default)]
    pub expand_top: usize,
    /// Force local-only retrieval with zero cloud egress (MCP callers STILL never see `local_only` docs).
    #[serde(default)]
    pub local_only: bool,
    #[serde(default)]
    pub mode: QueryMode,
    #[serde(default = "default_max_hops")]
    pub max_hops: usize,
    /// Optional MCP/CLI session ID recorded into `mcp_trajectories` & OpenTelemetry spans.
    #[serde(default)]
    pub session_id: Option<String>,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            subqueries: Vec::new(),
            domain: None,
            scope: None,
            library: None,
            version: None,
            version_range: None,
            doc_types: Vec::new(),
            authority_min: None,
            tags: Vec::new(),
            as_of: None,
            include_deprecated: false,
            include_proposed: false,
            include_visual: None,
            limit: 8,
            expand_top: 0,
            local_only: false,
            mode: QueryMode::Auto,
            max_hops: 2,
            session_id: None,
        }
    }
}

impl SearchRequest {
    fn to_query_request(&self) -> QueryRequest {
        QueryRequest {
            query: self.query.clone(),
            subqueries: self.subqueries.clone(),
            mode: self.mode,
            max_hops: self.max_hops.min(2),
            limit: self.limit.clamp(1, 15),
            token_budget: 2500,
            trust_filter: None,
            as_of: self.as_of.clone(),
            domain: self.domain.clone(),
            scope: self.scope.clone(),
            library: self.library.clone(),
            version_range: self.version.clone().or_else(|| self.version_range.clone()),
            tags: self.tags.clone(),
            include_proposed: self.include_proposed,
            include_deprecated: self.include_deprecated,
            local_only: self.local_only,
            doc_types: self.doc_types.clone(),
            authority_min: self.authority_min.clone(),
        }
    }
}

/// Compact Tier-1 decision card returned by `kb_search` (~70–100 tokens/card).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchCard {
    pub doc_id: String,
    pub path: String,
    pub title: String,
    pub doc_type: String,
    pub authority_tier: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_range: Option<String>,
    pub section_id: String,
    pub breadcrumb: String,
    pub score: f32,
    pub snippet: String,
    pub section_tokens: usize,
    pub blake3_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expanded_section: Option<String>,
    pub line_start: usize,
    pub line_end: usize,
}

/// Compact PageIndex outline pointer exposed in `SearchFrontier`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOutlineStub {
    pub doc_id: String,
    pub path: String,
    pub token_count: usize,
    pub top_headings: Vec<String>,
}

/// Compact graph neighbor pointer exposed in `SearchFrontier` for Tier-4 `kb_traverse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRelatedNode {
    pub node_id: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub score: f32,
}

/// Compact Tier-1 exploration frontier linking seamlessly into Tier-2 `kb_outline` & Tier-4 `kb_traverse`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchFrontier {
    pub outlines: Vec<SearchOutlineStub>,
    pub related_nodes: Vec<SearchRelatedNode>,
}

/// Phase 2 Tier-1 `kb_search` response payload (Blueprint §2.6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub crag_verdict: CragVerdict,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crag_hint: Option<String>,
    pub conflicts: Vec<TemporalConflict>,
    pub cards: Vec<SearchCard>,
    pub frontier: SearchFrontier,
    pub total_tokens: usize,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded_reason: Option<String>,
    pub reranker: String,
    pub tier: String,
}

/// Uniform query request accepted by legacy `kb_query`, `/daemon/proxy`, and CLI `kb query`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub query: String,
    #[serde(default)]
    pub subqueries: Vec<String>,
    #[serde(default)]
    pub mode: QueryMode,
    #[serde(default = "default_max_hops")]
    pub max_hops: usize,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
    pub trust_filter: Option<String>,
    pub as_of: Option<String>,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub include_proposed: bool,
    /// Include `deprecated`/`superseded` docs with warning banners (default `false`).
    #[serde(default)]
    pub include_deprecated: bool,
    #[serde(default)]
    pub local_only: bool,
    /// Optional document type allow-list (`adr`, `rfc`, `guideline`, `spec`, `postmortem`, ...).
    #[serde(default)]
    pub doc_types: Vec<String>,
    /// Optional minimum authority tier floor (`scratch`..`canonical_standard`).
    #[serde(default)]
    pub authority_min: Option<String>,
}

fn default_max_hops() -> usize {
    2
}
fn default_limit() -> usize {
    8
}
fn default_token_budget() -> usize {
    2500
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            subqueries: Vec::new(),
            mode: QueryMode::Auto,
            max_hops: 2,
            limit: 8,
            token_budget: 2500,
            trust_filter: None,
            as_of: None,
            domain: None,
            scope: None,
            library: None,
            version_range: None,
            tags: Vec::new(),
            include_proposed: false,
            include_deprecated: false,
            local_only: false,
            doc_types: Vec::new(),
            authority_min: None,
        }
    }
}

/// Compiled version predicate handling both concrete semver targets (`"3.13.0"`, `"15.3"`)
/// and range expressions (`">=3.0.0, <4.0.0"`, `"3.x"`).
#[derive(Debug, Clone)]
enum CompiledVersionFilter {
    /// Concrete target semver checked via packed SQL bounds + exact `semver::VersionReq::matches`.
    ExactTarget(String),
    /// Range expression matched via exact string equality or `VersionRangeSpec` overlap.
    RangeSpec(VersionRangeSpec),
    /// Fallback literal string match for non-semver custom tags.
    Literal(String),
}

impl CompiledVersionFilter {
    fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if parse_semver_version(trimmed).is_ok() {
            Self::ExactTarget(trimmed.to_string())
        } else if let Ok(spec) = VersionRangeSpec::parse(trimmed) {
            Self::RangeSpec(spec)
        } else {
            Self::Literal(trimmed.to_string())
        }
    }

    fn matches_doc_range(&self, doc_range: Option<&str>) -> bool {
        let Some(range) = doc_range.map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        match self {
            Self::ExactTarget(target) => matches_version_range(range, target).unwrap_or(false),
            Self::RangeSpec(want) => {
                if range.eq_ignore_ascii_case(want.raw()) {
                    return true;
                }
                if let Ok(doc_spec) = VersionRangeSpec::parse(range) {
                    let wb = want.bounds();
                    let db = doc_spec.bounds();
                    db.version_min_num <= wb.version_max_num
                        && wb.version_min_num <= db.version_max_num
                } else {
                    false
                }
            }
            Self::Literal(lit) => range.eq_ignore_ascii_case(lit),
        }
    }
}

/// Internal query filter bundle unifying SQL pre-filters and exact Rust post-filters.
struct CompiledQueryFilter {
    index_filter: IndexSearchFilter,
    exclude_local_only: bool,
    trust_tier: Option<TrustTier>,
    as_of_epoch: Option<i64>,
    domain: Option<String>,
    scope: Option<String>,
    library: Option<String>,
    version: Option<CompiledVersionFilter>,
    tags: Vec<String>,
    doc_types: Vec<String>,
    authority_min: Option<AuthorityTier>,
    include_proposed: bool,
    include_deprecated: bool,
}

impl CompiledQueryFilter {
    fn build(
        req: &QueryRequest,
        caller: CallerContext,
        fence: &Arc<LocalOnlyPrivacyFence>,
    ) -> KbResult<Self> {
        let exclude_local_only = !caller.allows_local_only();
        let as_of_epoch = match req.as_of.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(parse_date_to_epoch(raw).ok_or_else(|| {
                    KbError::BadRequest(format!(
                        "invalid `as_of` date `{raw}`: expected ISO-8601 YYYY-MM-DD or RFC3339"
                    ))
                })?)
            }
            _ => None,
        };
        let trust_tier = req.trust_filter.as_deref().map(TrustTier::parse);
        let domain = req.domain.as_deref().and_then(normalize_taxonomy_slug);
        let scope = req.scope.as_deref().and_then(normalize_taxonomy_slug);
        let library = req.library.as_deref().and_then(normalize_taxonomy_slug);
        let authority_min = req
            .authority_min
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(AuthorityTier::parse);
        let version = req
            .version_range
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(CompiledVersionFilter::parse);

        // When `as_of` is set, let SQL return a sound superset including superseded/deprecated docs
        // so Rust `matches_doc` can enforce exact half-open `[valid_from, valid_until)` semantics.
        // When `as_of` is None and `include_deprecated` is false, exclude them directly at SQL pre-filter!
        let sql_include_deprecated = req.include_deprecated || as_of_epoch.is_some();

        let mut index_filter = IndexSearchFilter {
            privacy: None,
            exclude_local_only,
            status: None,
            include_proposed: req.include_proposed,
            include_deprecated: sql_include_deprecated,
            trust_tier,
            as_of: as_of_epoch,
            domain: domain.clone(),
            scope: scope.clone(),
            library: library.clone(),
            version_query: None,
            version_target_num: None,
            authority_min,
            doc_types: req.doc_types.clone(),
            live_privacy_predicate: None,
        };
        if exclude_local_only {
            index_filter = index_filter.with_live_privacy_fence(Arc::clone(fence));
        }
        if let Some(CompiledVersionFilter::ExactTarget(ref target_ver)) = version {
            index_filter = index_filter.with_version_query(target_ver.clone())?;
        }

        Ok(Self {
            index_filter,
            exclude_local_only,
            trust_tier,
            as_of_epoch,
            domain,
            scope,
            library,
            version,
            tags: req.tags.clone(),
            doc_types: req.doc_types.clone(),
            authority_min,
            include_proposed: req.include_proposed,
            include_deprecated: req.include_deprecated,
        })
    }

    fn matches_doc(&self, doc: &CatalogDocument, fence: &LocalOnlyPrivacyFence) -> bool {
        if self.exclude_local_only
            && (doc.privacy == PrivacyLevel::LocalOnly || fence.is_local_only(&doc.rel_path))
        {
            return false;
        }
        if is_forbidden_config_or_override_path(&doc.rel_path) {
            return false;
        }
        if let Some(tt) = self.trust_tier
            && doc.trust_tier != tt
        {
            return false;
        }
        if !self.include_proposed
            && (doc.status == DocStatus::Proposed
                || doc.rel_path.to_ascii_lowercase().starts_with("proposed/"))
        {
            return false;
        }
        let is_deprecated_or_superseded =
            matches!(doc.status, DocStatus::Deprecated | DocStatus::Superseded);
        if let Some(as_of) = self.as_of_epoch {
            // Exact half-open bi-temporal validity window `[valid_from, valid_until)`!
            if let Some(from) = doc.valid_from_epoch
                && as_of < from
            {
                return false;
            }
            if let Some(until) = doc.valid_until_epoch
                && as_of >= until
            {
                return false;
            }
            if !self.include_deprecated
                && is_deprecated_or_superseded
                && doc.valid_until_epoch.is_none()
            {
                // Deprecated/superseded doc without an explicit historical `valid_until` boundary
                // fails closed unless `include_deprecated = true`.
                return false;
            }
        } else if !self.include_deprecated && is_deprecated_or_superseded {
            return false;
        }
        if let Some(ref want_domain) = self.domain
            && doc.domain.as_deref() != Some(want_domain.as_str())
        {
            return false;
        }
        if let Some(ref want_scope) = self.scope
            && doc.scope.as_deref() != Some(want_scope.as_str())
        {
            return false;
        }
        if let Some(ref want_library) = self.library
            && doc.library.as_deref() != Some(want_library.as_str())
        {
            return false;
        }
        if let Some(ref want_ver) = self.version
            && !want_ver.matches_doc_range(doc.version_range.as_deref())
        {
            return false;
        }
        if let Some(min_auth) = self.authority_min
            && doc.authority_tier < min_auth
        {
            return false;
        }
        if !self.doc_types.is_empty()
            && !self
                .doc_types
                .iter()
                .any(|dt| dt.eq_ignore_ascii_case(&doc.doc_type))
        {
            return false;
        }
        if !self.tags.is_empty()
            && !self
                .tags
                .iter()
                .all(|req_t| doc.tags.iter().any(|t| t.eq_ignore_ascii_case(req_t)))
        {
            return false;
        }
        true
    }
}

/// Candidate chunk carried through Stages 1–5 with metadata, hydrated text, raw recall signals,
/// and embedding space tracking.
#[derive(Debug, Clone)]
struct CandidateChunk {
    chunk_id: String,
    doc_id: String,
    rel_path: String,
    parent_heading_id: Option<String>,
    chunk_idx: usize,
    section_path: String,
    line_start: usize,
    line_end: usize,
    chunk_hash: String,
    content_hash: String,
    l0_abstract: String,
    title: String,
    doc_type: String,
    library: Option<String>,
    version_range: Option<String>,
    status: DocStatus,
    superseded_by: Option<String>,
    trust_tier: TrustTier,
    privacy: PrivacyLevel,
    authority_tier: AuthorityTier,
    embedding_space_id: Option<String>,
    text: String,
    raw_bm25_score: f32,
    raw_vec_score: f32,
    ppr_mass: f32,
    lexical_coverage: f32,
    fused_score: f32,
    final_score: f32,
    from_cloud: bool,
}

impl CandidateChunk {
    fn from_manifest_and_doc(
        manifest: &CatalogChunkManifest,
        doc: &CatalogDocument,
        text: String,
    ) -> Self {
        Self {
            chunk_id: manifest.chunk_id.clone(),
            doc_id: doc.doc_id.clone(),
            rel_path: doc.rel_path.clone(),
            parent_heading_id: manifest.parent_heading_id.clone(),
            chunk_idx: manifest.chunk_idx,
            section_path: manifest.section_breadcrumb.clone(),
            line_start: manifest.line_start,
            line_end: manifest.line_end,
            chunk_hash: manifest.chunk_hash.clone(),
            content_hash: doc.content_hash.clone(),
            l0_abstract: doc.l0_abstract.clone(),
            title: doc.title.clone(),
            doc_type: doc.doc_type.clone(),
            library: doc.library.clone(),
            version_range: doc.version_range.clone(),
            status: doc.status,
            superseded_by: doc.superseded_by.clone(),
            trust_tier: doc.trust_tier,
            privacy: doc.privacy,
            authority_tier: doc.authority_tier,
            embedding_space_id: manifest.embedding_space_id.clone(),
            text,
            raw_bm25_score: 0.0,
            raw_vec_score: 0.0,
            ppr_mass: 0.0,
            lexical_coverage: 0.0,
            fused_score: 0.0,
            final_score: 0.0,
            from_cloud: false,
        }
    }

    fn to_chunk_record(&self) -> ChunkRecord {
        let is_paper = self.rel_path.to_ascii_lowercase().starts_with("raw/");
        ChunkRecord {
            chunk_id: self.chunk_id.clone(),
            doc_id: self.doc_id.clone(),
            rel_path: self.rel_path.clone(),
            corpus_kind: if is_paper {
                CorpusKind::Paper
            } else {
                CorpusKind::Note
            },
            section_path: self.section_path.clone(),
            line_start: self.line_start,
            line_end: self.line_end,
            title_headings_tags: format!("{} {}", self.title, self.section_path),
            ident_tokens: pretokenize_identifiers(&self.text),
            prose: self.text.clone(),
            content_hash: self.chunk_hash.clone(),
            token_count: estimate_tokens(&self.text),
            status: self.status,
            trust_tier: self.trust_tier,
            privacy: self.privacy,
            valid_from_epoch: None,
            valid_until_epoch: None,
            is_atomic_block: false,
            is_pinned_callout: false,
        }
    }
}

pub(crate) fn sanitize_temporal_conflict(
    mut cf: TemporalConflict,
    is_visible: impl Fn(&str) -> bool,
) -> Option<TemporalConflict> {
    if !is_visible(&cf.path) {
        return None;
    }
    let mut redacted_sup = false;
    if let Some(ref sup) = cf.superseded_by
        && !is_visible(sup)
    {
        cf.superseded_by = None;
        redacted_sup = true;
    }
    let cleaned_reasons: Vec<&str> = cf
        .reason
        .split(';')
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .filter(|seg| {
            if let Some(target) = seg.strip_prefix("superseded_by=") {
                !redacted_sup && is_visible(target.trim())
            } else {
                true
            }
        })
        .collect();
    if cleaned_reasons.is_empty() {
        return None;
    }
    cf.reason = cleaned_reasons.join("; ");
    Some(cf)
}

/// Convert materialized [`CachedTemporalConflict`] rows into caller-safe [`TemporalConflict`] items
/// with zero O(N) table scans and mandatory live `privacy_fence` filtering.
pub(crate) fn materialize_visible_conflicts(
    cached: &[CachedTemporalConflict],
    catalog: &CatalogSqliteStore,
    fence: &LocalOnlyPrivacyFence,
    exclude_local_only: bool,
    include_proposed: bool,
) -> KbResult<Vec<TemporalConflict>> {
    if cached.is_empty() {
        return Ok(Vec::new());
    }
    let mut needed_doc_ids: HashSet<String> = HashSet::new();
    for c in cached {
        needed_doc_ids.insert(c.doc_a_id.clone());
        needed_doc_ids.insert(c.doc_b_id.clone());
    }
    let id_vec: Vec<String> = needed_doc_ids.into_iter().collect();
    let docs_by_id = catalog.get_documents_by_ids(&id_vec)?;

    let is_doc_visible = |doc: &CatalogDocument| -> bool {
        if is_forbidden_config_or_override_path(&doc.rel_path) {
            return false;
        }
        if exclude_local_only
            && (doc.privacy == PrivacyLevel::LocalOnly || fence.is_local_only(&doc.rel_path))
        {
            return false;
        }
        if !include_proposed
            && (doc.status == DocStatus::Proposed
                || doc.rel_path.to_ascii_lowercase().starts_with("proposed/"))
        {
            return false;
        }
        true
    };

    let mut out = Vec::new();
    for row in cached {
        if exclude_local_only && row.privacy_scope == PrivacyLevel::LocalOnly {
            continue;
        }
        let Some(doc_a) = docs_by_id.get(&row.doc_a_id) else {
            continue;
        };
        let Some(doc_b) = docs_by_id.get(&row.doc_b_id) else {
            continue;
        };
        if !is_doc_visible(doc_a) || !is_doc_visible(doc_b) {
            continue;
        }
        let superseded_by = if doc_a.superseded_by.is_some() {
            doc_a.superseded_by.clone()
        } else {
            Some(doc_b.rel_path.clone())
        };
        let valid_until = doc_a.valid_until_epoch.map(|ts| {
            chrono::DateTime::from_timestamp(ts, 0)
                .map(|dt| dt.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| ts.to_string())
        });
        let cf = TemporalConflict {
            path: doc_a.rel_path.clone(),
            status: doc_a.status.as_str().to_string(),
            superseded_by,
            valid_until,
            reason: format!("{}: {}", row.conflict_kind.as_str(), row.summary),
        };
        if let Some(clean) = sanitize_temporal_conflict(cf, |p| {
            !is_forbidden_config_or_override_path(p)
                && (!exclude_local_only || !fence.is_local_only(p))
        }) {
            out.push(clean);
        }
    }
    Ok(out)
}

/// Internal result of running Stages 0–4 + CRAG scoring, shared by Tier-1 `execute_search`
/// and legacy `execute_query`.
struct PipelineOutcome {
    candidates: Vec<CandidateChunk>,
    ppr_nodes: Vec<(kb_store::NodeMeta, f32)>,
    filter: CompiledQueryFilter,
    crag_verdict: CragVerdict,
    tier: String,
    reranker: String,
    cloud_rtts: u8,
    confidence_calibrated: bool,
    pending_outbox: usize,
    degraded: Option<String>,
    latency_ms: u64,
}

/// Execute the Phase 2 Tier-1 compact search pipeline (`kb_search`) with calibrated CRAG gating,
/// strict `include_deprecated` + bi-temporal `[valid_from, valid_until)` filtering, defense-in-depth
/// live privacy checks, structured OpenTelemetry spans, and `<= 1,100` token compact decision cards.
#[allow(clippy::too_many_arguments)]
pub async fn execute_search<S: SearchIndex + ?Sized>(
    req: &SearchRequest,
    caller: CallerContext,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    _spend: &Mutex<SpendLedger>,
    telemetry: &Mutex<TelemetryStore>,
    privacy_fence: Arc<LocalOnlyPrivacyFence>,
    record_redacted_queries: bool,
) -> KbResult<SearchResponse> {
    let session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let span = tracing::info_span!(
        "kb.search",
        "kb.tool" = "kb_search",
        "kb.session_id" = %session_id,
        "kb.crag_verdict" = tracing::field::Empty,
        "kb.tokens_returned" = tracing::field::Empty,
        "kb.latency_ms" = tracing::field::Empty,
        "kb.degraded_reason" = tracing::field::Empty,
    );

    async move {
        let qreq = req.to_query_request();
        let limit = req.limit.clamp(1, 15);
        let expand_top = req.expand_top.min(2);

        let outcome = execute_pipeline_core(
            &qreq,
            caller,
            config,
            catalog,
            search,
            graph,
            router,
            &privacy_fence,
            limit,
        )
        .await?;

        let resp = assemble_search_response(
            config,
            catalog,
            graph,
            req,
            &privacy_fence,
            &outcome,
            limit,
            expand_top,
        )?;

        let current_span = tracing::Span::current();
        current_span.record("kb.crag_verdict", resp.crag_verdict.as_str());
        current_span.record("kb.tokens_returned", resp.total_tokens as u64);
        current_span.record("kb.latency_ms", resp.latency_ms);
        if let Some(ref reason) = resp.degraded_reason {
            current_span.record("kb.degraded_reason", reason.as_str());
        }

        record_search_telemetry(
            catalog,
            telemetry,
            req,
            &resp,
            &session_id,
            record_redacted_queries,
        );
        Ok(resp)
    }
    .instrument(span)
    .await
}

/// Execute the full 6-stage retrieval pipeline returning legacy [`QueryResponse`] (`kb_query`).
#[allow(clippy::too_many_arguments)]
pub async fn execute_query<S: SearchIndex + ?Sized>(
    req: &QueryRequest,
    caller: CallerContext,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    _spend: &Mutex<SpendLedger>,
    telemetry: &Mutex<TelemetryStore>,
    privacy_fence: Arc<LocalOnlyPrivacyFence>,
) -> KbResult<QueryResponse> {
    let start = Instant::now();
    let limit = req.limit.clamp(1, 20);
    let token_budget = req.token_budget.clamp(256, 32_000);

    // Special Mode: PageIndex L1 Heading Tree (`mode = "tree"`)
    if req.mode == QueryMode::Tree {
        let filter = CompiledQueryFilter::build(req, caller, &privacy_fence)?;
        let pending_outbox = catalog.stats().pending_outbox_count;
        return execute_tree_mode(
            req,
            config,
            catalog,
            search,
            graph,
            router,
            telemetry,
            &privacy_fence,
            &filter,
            limit,
            token_budget,
            pending_outbox,
            start,
        )
        .await;
    }

    let outcome = execute_pipeline_core(
        req,
        caller,
        config,
        catalog,
        search,
        graph,
        router,
        &privacy_fence,
        limit,
    )
    .await?;

    let resp = assemble_response(
        config,
        catalog,
        graph,
        &req.query,
        &privacy_fence,
        &outcome.candidates,
        &outcome.ppr_nodes,
        &outcome.filter,
        limit,
        token_budget,
        QueryMeta {
            tier: outcome.tier,
            reranker: outcome.reranker,
            cloud_rtts: outcome.cloud_rtts,
            confidence_calibrated: outcome.confidence_calibrated,
            vec_pending_docs: outcome.pending_outbox,
            degraded: outcome.degraded,
            latency_ms: outcome.latency_ms,
            token_budget_used: 0,
        },
    )?;

    record_query_telemetry(catalog, telemetry, req, &resp, outcome.crag_verdict);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
async fn execute_pipeline_core<S: SearchIndex + ?Sized>(
    req: &QueryRequest,
    caller: CallerContext,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence: &Arc<LocalOnlyPrivacyFence>,
    limit: usize,
) -> KbResult<PipelineOutcome> {
    let start = Instant::now();
    let max_hops = req.max_hops.min(2);
    let filter = CompiledQueryFilter::build(req, caller, privacy_fence)?;

    // O(1) atomic stats snapshot (ZERO SQLite COUNT queries!)
    let cat_stats = catalog.stats();
    let pending_outbox = cat_stats.pending_outbox_count;

    // =========================================================================
    // Stage 0: Deterministic Pre-Router (<2 ms, ZERO embedding)
    // =========================================================================
    if req.mode == QueryMode::Auto {
        let exact_cands = detect_stage0_exact_match(
            req.query.trim(),
            config,
            catalog,
            search,
            &filter,
            privacy_fence,
        )
        .instrument(tracing::info_span!("kb.stage0_exact"))
        .await?;
        if !exact_cands.is_empty() {
            return Ok(PipelineOutcome {
                candidates: exact_cands,
                ppr_nodes: Vec::new(),
                filter,
                crag_verdict: CragVerdict::High,
                tier: "tier0_exact".to_string(),
                reranker: "deterministic_exact".to_string(),
                cloud_rtts: 0,
                confidence_calibrated: true,
                pending_outbox,
                degraded: None,
                latency_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    // =========================================================================
    // Lexical-Only Fast Path (`mode = "lexical"` — ZERO embedding / ZERO cloud)
    // =========================================================================
    if req.mode == QueryMode::Lexical {
        let queries = collect_query_list(req);
        let mut bm25_arms: Vec<Vec<(String, String, f32)>> = Vec::new();
        let mut raw_bm25_scores: HashMap<String, f32> = HashMap::new();
        for q in &queries {
            let fts_q = build_fts_query_text(q);
            if fts_q.is_empty() {
                continue;
            }
            let hits = search
                .search_fts(&fts_q, &filter.index_filter, (limit * 4).max(32))
                .await?;
            let mut arm: Vec<(String, String, f32)> = Vec::with_capacity(hits.len());
            for h in hits {
                if filter.exclude_local_only && privacy_fence.is_local_only(&h.rel_path) {
                    continue;
                }
                let entry = raw_bm25_scores.entry(h.chunk_id.clone()).or_insert(0.0);
                if h.score > *entry {
                    *entry = h.score;
                }
                arm.push((h.chunk_id, h.doc_id, h.score));
            }
            if !arm.is_empty() {
                bm25_arms.push(arm);
            }
        }

        let fused_scores = fuse_arms(
            &bm25_arms,
            &[],
            config.ranking.fusion_mode,
            config.ranking.convex_alpha,
        );
        let mut cands = hydrate_and_filter_candidates(
            config,
            catalog,
            search,
            &fused_scores,
            &HashMap::new(),
            &raw_bm25_scores,
            &HashMap::new(),
            &HashMap::new(),
            &filter,
            privacy_fence,
            limit * 2,
        )
        .await?;

        let query_sig = QuerySignal::parse(&req.query);
        let any_strong_lex = cands.iter().any(|c| {
            let (cov, exact_id) = query_sig.score_candidate(c);
            c.raw_bm25_score > 0.0 && (cov >= 0.35 || exact_id)
        });
        for c in &mut cands {
            let (cov, exact_id) = query_sig.score_candidate(c);
            c.lexical_coverage = cov;
            c.final_score = compute_deterministic_calibrated_score(
                c,
                cov,
                exact_id,
                any_strong_lex,
                filter.as_of_epoch.is_none(),
            );
        }
        cands.sort_by(|a, b| cmp_score_desc(a.final_score, b.final_score));

        let top1_score = cands.first().map(|c| c.final_score).unwrap_or(0.0);
        let crag_verdict = if cands.is_empty() {
            CragVerdict::None
        } else {
            config.ranking.classify_crag(top1_score)
        };

        return Ok(PipelineOutcome {
            candidates: cands,
            ppr_nodes: Vec::new(),
            filter,
            crag_verdict,
            tier: "tier0_lexical".to_string(),
            reranker: "lancedb_bm25f".to_string(),
            cloud_rtts: 0,
            confidence_calibrated: false,
            pending_outbox,
            degraded: None,
            latency_ms: start.elapsed().as_millis() as u64,
        });
    }

    // =========================================================================
    // Stage 1: Concurrent Filtered Hybrid Recall (`tokio::join!`)
    // =========================================================================
    let queries = collect_query_list(req);
    let query_privacy = if req.local_only {
        PrivacyLevel::LocalOnly
    } else {
        PrivacyLevel::Standard
    };
    let oversample = if filter.index_filter.needs_post_filter_oversampling() {
        64
    } else {
        48
    };

    let fts_fut = async {
        let mut arms: Vec<Vec<(String, String, f32)>> = Vec::new();
        let mut raw_scores: HashMap<String, f32> = HashMap::new();
        for q in &queries {
            let fts_q = build_fts_query_text(q);
            if fts_q.is_empty() {
                continue;
            }
            let hits = search
                .search_fts(&fts_q, &filter.index_filter, oversample)
                .await?;
            let mut arm: Vec<(String, String, f32)> = Vec::with_capacity(hits.len());
            for h in hits {
                if filter.exclude_local_only && privacy_fence.is_local_only(&h.rel_path) {
                    continue;
                }
                let entry = raw_scores.entry(h.chunk_id.clone()).or_insert(0.0);
                if h.score > *entry {
                    *entry = h.score;
                }
                arm.push((h.chunk_id, h.doc_id, h.score));
            }
            if !arm.is_empty() {
                arms.push(arm);
            }
        }
        Ok::<_, KbError>((arms, raw_scores))
    };

    let vec_fut = async {
        let mut arms: Vec<Vec<(String, String, f32)>> = Vec::new();
        let mut raw_scores: HashMap<String, f32> = HashMap::new();
        let mut chunk_spaces: HashMap<String, String> = HashMap::new();
        let mut degraded_embed: Option<String> = None;

        if queries.is_empty() {
            return Ok::<_, KbError>((arms, raw_scores, chunk_spaces, degraded_embed));
        }

        match router
            .embedder()
            .embed_texts(&queries, true, query_privacy, None)
            .await
        {
            Ok(routed) => {
                let primary_space = routed.embedding_space_id.clone();
                for qv in &routed.vectors {
                    let hits = search
                        .search_vec(&primary_space, qv, &filter.index_filter, oversample, false)
                        .await?;
                    let mut arm = Vec::with_capacity(hits.len());
                    for h in hits {
                        if filter.exclude_local_only && privacy_fence.is_local_only(&h.rel_path) {
                            continue;
                        }
                        chunk_spaces.insert(h.chunk_id.clone(), h.embedding_space_id.clone());
                        let entry = raw_scores.entry(h.chunk_id.clone()).or_insert(0.0);
                        if h.score > *entry {
                            *entry = h.score;
                        }
                        arm.push((h.chunk_id, h.doc_id, h.score));
                    }
                    if !arm.is_empty() {
                        arms.push(arm);
                    }
                }

                // Multi-space LocalCli support (Profile C2): when local_only docs live in a
                // distinct local vector space, also query the local space for LocalCli callers.
                let local_space = router
                    .embedder()
                    .active_embedding_space_id(PrivacyLevel::LocalOnly);
                if !filter.exclude_local_only
                    && local_space != primary_space
                    && let Ok(local_routed) = router
                        .embedder()
                        .embed_texts(&queries, true, PrivacyLevel::LocalOnly, None)
                        .await
                {
                    for qv in &local_routed.vectors {
                        if let Ok(hits) = search
                            .search_vec(
                                &local_routed.embedding_space_id,
                                qv,
                                &filter.index_filter,
                                oversample,
                                false,
                            )
                            .await
                        {
                            let mut arm = Vec::with_capacity(hits.len());
                            for h in hits {
                                chunk_spaces
                                    .insert(h.chunk_id.clone(), h.embedding_space_id.clone());
                                let entry = raw_scores.entry(h.chunk_id.clone()).or_insert(0.0);
                                if h.score > *entry {
                                    *entry = h.score;
                                }
                                arm.push((h.chunk_id, h.doc_id, h.score));
                            }
                            if !arm.is_empty() {
                                arms.push(arm);
                            }
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "query embedding unavailable; falling back to BM25F + graph");
                degraded_embed = Some(format!("embedder_unavailable: {err}"));
            }
        }

        Ok((arms, raw_scores, chunk_spaces, degraded_embed))
    };

    let ((bm25_arms, raw_bm25_scores), (vec_arms, raw_vec_scores, chunk_spaces, degraded_embed)) =
        async { tokio::try_join!(fts_fut, vec_fut) }
            .instrument(tracing::info_span!("kb.stage1_hybrid_recall"))
            .await?;

    // =========================================================================
    // Stage 2: Distribution-Aware Score Fusion (DBSF / Tuned Convex Combination)
    // =========================================================================
    let mut fused_scores = tracing::info_span!("kb.stage2_fusion").in_scope(|| {
        fuse_arms(
            &bm25_arms,
            &vec_arms,
            config.ranking.fusion_mode,
            config.ranking.convex_alpha,
        )
    });

    // =========================================================================
    // Stage 3: Lock-Free Sparse Push-PPR (`graph_csr`, O(1/(alpha * epsilon)))
    // =========================================================================
    let snap = graph.snapshot();
    let mut ppr_nodes = Vec::new();
    let mut ppr_chunk_boosts: HashMap<String, f32> = HashMap::new();

    if max_hops > 0 && !fused_scores.is_empty() {
        let _ppr_span = tracing::info_span!("kb.stage3_push_ppr").entered();
        let mut top_seed_ids: Vec<(String, f32)> =
            fused_scores.iter().map(|(k, &v)| (k.clone(), v)).collect();
        top_seed_ids.sort_by(|a, b| cmp_score_desc(a.1, b.1));
        top_seed_ids.truncate(8);

        let seed_chunk_ids: Vec<String> = top_seed_ids.iter().map(|(id, _)| id.clone()).collect();
        let seed_manifests = catalog.get_chunk_manifests(&seed_chunk_ids)?;
        let seed_doc_ids: Vec<String> = seed_manifests
            .values()
            .map(|m| m.doc_id.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let seed_docs = catalog.get_documents_by_ids(&seed_doc_ids)?;

        let mut ppr_seeds: Vec<(NodeId, f32)> = Vec::new();
        for (rank, (cid, score)) in top_seed_ids.iter().take(6).enumerate() {
            let w = score.max(0.1) / ((rank + 1) as f32);
            if let Some(m) = seed_manifests.get(cid)
                && let Some(doc) = seed_docs.get(&m.doc_id)
                && filter.matches_doc(doc, privacy_fence)
            {
                if let Some(id) = snap.get_node_id(&format!("doc:{}", doc.rel_path)) {
                    ppr_seeds.push((id, w));
                }
                if let Some(id) = snap.get_node_id(&format!("chunk:{cid}")) {
                    ppr_seeds.push((id, w * 0.7));
                }
            }
        }

        if !ppr_seeds.is_empty() {
            let exclude_priv = filter.exclude_local_only;
            let include_prop = filter.include_proposed;
            let fence_ref = privacy_fence;
            ppr_nodes = snap.sparse_push_ppr_filtered(
                &ppr_seeds,
                filter.as_of_epoch,
                config.ranking.ppr_alpha,
                config.ranking.ppr_epsilon,
                40,
                |node| {
                    let path_opt = node.path.as_deref().or_else(|| {
                        if node.kind == NodeKind::Document {
                            node.key.strip_prefix("doc:")
                        } else {
                            None
                        }
                    });
                    if let Some(p) = path_opt {
                        if is_forbidden_config_or_override_path(p) {
                            return false;
                        }
                        if exclude_priv && fence_ref.is_local_only(p) {
                            return false;
                        }
                        if !include_prop && p.to_ascii_lowercase().starts_with("proposed/") {
                            return false;
                        }
                    }
                    true
                },
                |edge: &CsrEdge| {
                    if let Some(ref src_doc) = edge.source_doc_path {
                        if matches!(src_doc.as_str(), "_git_cochange" | "_synonymy") {
                            return true;
                        }
                        if is_forbidden_config_or_override_path(src_doc) {
                            return false;
                        }
                        if exclude_priv && fence_ref.is_local_only(src_doc) {
                            return false;
                        }
                        if !include_prop && src_doc.to_ascii_lowercase().starts_with("proposed/") {
                            return false;
                        }
                    }
                    true
                },
            );

            // Inject up to 8 graph-connected candidate chunks (strictly filtered by `matches_doc`!)
            let mut injected = 0usize;
            for (node, mass) in &ppr_nodes {
                if node.kind == NodeKind::Chunk
                    && let Some(cid) = node.key.strip_prefix("chunk:")
                {
                    if let Ok(Some(manifest)) = catalog.get_chunk_manifest(cid)
                        && let Ok(Some(doc)) = catalog.get_document_by_id(&manifest.doc_id)
                        && filter.matches_doc(&doc, privacy_fence)
                    {
                        *ppr_chunk_boosts.entry(cid.to_string()).or_insert(0.0) += *mass;
                        if !fused_scores.contains_key(cid) && injected < 8 {
                            fused_scores.insert(cid.to_string(), (*mass * 0.45).min(0.65));
                            injected += 1;
                        }
                    }
                } else if node.kind == NodeKind::Document
                    && let Some(ref rel) = node.path
                {
                    if filter.exclude_local_only && privacy_fence.is_local_only(rel) {
                        continue;
                    }
                    if let Ok(Some(doc)) = catalog.get_document_by_path(rel)
                        && filter.matches_doc(&doc, privacy_fence)
                    {
                        for ch in catalog.list_doc_chunks(&doc.doc_id)?.into_iter().take(2) {
                            *ppr_chunk_boosts.entry(ch.chunk_id.clone()).or_insert(0.0) +=
                                *mass * 0.85;
                            if !fused_scores.contains_key(&ch.chunk_id) && injected < 8 {
                                fused_scores.insert(ch.chunk_id, (*mass * 0.40).min(0.60));
                                injected += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply bounded PPR mass prior (`+ppr_boost_weight * ppr_mass`).
    for (cid, mass) in &ppr_chunk_boosts {
        if let Some(score) = fused_scores.get_mut(cid) {
            *score = (*score + config.ranking.ppr_boost_weight * mass).clamp(0.0, 1.5);
        }
    }

    // Hydrate top-32..40 candidate chunks + enforce exact Rust taxonomy/semver/privacy/temporal filters
    let mut candidates = hydrate_and_filter_candidates(
        config,
        catalog,
        search,
        &fused_scores,
        &chunk_spaces,
        &raw_bm25_scores,
        &raw_vec_scores,
        &ppr_chunk_boosts,
        &filter,
        privacy_fence,
        STAGE4_RERANK_TOP_K.max(limit * 2),
    )
    .await?;

    let query_sig = QuerySignal::parse(&req.query);
    let any_strong_lex = candidates.iter().any(|c| {
        let (cov, exact_id) = query_sig.score_candidate(c);
        c.raw_bm25_score > 0.0 && (cov >= 0.35 || exact_id)
    });

    for cand in &mut candidates {
        let (cov, exact_id) = query_sig.score_candidate(cand);
        cand.lexical_coverage = cov;
        let det_score = compute_deterministic_calibrated_score(
            cand,
            cov,
            exact_id,
            any_strong_lex,
            filter.as_of_epoch.is_none(),
        );
        let mut adjusted = cand.fused_score + cand.authority_tier.prior_boost();
        if filter.as_of_epoch.is_none()
            && matches!(cand.status, DocStatus::Deprecated | DocStatus::Superseded)
        {
            adjusted -= 0.25;
        }
        cand.fused_score = adjusted.clamp(0.0, 1.5);
        cand.final_score = det_score;
    }
    candidates.sort_by(|a, b| {
        cmp_score_desc(a.final_score, b.final_score)
            .then_with(|| cmp_score_desc(a.fused_score, b.fused_score))
    });
    candidates.truncate(STAGE4_RERANK_TOP_K);

    // =========================================================================
    // Stage 4: Mandatory Live Privacy Gate + Neural Stage-2 Reranking (`PolicyRouter`)
    //          + Space-Safe Semantic Dedup + Sibling Span Coalescing
    // =========================================================================
    // Defense-in-depth live privacy re-check right before Stage-4 cloud/local rerank!
    if filter.exclude_local_only {
        candidates.retain(|c| {
            c.privacy != PrivacyLevel::LocalOnly && !privacy_fence.is_local_only(&c.rel_path)
        });
    }
    for c in &mut candidates {
        c.privacy = privacy_fence.effective_privacy(&c.rel_path, c.privacy);
    }

    let rerank_cands: Vec<RerankCandidate> = candidates
        .iter()
        .map(|c| RerankCandidate {
            chunk_id: c.chunk_id.clone(),
            doc_id: c.doc_id.clone(),
            rel_path: c.rel_path.clone(),
            section_path: c.section_path.clone(),
            text: c.text.clone(),
            prior_score: c.fused_score,
            status: c.status,
            trust_tier: c.trust_tier,
            privacy: c.privacy,
        })
        .collect();

    let mut reranker_label = "none".to_string();
    let mut confidence_calibrated = false;
    let mut cloud_rtts: u8 = 0;
    let mut degraded = degraded_embed;

    if !rerank_cands.is_empty() {
        let rerank_outcome = router
            .reranker()
            .rerank_or_degrade(
                &req.query,
                query_privacy,
                &rerank_cands,
                Some(STAGE4_RERANK_TOP_K),
            )
            .instrument(tracing::info_span!("kb.stage4_rerank"))
            .await?;

        reranker_label = rerank_outcome.reranker;
        if let Some(reason) = rerank_outcome.degraded_reason
            && degraded.is_none()
        {
            degraded = Some(reason);
        }

        if !rerank_outcome.scores.is_empty() {
            confidence_calibrated = true;
            if rerank_outcome.tier == InferenceTier::TierCVoyageHybrid
                || rerank_outcome.scores.iter().any(|s| s.from_cloud)
            {
                cloud_rtts = 1;
            }
            let score_map: HashMap<&str, (f32, bool)> = rerank_outcome
                .scores
                .iter()
                .map(|s| (s.chunk_id.as_str(), (s.score, s.from_cloud)))
                .collect();
            for cand in &mut candidates {
                if let Some(&(s, from_cloud)) = score_map.get(cand.chunk_id.as_str()) {
                    let mut final_s = s + (cand.authority_tier.prior_boost() * 0.25);
                    if filter.as_of_epoch.is_none()
                        && matches!(cand.status, DocStatus::Deprecated | DocStatus::Superseded)
                    {
                        final_s -= 0.20;
                    }
                    cand.final_score = final_s.clamp(0.0, 1.0);
                    cand.from_cloud = from_cloud;
                }
            }
        }
    }

    candidates.sort_by(|a, b| cmp_score_desc(a.final_score, b.final_score));

    // Space-safe semantic deduplication (`cosine > 0.88` within identical `embedding_space_id`;
    // token Jaccard overlap `> 0.88` across distinct spaces) + sibling span coalescing.
    let deduped = space_safe_semantic_dedup(search, candidates).await;
    let coalesced = coalesce_sibling_spans(deduped);

    // =========================================================================
    // Stage 5: Calibrated CRAG Confidence Gate
    // =========================================================================
    let top1_score = coalesced.first().map(|c| c.final_score).unwrap_or(0.0);
    let crag_verdict = if coalesced.is_empty() {
        CragVerdict::None
    } else {
        config.ranking.classify_crag(top1_score)
    };

    let tier_label = if cloud_rtts > 0 {
        "tier1_cloud_hybrid".to_string()
    } else if max_hops > 0 && !ppr_nodes.is_empty() {
        "tier1_hybrid_ppr".to_string()
    } else {
        "tier1_local_hybrid".to_string()
    };

    Ok(PipelineOutcome {
        candidates: coalesced,
        ppr_nodes,
        filter,
        crag_verdict,
        tier: tier_label,
        reranker: reranker_label,
        cloud_rtts,
        confidence_calibrated,
        pending_outbox,
        degraded,
        latency_ms: start.elapsed().as_millis() as u64,
    })
}

/// Pre-rerank hybrid DBSF + sparse push-PPR recall used by the benchmark/eval harness to
/// measure genuine Stage-2 neural reranker NDCG lift.
#[allow(clippy::too_many_arguments)]
pub async fn recall_hybrid_rrf<S: SearchIndex + ?Sized>(
    req: &QueryRequest,
    caller: CallerContext,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    privacy_fence: Arc<LocalOnlyPrivacyFence>,
) -> KbResult<Vec<(ChunkRecord, f32)>> {
    let filter = CompiledQueryFilter::build(req, caller, &privacy_fence)?;
    let query_privacy = if req.local_only {
        PrivacyLevel::LocalOnly
    } else {
        PrivacyLevel::Standard
    };

    let fts_q = build_fts_query_text(&req.query);
    let mut bm25_arms = Vec::new();
    if !fts_q.is_empty() {
        let fts_hits = search.search_fts(&fts_q, &filter.index_filter, 32).await?;
        let arm: Vec<(String, String, f32)> = fts_hits
            .into_iter()
            .filter(|h| !filter.exclude_local_only || !privacy_fence.is_local_only(&h.rel_path))
            .map(|h| (h.chunk_id, h.doc_id, h.score))
            .collect();
        if !arm.is_empty() {
            bm25_arms.push(arm);
        }
    }

    let mut vec_arms = Vec::new();
    let mut chunk_spaces = HashMap::new();
    if !req.query.trim().is_empty()
        && let Ok(routed) = router
            .embedder()
            .embed_texts(std::slice::from_ref(&req.query), true, query_privacy, None)
            .await
        && let Some(qv) = routed.vectors.first()
    {
        let vec_hits = search
            .search_vec(
                &routed.embedding_space_id,
                qv,
                &filter.index_filter,
                32,
                false,
            )
            .await?;
        let mut arm = Vec::with_capacity(vec_hits.len());
        for h in vec_hits {
            if filter.exclude_local_only && privacy_fence.is_local_only(&h.rel_path) {
                continue;
            }
            chunk_spaces.insert(h.chunk_id.clone(), h.embedding_space_id);
            arm.push((h.chunk_id, h.doc_id, h.score));
        }
        if !arm.is_empty() {
            vec_arms.push(arm);
        }
    }

    let mut fused = fuse_arms(
        &bm25_arms,
        &vec_arms,
        config.ranking.fusion_mode,
        config.ranking.convex_alpha,
    );

    if req.max_hops > 0 && !fused.is_empty() {
        let snap = graph.snapshot();
        let mut ordered: Vec<(String, f32)> = fused.iter().map(|(k, &v)| (k.clone(), v)).collect();
        ordered.sort_by(|a, b| cmp_score_desc(a.1, b.1));
        let seed_cids: Vec<String> = ordered.iter().take(6).map(|(id, _)| id.clone()).collect();
        let manifests = catalog.get_chunk_manifests(&seed_cids)?;
        let doc_ids: Vec<String> = manifests.values().map(|m| m.doc_id.clone()).collect();
        let docs = catalog.get_documents_by_ids(&doc_ids)?;
        let mut seeds = Vec::new();
        for (rank, cid) in seed_cids.iter().enumerate() {
            if let Some(m) = manifests.get(cid)
                && let Some(d) = docs.get(&m.doc_id)
                && let Some(nid) = snap.get_node_id(&format!("doc:{}", d.rel_path))
            {
                seeds.push((nid, 1.0 / ((rank + 1) as f32)));
            }
        }
        if !seeds.is_empty() {
            for (node, mass) in snap.sparse_push_ppr(
                &seeds,
                filter.as_of_epoch,
                config.ranking.ppr_alpha,
                config.ranking.ppr_epsilon,
                25,
            ) {
                if node.kind == NodeKind::Chunk
                    && let Some(cid) = node.key.strip_prefix("chunk:")
                    && let Some(s) = fused.get_mut(cid)
                {
                    *s += config.ranking.ppr_boost_weight * mass;
                }
            }
        }
    }

    let limit = req.limit.clamp(1, 20);
    let cands = hydrate_and_filter_candidates(
        config,
        catalog,
        search,
        &fused,
        &chunk_spaces,
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &filter,
        &privacy_fence,
        limit,
    )
    .await?;

    Ok(cands
        .into_iter()
        .take(limit)
        .map(|c| {
            let s = c.fused_score;
            (c.to_chunk_record(), s)
        })
        .collect())
}

// =============================================================================
// Tree Mode (`mode = "tree"` — PageIndex L1 Heading Selection via PolicyRouter)
// =============================================================================

#[allow(clippy::too_many_arguments)]
async fn execute_tree_mode<S: SearchIndex + ?Sized>(
    req: &QueryRequest,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    graph: &LiveGraph,
    router: &PolicyRouter,
    telemetry: &Mutex<TelemetryStore>,
    privacy_fence: &Arc<LocalOnlyPrivacyFence>,
    filter: &CompiledQueryFilter,
    limit: usize,
    token_budget: usize,
    pending_outbox: usize,
    start: Instant,
) -> KbResult<QueryResponse> {
    let mut candidate_docs: Vec<CatalogDocument> = Vec::new();
    let mut seen_doc_ids: HashSet<String> = HashSet::new();

    let fts_q = build_fts_query_text(&req.query);
    if !fts_q.is_empty() {
        let fts_hits = search.search_fts(&fts_q, &filter.index_filter, 32).await?;
        let hit_doc_ids: Vec<String> = fts_hits
            .iter()
            .map(|h| h.doc_id.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let docs_map = catalog.get_documents_by_ids(&hit_doc_ids)?;
        for h in &fts_hits {
            if seen_doc_ids.insert(h.doc_id.clone())
                && let Some(doc) = docs_map.get(&h.doc_id)
                && filter.matches_doc(doc, privacy_fence)
            {
                candidate_docs.push(doc.clone());
                if candidate_docs.len() >= 4 {
                    break;
                }
            }
        }
    }

    if candidate_docs.is_empty() {
        for doc in catalog.list_all_documents()? {
            if filter.matches_doc(&doc, privacy_fence) && seen_doc_ids.insert(doc.doc_id.clone()) {
                candidate_docs.push(doc);
                if candidate_docs.len() >= 4 {
                    break;
                }
            }
        }
    }

    // Prefer long documents (>= 4K tokens) when available, otherwise use top matching docs.
    let long_only: Vec<CatalogDocument> = candidate_docs
        .iter()
        .filter(|d| d.token_count >= 4000)
        .cloned()
        .collect();
    let target_docs = if !long_only.is_empty() {
        long_only
    } else {
        candidate_docs
    };

    let q_tokens: HashSet<String> = req
        .query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2)
        .map(str::to_string)
        .collect();

    let mut chosen: Vec<CandidateChunk> = Vec::new();
    let mut file_cache: HashMap<String, CachedDiskFile> = HashMap::new();
    let mut seen_chunks: HashSet<String> = HashSet::new();

    for doc in target_docs.into_iter().take(2) {
        let headings = catalog.list_doc_headings(&doc.doc_id)?;
        let chunks = catalog.list_doc_chunks(&doc.doc_id)?;
        if headings.is_empty() || chunks.is_empty() {
            continue;
        }

        let mut scored_headings: Vec<(&kb_store::CatalogHeading, f32)> = headings
            .iter()
            .map(|h| {
                let hay = format!("{} {}", h.title, h.breadcrumb).to_ascii_lowercase();
                let hits = q_tokens
                    .iter()
                    .filter(|tok| hay.contains(tok.as_str()))
                    .count();
                let sc = if q_tokens.is_empty() {
                    0.5
                } else {
                    (hits as f32) / (q_tokens.len() as f32)
                };
                (h, sc)
            })
            .collect();
        scored_headings.sort_by(|a, b| cmp_score_desc(a.1, b.1));

        for (h, sc) in scored_headings.into_iter().take(limit) {
            if sc <= 0.0 && !q_tokens.is_empty() {
                continue;
            }
            if let Some(m) = chunks.iter().find(|c| {
                c.parent_heading_id.as_deref() == Some(h.section_id.as_str())
                    || (c.line_start <= h.line_end && c.line_end >= h.line_start)
            }) && seen_chunks.insert(m.chunk_id.clone())
            {
                let text = match read_chunk_text_from_disk(
                    &config.vault_root,
                    &doc,
                    m,
                    filter.exclude_local_only,
                    privacy_fence,
                    &mut file_cache,
                ) {
                    DiskChunkRead::Text(t) => t,
                    DiskChunkRead::Unavailable => format!("{}\n{}", h.breadcrumb, doc.l0_abstract),
                    DiskChunkRead::PrivacyBlocked => continue,
                };
                let mut cand = CandidateChunk::from_manifest_and_doc(m, &doc, text);
                cand.fused_score = sc;
                cand.final_score = sc;
                chosen.push(cand);
            }
        }
    }

    // Optionally apply neural reranking on the selected tree sections (strictly respecting privacy).
    let mut reranker_label = "pageindex_l1_tree".to_string();
    let mut degraded: Option<String> = None;
    let mut cloud_rtts = 0u8;
    let mut calibrated = false;

    if !chosen.is_empty() {
        let query_privacy = if req.local_only {
            PrivacyLevel::LocalOnly
        } else {
            PrivacyLevel::Standard
        };
        let r_cands: Vec<RerankCandidate> = chosen
            .iter()
            .map(|c| RerankCandidate {
                chunk_id: c.chunk_id.clone(),
                doc_id: c.doc_id.clone(),
                rel_path: c.rel_path.clone(),
                section_path: c.section_path.clone(),
                text: c.text.clone(),
                prior_score: c.fused_score,
                status: c.status,
                trust_tier: c.trust_tier,
                privacy: privacy_fence.effective_privacy(&c.rel_path, c.privacy),
            })
            .collect();
        let rr = router
            .reranker()
            .rerank_or_degrade(&req.query, query_privacy, &r_cands, Some(limit))
            .await?;
        if !rr.scores.is_empty() {
            reranker_label = format!("{}:pageindex", rr.reranker);
            calibrated = true;
            if rr.scores.iter().any(|s| s.from_cloud) {
                cloud_rtts = 1;
            }
            let smap: HashMap<&str, f32> = rr
                .scores
                .iter()
                .map(|s| (s.chunk_id.as_str(), s.score))
                .collect();
            for c in &mut chosen {
                if let Some(&s) = smap.get(c.chunk_id.as_str()) {
                    c.final_score = s;
                }
            }
        } else {
            degraded = rr.degraded_reason;
        }
    }

    chosen.sort_by(|a, b| cmp_score_desc(a.final_score, b.final_score));

    let resp = assemble_response(
        config,
        catalog,
        graph,
        &req.query,
        privacy_fence,
        &chosen,
        &[],
        filter,
        limit,
        token_budget,
        QueryMeta {
            tier: "tier1_pageindex_tree".to_string(),
            reranker: reranker_label,
            cloud_rtts,
            confidence_calibrated: calibrated,
            vec_pending_docs: pending_outbox,
            degraded,
            latency_ms: start.elapsed().as_millis() as u64,
            token_budget_used: 0,
        },
    )?;

    let crag = if chosen.is_empty() {
        CragVerdict::None
    } else {
        config.ranking.classify_crag(chosen[0].final_score)
    };
    record_query_telemetry(catalog, telemetry, req, &resp, crag);
    Ok(resp)
}

// =============================================================================
// Stage 0 Exact Match, Fusion (DBSF / Convex), Hydration, Dedup & Assembly
// =============================================================================

async fn detect_stage0_exact_match<S: SearchIndex + ?Sized>(
    query: &str,
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    filter: &CompiledQueryFilter,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> KbResult<Vec<CandidateChunk>> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }

    let mut target_doc: Option<CatalogDocument> = None;

    // 1. Exact `[[wikilink]]`
    if q.starts_with("[[") && q.ends_with("]]") {
        let inner = q.trim_start_matches("[[").trim_end_matches("]]").trim();
        for cand in [
            inner.to_string(),
            format!("{inner}.md"),
            format!("wiki/{inner}.md"),
            format!("wiki/{inner}"),
        ] {
            if let Some(doc) = catalog.get_document_by_path(&cand)?
                && filter.matches_doc(&doc, privacy_fence)
            {
                target_doc = Some(doc);
                break;
            }
        }
    }

    // 2. Exact vault relative document path
    if target_doc.is_none()
        && (q.contains('/')
            || q.ends_with(".md")
            || q.ends_with(".markdown")
            || q.ends_with(".txt"))
        && !q.contains(' ')
        && let Some(doc) = catalog.get_document_by_path(q)?
        && filter.matches_doc(&doc, privacy_fence)
    {
        target_doc = Some(doc);
    }

    // 3. Exact canonical doc ID (`ADR-042`, `RFC-019`, `PM-007`) — single token without whitespace.
    if target_doc.is_none() && looks_like_canonical_doc_id(q) {
        let lower_id = q.to_ascii_lowercase();
        for cand in [
            format!("wiki/{lower_id}.md"),
            format!("{lower_id}.md"),
            format!("wiki/adrs/{lower_id}.md"),
            format!("wiki/rfcs/{lower_id}.md"),
        ] {
            if let Some(doc) = catalog.get_document_by_path(&cand)?
                && filter.matches_doc(&doc, privacy_fence)
            {
                target_doc = Some(doc);
                break;
            }
        }
    }

    let Some(doc) = target_doc else {
        return Ok(Vec::new());
    };

    let manifests = catalog.list_doc_chunks(&doc.doc_id)?;
    let mut file_cache: HashMap<String, CachedDiskFile> = HashMap::new();
    let mut missing_ids = Vec::new();
    let mut raw_texts: HashMap<String, String> = HashMap::new();

    for m in &manifests {
        match read_chunk_text_from_disk(
            &config.vault_root,
            &doc,
            m,
            filter.exclude_local_only,
            privacy_fence,
            &mut file_cache,
        ) {
            DiskChunkRead::Text(txt) => {
                raw_texts.insert(m.chunk_id.clone(), txt);
            }
            DiskChunkRead::Unavailable => {
                missing_ids.push(m.chunk_id.clone());
            }
            DiskChunkRead::PrivacyBlocked => {
                // Fail-closed: on-disk file was edited to local_only or swapped to an escaping symlink!
                return Ok(Vec::new());
            }
        }
    }
    if !missing_ids.is_empty()
        && let Ok(bodies) = search.fetch_fts_bodies(&missing_ids).await
    {
        raw_texts.extend(bodies);
    }

    let out = manifests
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let text = raw_texts
                .remove(&m.chunk_id)
                .unwrap_or_else(|| doc.l0_abstract.clone());
            let mut c = CandidateChunk::from_manifest_and_doc(m, &doc, text);
            let s = (1.0 - (i as f32) * 0.03).max(0.5);
            c.raw_bm25_score = 10.0;
            c.lexical_coverage = 1.0;
            c.fused_score = s;
            c.final_score = s;
            c
        })
        .collect();
    Ok(out)
}

fn looks_like_canonical_doc_id(q: &str) -> bool {
    if q.contains(char::is_whitespace) || q.len() < 4 || q.len() > 24 {
        return false;
    }
    let Some((prefix, num)) = q.split_once('-') else {
        return false;
    };
    (2..=6).contains(&prefix.len())
        && prefix.chars().all(|c| c.is_ascii_alphabetic())
        && !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit())
}

fn collect_query_list(req: &QueryRequest) -> Vec<String> {
    let mut queries = Vec::with_capacity(1 + req.subqueries.len().min(4));
    if !req.query.trim().is_empty() {
        queries.push(req.query.trim().to_string());
    }
    for sq in req.subqueries.iter().take(4) {
        let t = sq.trim();
        if !t.is_empty() {
            queries.push(t.to_string());
        }
    }
    queries
}

/// Sanitize punctuation-heavy queries for LanceDB `CombinedFieldsQuery` BM25F and append
/// deduplicated compound identifier tokens from `pretokenize_identifiers`.
pub(crate) fn build_fts_query_text(raw: &str) -> String {
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for token in raw.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | '*' | ':' | '@'
            )
    }) {
        let clean =
            token.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.');
        if clean.chars().any(char::is_alphanumeric) {
            let lc = clean.to_ascii_lowercase();
            if seen.insert(lc) {
                terms.push(clean.to_string());
            }
        }
    }

    let extra_idents = pretokenize_identifiers(raw);
    for tok in extra_idents.split_whitespace() {
        let lc = tok.to_ascii_lowercase();
        if seen.insert(lc) {
            terms.push(tok.to_string());
        }
    }

    terms.join(" ")
}

/// Distribution-Based Score Fusion (**DBSF**, $\mu \pm 3\sigma$) or **Convex Combination**
/// combining BM25F lexical arms and dense ANN arms.
pub(crate) fn fuse_arms(
    bm25_arms: &[Vec<(String, String, f32)>],
    vec_arms: &[Vec<(String, String, f32)>],
    mode: FusionMode,
    convex_alpha: f32,
) -> HashMap<String, f32> {
    let bm25_norm = collapse_and_normalize_arms(bm25_arms, mode);
    let vec_norm = collapse_and_normalize_arms(vec_arms, mode);

    let mut all_ids: HashSet<&str> = HashSet::with_capacity(bm25_norm.len() + vec_norm.len());
    for k in bm25_norm.keys() {
        all_ids.insert(k.as_str());
    }
    for k in vec_norm.keys() {
        all_ids.insert(k.as_str());
    }

    let has_bm25 = !bm25_norm.is_empty();
    let has_vec = !vec_norm.is_empty();
    let alpha = convex_alpha.clamp(0.0, 1.0);

    let mut fused = HashMap::with_capacity(all_ids.len());
    for cid in all_ids {
        let sb = bm25_norm.get(cid).copied().unwrap_or(0.0);
        let sv = vec_norm.get(cid).copied().unwrap_or(0.0);
        let score = match (has_vec, has_bm25) {
            (true, true) => match mode {
                FusionMode::Dbsf => 0.5 * sv + 0.5 * sb,
                FusionMode::Convex => alpha * sv + (1.0 - alpha) * sb,
            },
            (true, false) => sv,
            (false, true) => sb,
            (false, false) => 0.0,
        };
        fused.insert(cid.to_string(), score.clamp(0.0, 1.0));
    }
    fused
}

fn collapse_and_normalize_arms(
    arms: &[Vec<(String, String, f32)>],
    mode: FusionMode,
) -> HashMap<String, f32> {
    let mut best_by_chunk: HashMap<String, f32> = HashMap::new();
    for arm in arms {
        if arm.is_empty() {
            continue;
        }
        let norm_arm = normalize_single_arm(arm, mode);
        for (cid, s) in norm_arm {
            let entry = best_by_chunk.entry(cid).or_insert(0.0);
            if s > *entry {
                *entry = s;
            }
        }
    }
    best_by_chunk
}

fn normalize_single_arm(arm: &[(String, String, f32)], mode: FusionMode) -> Vec<(String, f32)> {
    let finite: Vec<(&str, f32)> = arm
        .iter()
        .filter(|(_, _, s)| s.is_finite())
        .map(|(cid, _, s)| (cid.as_str(), *s))
        .collect();
    if finite.is_empty() {
        return Vec::new();
    }
    if finite.len() == 1 {
        return vec![(finite[0].0.to_string(), 1.0)];
    }

    match mode {
        FusionMode::Dbsf => {
            let n = finite.len() as f64;
            let mean: f64 = finite.iter().map(|(_, s)| *s as f64).sum::<f64>() / n;
            let var: f64 = finite
                .iter()
                .map(|(_, s)| {
                    let d = (*s as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let sigma = var.sqrt();
            if sigma < 1e-6 {
                return rank_fallback(&finite);
            }
            let lo = mean - 3.0 * sigma;
            let span = 6.0 * sigma;
            finite
                .into_iter()
                .map(|(cid, s)| {
                    let norm = (((s as f64) - lo) / span).clamp(0.0, 1.0) as f32;
                    (cid.to_string(), norm)
                })
                .collect()
        }
        FusionMode::Convex => {
            let min_s = finite.iter().map(|(_, s)| *s).fold(f32::INFINITY, f32::min);
            let max_s = finite
                .iter()
                .map(|(_, s)| *s)
                .fold(f32::NEG_INFINITY, f32::max);
            let span = max_s - min_s;
            if span < 1e-6 {
                return rank_fallback(&finite);
            }
            finite
                .into_iter()
                .map(|(cid, s)| (cid.to_string(), ((s - min_s) / span).clamp(0.0, 1.0)))
                .collect()
        }
    }
}

fn rank_fallback(items: &[(&str, f32)]) -> Vec<(String, f32)> {
    let n = items.len().max(1) as f32;
    items
        .iter()
        .enumerate()
        .map(|(idx, (cid, _))| {
            let score = (1.0 - (idx as f32) / (n + 1.0)).clamp(0.1, 1.0);
            ((*cid).to_string(), score)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_and_filter_candidates<S: SearchIndex + ?Sized>(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    search: &S,
    fused_scores: &HashMap<String, f32>,
    chunk_spaces: &HashMap<String, String>,
    raw_bm25_scores: &HashMap<String, f32>,
    raw_vec_scores: &HashMap<String, f32>,
    ppr_chunk_boosts: &HashMap<String, f32>,
    filter: &CompiledQueryFilter,
    privacy_fence: &LocalOnlyPrivacyFence,
    max_candidates: usize,
) -> KbResult<Vec<CandidateChunk>> {
    if fused_scores.is_empty() {
        return Ok(Vec::new());
    }

    let mut ranked_ids: Vec<(String, f32)> =
        fused_scores.iter().map(|(k, &v)| (k.clone(), v)).collect();
    ranked_ids.sort_by(|a, b| cmp_score_desc(a.1, b.1).then_with(|| a.0.cmp(&b.0)));
    // Fetch a generous window before post-filtering so exact semver/tag filters keep full recall.
    let fetch_cap = max_candidates.saturating_mul(3).max(64);
    ranked_ids.truncate(fetch_cap);

    let cids: Vec<String> = ranked_ids.iter().map(|(id, _)| id.clone()).collect();
    let manifests = catalog.get_chunk_manifests(&cids)?;
    let doc_ids: Vec<String> = manifests
        .values()
        .map(|m| m.doc_id.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let docs = catalog.get_documents_by_ids(&doc_ids)?;

    let mut file_cache: HashMap<String, CachedDiskFile> = HashMap::new();
    let mut pre_hydrated: Vec<(CatalogChunkManifest, CatalogDocument, f32, Option<String>)> =
        Vec::new();
    let mut missing_body_ids: Vec<String> = Vec::new();

    for (cid, score) in ranked_ids {
        let Some(manifest) = manifests.get(&cid) else {
            continue;
        };
        let Some(doc) = docs.get(&manifest.doc_id) else {
            continue;
        };
        if !filter.matches_doc(doc, privacy_fence) {
            continue;
        }
        let disk_txt = match read_chunk_text_from_disk(
            &config.vault_root,
            doc,
            manifest,
            filter.exclude_local_only,
            privacy_fence,
            &mut file_cache,
        ) {
            DiskChunkRead::Text(t) => Some(t),
            DiskChunkRead::Unavailable => {
                missing_body_ids.push(cid.clone());
                None
            }
            DiskChunkRead::PrivacyBlocked => {
                // Drop candidate completely — NEVER fall back to FTS body or l0_abstract!
                continue;
            }
        };
        pre_hydrated.push((manifest.clone(), doc.clone(), score, disk_txt));
        if pre_hydrated.len() >= max_candidates {
            break;
        }
    }

    let mut fts_bodies = if !missing_body_ids.is_empty() {
        search
            .fetch_fts_bodies(&missing_body_ids)
            .await
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let mut out = Vec::with_capacity(pre_hydrated.len());
    for (manifest, doc, score, disk_txt) in pre_hydrated {
        let text = disk_txt
            .or_else(|| fts_bodies.remove(&manifest.chunk_id))
            .unwrap_or_else(|| doc.l0_abstract.clone());
        let mut cand = CandidateChunk::from_manifest_and_doc(&manifest, &doc, text);
        cand.fused_score = score;
        cand.final_score = score;
        cand.raw_bm25_score = raw_bm25_scores
            .get(&manifest.chunk_id)
            .copied()
            .unwrap_or(0.0);
        cand.raw_vec_score = raw_vec_scores
            .get(&manifest.chunk_id)
            .copied()
            .unwrap_or(0.0);
        cand.ppr_mass = ppr_chunk_boosts
            .get(&manifest.chunk_id)
            .copied()
            .unwrap_or(0.0);
        if let Some(sp) = chunk_spaces.get(&manifest.chunk_id) {
            cand.embedding_space_id = Some(sp.clone());
        }
        out.push(cand);
    }
    Ok(out)
}

enum CachedDiskFile {
    Allowed(String),
    Missing,
    PrivacyBlocked,
}

enum DiskChunkRead {
    Text(String),
    Unavailable,
    PrivacyBlocked,
}

/// Read chunk text from canonical Markdown on disk via exact `(byte_start..byte_end)` slice
/// (falling back to 1-based `line_start..=line_end`), caching each file once per query.
///
/// Enforces vault symlink containment (`resolve_vault_path` + `canonical_vault_rel_path`) and,
/// when `exclude_local_only` is true, live `privacy_fence` + fail-closed on-disk frontmatter
/// privacy verification — returning [`DiskChunkRead::PrivacyBlocked`] so callers drop the
/// candidate instead of falling back to cached FTS text or `l0_abstract`.
fn read_chunk_text_from_disk(
    vault_root: &Path,
    doc: &CatalogDocument,
    manifest: &CatalogChunkManifest,
    exclude_local_only: bool,
    privacy_fence: &LocalOnlyPrivacyFence,
    file_cache: &mut HashMap<String, CachedDiskFile>,
) -> DiskChunkRead {
    if exclude_local_only
        && (privacy_fence.is_local_only(&doc.rel_path)
            || is_forbidden_config_or_override_path(&doc.rel_path)
            || validate_mcp_read_path(&doc.rel_path).is_err())
    {
        return DiskChunkRead::PrivacyBlocked;
    }

    if !file_cache.contains_key(&doc.rel_path) {
        let state = match resolve_vault_path(vault_root, &doc.rel_path) {
            Ok(abs) => {
                if !abs.is_file() {
                    CachedDiskFile::Missing
                } else {
                    match canonical_vault_rel_path(vault_root, &abs) {
                        Ok(canon_rel) => {
                            if exclude_local_only
                                && (privacy_fence.is_local_only(&canon_rel)
                                    || is_forbidden_config_or_override_path(&canon_rel)
                                    || validate_mcp_read_path(&canon_rel).is_err())
                            {
                                CachedDiskFile::PrivacyBlocked
                            } else {
                                match std::fs::read_to_string(&abs) {
                                    Ok(content) => {
                                        if exclude_local_only
                                            && split_frontmatter(&content).0.is_some()
                                        {
                                            match parse_frontmatter(&content) {
                                                Ok((fm, _))
                                                    if fm.effective_privacy()
                                                        == PrivacyLevel::LocalOnly =>
                                                {
                                                    CachedDiskFile::PrivacyBlocked
                                                }
                                                Ok(_) => CachedDiskFile::Allowed(content),
                                                Err(_) => CachedDiskFile::PrivacyBlocked,
                                            }
                                        } else {
                                            CachedDiskFile::Allowed(content)
                                        }
                                    }
                                    Err(_) => CachedDiskFile::Missing,
                                }
                            }
                        }
                        Err(_) => CachedDiskFile::PrivacyBlocked,
                    }
                }
            }
            Err(KbError::InvalidPath { .. } | KbError::PrivacyBlocked { .. }) => {
                CachedDiskFile::PrivacyBlocked
            }
            Err(_) => CachedDiskFile::Missing,
        };
        file_cache.insert(doc.rel_path.clone(), state);
    }

    let raw = match file_cache.get(&doc.rel_path) {
        Some(CachedDiskFile::Allowed(s)) => s,
        Some(CachedDiskFile::PrivacyBlocked) => return DiskChunkRead::PrivacyBlocked,
        Some(CachedDiskFile::Missing) | None => return DiskChunkRead::Unavailable,
    };

    let body = if manifest.byte_end > manifest.byte_start
        && manifest.byte_end <= raw.len()
        && raw.is_char_boundary(manifest.byte_start)
        && raw.is_char_boundary(manifest.byte_end)
    {
        raw[manifest.byte_start..manifest.byte_end]
            .trim()
            .to_string()
    } else {
        let lines: Vec<&str> = raw.lines().collect();
        let s = manifest.line_start.saturating_sub(1).min(lines.len());
        let e = manifest.line_end.min(lines.len()).max(s);
        lines[s..e].join("\n").trim().to_string()
    };

    if body.is_empty() {
        return DiskChunkRead::Unavailable;
    }
    if manifest.section_breadcrumb.is_empty() {
        DiskChunkRead::Text(body)
    } else {
        DiskChunkRead::Text(format!(
            "[{} | {}] {} > {}\n\n{}",
            doc.doc_type,
            doc.status.as_str(),
            doc.title,
            manifest.section_breadcrumb,
            body
        ))
    }
}

/// Stage-4 Space-Safe Semantic Deduplication (Blueprint §2.5):
/// - Fetches dense vectors ONLY for top-K candidates grouped by `embedding_space_id`.
/// - Drops any candidate with `cosine > 0.88` to a higher-ranked hit in the **SAME** space.
/// - Across **DISTINCT** embedding spaces (e.g. Profile C2 cloud + local), NEVER compares raw
///   vectors across spaces; falls back to normalized token Jaccard overlap `> 0.88`.
async fn space_safe_semantic_dedup<S: SearchIndex + ?Sized>(
    search: &S,
    candidates: Vec<CandidateChunk>,
) -> Vec<CandidateChunk> {
    if candidates.len() <= 1 {
        return candidates;
    }

    let mut ids_by_space: HashMap<String, Vec<String>> = HashMap::new();
    for c in &candidates {
        if let Some(ref sp) = c.embedding_space_id {
            ids_by_space
                .entry(sp.clone())
                .or_default()
                .push(c.chunk_id.clone());
        }
    }

    let mut vecs_by_space: HashMap<String, HashMap<String, Vec<f32>>> = HashMap::new();
    for (sp, ids) in ids_by_space {
        if let Ok(fetched) = search.fetch_vectors(&sp, &ids).await
            && !fetched.is_empty()
        {
            vecs_by_space.insert(sp, fetched);
        }
    }

    let mut kept: Vec<CandidateChunk> = Vec::with_capacity(candidates.len());
    let mut kept_tokens: Vec<HashSet<String>> = Vec::with_capacity(candidates.len());

    for cand in candidates {
        let cand_vec = cand
            .embedding_space_id
            .as_deref()
            .and_then(|sp| vecs_by_space.get(sp))
            .and_then(|m| m.get(&cand.chunk_id));
        let cand_toks = token_set_for_jaccard(&cand.text);

        let mut is_dup = false;
        for (idx, prev) in kept.iter().enumerate() {
            // Never deduplicate adjacent sibling chunks in the same heading — those are
            // coalesced cleanly into one span in `coalesce_sibling_spans`!
            if prev.doc_id == cand.doc_id
                && prev.parent_heading_id.is_some()
                && prev.parent_heading_id == cand.parent_heading_id
                && prev.chunk_idx.abs_diff(cand.chunk_idx) == 1
            {
                continue;
            }

            let same_space = prev.embedding_space_id.is_some()
                && prev.embedding_space_id == cand.embedding_space_id;
            if same_space {
                let prev_vec = prev
                    .embedding_space_id
                    .as_deref()
                    .and_then(|sp| vecs_by_space.get(sp))
                    .and_then(|m| m.get(&prev.chunk_id));
                if let (Some(va), Some(vb)) = (prev_vec, cand_vec)
                    && va.len() == vb.len()
                    && !va.is_empty()
                {
                    if cosine_f32(va, vb) > SEMANTIC_DEDUP_THRESHOLD {
                        is_dup = true;
                        break;
                    }
                    continue;
                }
            }

            if token_jaccard(&kept_tokens[idx], &cand_toks) > SEMANTIC_DEDUP_THRESHOLD {
                is_dup = true;
                break;
            }
        }

        if !is_dup {
            kept.push(cand);
            kept_tokens.push(cand_toks);
        }
    }

    kept
}

fn token_set_for_jaccard(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 3)
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn token_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = (a.len() + b.len()) as f32 - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Merge adjacent sibling chunks sharing the same `(doc_id, parent_heading_id)` into one
/// clean contiguous span.
fn coalesce_sibling_spans(candidates: Vec<CandidateChunk>) -> Vec<CandidateChunk> {
    let mut out: Vec<CandidateChunk> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if let Some(existing) = out.iter_mut().find(|prev| {
            prev.doc_id == cand.doc_id
                && prev.parent_heading_id.is_some()
                && prev.parent_heading_id == cand.parent_heading_id
                && (prev.chunk_idx.abs_diff(cand.chunk_idx) == 1
                    || (prev.line_start <= cand.line_end.saturating_add(2)
                        && cand.line_start <= prev.line_end.saturating_add(2)))
        }) {
            if cand.line_start < existing.line_start {
                existing.line_start = cand.line_start;
                existing.text = format!("{}\n\n{}", cand.text, existing.text);
            } else {
                existing.line_end = existing.line_end.max(cand.line_end);
                existing.text = format!("{}\n\n{}", existing.text, cand.text);
            }
            existing.raw_bm25_score = existing.raw_bm25_score.max(cand.raw_bm25_score);
            existing.raw_vec_score = existing.raw_vec_score.max(cand.raw_vec_score);
            existing.ppr_mass = existing.ppr_mass.max(cand.ppr_mass);
            existing.lexical_coverage = existing.lexical_coverage.max(cand.lexical_coverage);
            existing.final_score = existing.final_score.max(cand.final_score);
        } else {
            out.push(cand);
        }
    }
    out
}

fn fit_content_to_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    let out = truncate_to_token_budget(text, max_tokens);
    if estimate_tokens(&out) <= max_tokens {
        return out;
    }
    let mut budget = max_tokens.saturating_sub(1);
    while budget > 0 {
        let cand = truncate_to_token_budget(text, budget);
        if estimate_tokens(&cand) <= max_tokens {
            return cand;
        }
        budget = (budget * 3 / 4).min(budget - 1);
    }
    let mut end = max_tokens.saturating_mul(4).min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

#[allow(clippy::too_many_arguments)]
fn assemble_response(
    _config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    _query: &str,
    privacy_fence: &LocalOnlyPrivacyFence,
    candidates: &[CandidateChunk],
    ppr_nodes: &[(kb_store::NodeMeta, f32)],
    filter: &CompiledQueryFilter,
    limit: usize,
    token_budget: usize,
    mut meta: QueryMeta,
) -> KbResult<QueryResponse> {
    let mut hits = Vec::new();
    let mut returned_paths: HashSet<String> = HashSet::new();
    let mut returned_doc_ids: Vec<String> = Vec::new();
    let mut seen_returned_doc_ids: HashSet<String> = HashSet::new();
    let mut used_tokens = 0usize;

    for cand in candidates {
        if hits.len() >= limit {
            break;
        }
        let remaining = token_budget.saturating_sub(used_tokens);
        if remaining == 0 {
            break;
        }
        // Final mandatory defense-in-depth live privacy check before MCP output!
        if filter.exclude_local_only
            && (cand.privacy == PrivacyLevel::LocalOnly
                || privacy_fence.is_local_only(&cand.rel_path))
        {
            continue;
        }

        let idx = hits.len();
        let l0 = if !cand.l0_abstract.is_empty() {
            cand.l0_abstract.clone()
        } else {
            truncate_to_token_budget(&cand.text, 40)
        };

        let status_banner = match cand.status {
            DocStatus::Superseded => {
                let target = cand
                    .superseded_by
                    .as_deref()
                    .filter(|p| !filter.exclude_local_only || !privacy_fence.is_local_only(p))
                    .unwrap_or("a newer active document");
                Some(format!("[SUPERSEDED BY {target}]\n"))
            }
            DocStatus::Deprecated => Some("[DEPRECATED]\n".to_string()),
            _ => None,
        };

        let body_with_banner = match status_banner {
            Some(ref b) => format!("{b}{}", cand.text),
            None => cand.text.clone(),
        };

        let (level, content) = if idx < 3 && remaining >= 120 {
            let max_t = (remaining / (3 - idx).max(1)).clamp(120, remaining);
            ("L2", fit_content_to_budget(&body_with_banner, max_t))
        } else if idx < 7 && remaining >= 60 {
            let max_t = 120.min(remaining);
            let formatted = format_l1_snippet(&cand.section_path, &body_with_banner, max_t);
            ("L1", fit_content_to_budget(&formatted, max_t))
        } else {
            let max_t = 60.min(remaining);
            ("L0", fit_content_to_budget(&l0, max_t))
        };

        used_tokens += estimate_tokens(&content);
        returned_paths.insert(cand.rel_path.clone());
        if seen_returned_doc_ids.insert(cand.doc_id.clone()) {
            returned_doc_ids.push(cand.doc_id.clone());
        }

        hits.push(QueryHit {
            chunk_id: cand.chunk_id.clone(),
            doc_id: cand.doc_id.clone(),
            path: cand.rel_path.clone(),
            section: cand.section_path.clone(),
            line_start: cand.line_start,
            line_end: cand.line_end,
            score: cand.final_score,
            disclosure_level: level.to_string(),
            l0_abstract: l0,
            content,
            trust_tier: cand.trust_tier.as_str().to_string(),
            status: cand.status.as_str().to_string(),
            hash: cand.content_hash.clone(),
            bimodal_variance: None,
            quarantined: false,
        });
    }

    // O(1) indexed lookup in `temporal_conflicts_cache` scoped strictly to returned doc_ids!
    let cached_conflicts =
        catalog.get_conflicts_for_doc_ids(&returned_doc_ids, filter.exclude_local_only)?;
    let conflicts = materialize_visible_conflicts(
        &cached_conflicts,
        catalog,
        privacy_fence,
        filter.exclude_local_only,
        filter.include_proposed,
    )?;

    // Compact Frontier Handles: <=5 `ppr_next`, <=5 `l1_toc` (strictly live privacy-filtered!)
    let snap = graph.snapshot();
    let mut doc_cache: HashMap<String, Option<CatalogDocument>> = HashMap::new();
    let mut is_frontier_path_allowed = |p: &str| -> bool {
        if privacy_fence.is_local_only(p) || is_forbidden_config_or_override_path(p) {
            return false;
        }
        let doc_opt = doc_cache
            .entry(p.to_string())
            .or_insert_with(|| catalog.get_document_by_path(p).ok().flatten())
            .clone();
        match doc_opt {
            Some(doc) => {
                doc.privacy != PrivacyLevel::LocalOnly && filter.matches_doc(&doc, privacy_fence)
            }
            None => {
                let lower = p.to_ascii_lowercase();
                !((!filter.include_proposed && lower.starts_with("proposed/"))
                    || (filter.trust_tier == Some(TrustTier::TrustedLocal)
                        && lower.starts_with("raw/")))
            }
        }
    };

    let mut ppr_next = Vec::new();
    for (node, score) in ppr_nodes {
        let candidate_path = node.path.as_deref().or_else(|| {
            if node.kind == NodeKind::Document {
                node.key.strip_prefix("doc:")
            } else {
                None
            }
        });
        if let Some(p) = candidate_path {
            if returned_paths.contains(p) || !is_frontier_path_allowed(p) {
                continue;
            }
        } else if node.kind == NodeKind::Chunk {
            let Some(cid) = node.key.strip_prefix("chunk:") else {
                continue;
            };
            let Ok(Some(manifest)) = catalog.get_chunk_manifest(cid) else {
                continue;
            };
            let Ok(Some(doc)) = catalog.get_document_by_id(&manifest.doc_id) else {
                continue;
            };
            if returned_paths.contains(&doc.rel_path) || !is_frontier_path_allowed(&doc.rel_path) {
                continue;
            }
        } else {
            let has_allowed_edge = snap.has_live_edge_matching(node.id, |edge: &CsrEdge| {
                let Some(ref src_doc) = edge.source_doc_path else {
                    return false;
                };
                if matches!(src_doc.as_str(), "_git_cochange" | "_synonymy") {
                    return false;
                }
                !privacy_fence.is_local_only(src_doc)
                    && !is_forbidden_config_or_override_path(src_doc)
                    && catalog
                        .get_document_by_path(src_doc)
                        .ok()
                        .flatten()
                        .is_some_and(|d| {
                            d.privacy != PrivacyLevel::LocalOnly
                                && filter.matches_doc(&d, privacy_fence)
                        })
            });
            if !has_allowed_edge {
                continue;
            }
        }

        ppr_next.push(FrontierPprNode {
            node_id: node.key.clone(),
            label: node.label.clone(),
            path: node.path.clone(),
            score: *score,
        });
        if ppr_next.len() >= 5 {
            break;
        }
    }

    // Build up to 5 L1 ToC stubs for long (>= 4K tokens) returned documents (O(1) PK lookups!).
    let mut l1_toc = Vec::new();
    let returned_docs_map = catalog.get_documents_by_ids(&returned_doc_ids)?;
    for doc_id in &returned_doc_ids {
        if let Some(doc) = returned_docs_map.get(doc_id)
            && doc.token_count >= 4000
            && doc.privacy != PrivacyLevel::LocalOnly
            && !privacy_fence.is_local_only(&doc.rel_path)
        {
            let headings = catalog.list_doc_headings(&doc.doc_id)?;
            if headings.is_empty() {
                continue;
            }
            let mut top_headings: Vec<String> = headings
                .iter()
                .filter(|h| h.level <= 2)
                .take(6)
                .map(|h| h.breadcrumb.clone())
                .collect();
            if top_headings.is_empty() {
                top_headings = headings.into_iter().take(6).map(|h| h.breadcrumb).collect();
            }
            l1_toc.push(FrontierTocStub {
                path: doc.rel_path.clone(),
                token_count: doc.token_count,
                top_headings,
            });
            if l1_toc.len() >= 5 {
                break;
            }
        }
    }

    meta.token_budget_used = used_tokens;
    Ok(QueryResponse {
        hits,
        conflicts,
        frontier: FrontierHandles { ppr_next, l1_toc },
        meta,
    })
}

fn format_l1_snippet(section_path: &str, prose: &str, max_tokens: usize) -> String {
    let section = section_path.trim();
    if section.is_empty() {
        return truncate_to_token_budget(prose, max_tokens);
    }
    let trimmed = prose.trim_start();
    let (first_line, rest) = match trimmed.split_once('\n') {
        Some((first, rest)) => (first.trim(), rest),
        None => (trimmed.trim(), ""),
    };
    if first_line.starts_with('[')
        && first_line.contains("] ")
        && (first_line.ends_with(&format!(" > {section}"))
            || first_line.ends_with(&format!("] {section}")))
    {
        return truncate_to_token_budget(trimmed, max_tokens);
    }
    let norm = parse_atx_heading(first_line)
        .map(|(level, title)| format!("{} {title}", "#".repeat(level as usize)));
    if first_line == section || norm.as_deref() == Some(section) {
        return truncate_to_token_budget(trimmed, max_tokens);
    }
    if let Some(ref heading) = norm
        && section
            .strip_suffix(heading.as_str())
            .is_some_and(|prefix| prefix.ends_with(" > "))
    {
        let body = rest.trim_start_matches(['\r', '\n']);
        if body.trim().is_empty() {
            return truncate_to_token_budget(section, max_tokens);
        }
        return truncate_to_token_budget(&format!("{section}\n{body}"), max_tokens);
    }
    truncate_to_token_budget(&format!("{section}\n{prose}"), max_tokens)
}

// =============================================================================
// Phase 2 Tier-1 Compact Search Assembly, Calibrated CRAG & Snippet Extraction
// =============================================================================

/// Informative query terms + distinctive technical identifiers extracted once per query.
struct QuerySignal {
    terms: Vec<String>,
    identifiers: Vec<String>,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "may", "might", "my", "no", "not", "of", "on", "or", "our", "out", "over", "should", "so",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "under", "up", "use", "used", "using", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
];

impl QuerySignal {
    fn parse(query: &str) -> Self {
        let mut terms: Vec<String> = Vec::new();
        let mut seen_terms: HashSet<String> = HashSet::new();
        let mut identifiers: Vec<String> = Vec::new();
        let mut seen_idents: HashSet<String> = HashSet::new();

        for raw_tok in query.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '?' | '!'
                )
        }) {
            let clean = raw_tok.trim_matches(|c: char| {
                !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.' | ':' | '/' | '@')
            });
            if clean.len() < 2 {
                continue;
            }
            if is_distinctive_identifier(clean) {
                let lc = clean.to_ascii_lowercase();
                if seen_idents.insert(lc.clone()) {
                    identifiers.push(lc);
                }
            }
        }

        let tokenized = tokenize_with_identifiers(query);
        for tok in tokenized.split_whitespace() {
            let lc = tok.to_ascii_lowercase();
            if lc.len() < 2 || STOPWORDS.contains(&lc.as_str()) {
                continue;
            }
            if seen_terms.insert(lc.clone()) {
                terms.push(lc);
            }
        }

        Self { terms, identifiers }
    }

    /// Return `(weighted_term_coverage in [0, 1], exact_identifier_hit)`.
    fn score_candidate(&self, cand: &CandidateChunk) -> (f32, bool) {
        if self.terms.is_empty() && self.identifiers.is_empty() {
            return (0.0, false);
        }
        let title_hdr = format!("{} {}", cand.title, cand.section_path).to_ascii_lowercase();
        let full_lower = format!("{title_hdr} {}", cand.text).to_ascii_lowercase();
        let cand_tokens: HashSet<String> = tokenize_with_identifiers(&full_lower)
            .split_whitespace()
            .map(str::to_string)
            .collect();

        let exact_ident_hit = self.identifiers.iter().any(|id| {
            full_lower.contains(id.as_str()) || cand_tokens.contains(id.as_str())
        });

        let mut total_weight = 0.0f32;
        let mut matched_weight = 0.0f32;

        for id in &self.identifiers {
            total_weight += 2.0;
            if full_lower.contains(id.as_str()) || cand_tokens.contains(id.as_str()) {
                matched_weight += 2.0;
            }
        }
        for term in &self.terms {
            let w = if term.len() >= 5 { 1.2 } else { 1.0 };
            total_weight += w;
            let in_title = title_hdr.contains(term.as_str());
            let in_body = cand_tokens.contains(term.as_str())
                || (term.len() >= 4 && full_lower.contains(term.as_str()));
            if in_title {
                matched_weight += w * 1.15;
            } else if in_body {
                matched_weight += w;
            }
        }

        let cov = if total_weight <= 0.0 {
            0.0
        } else {
            (matched_weight / total_weight).clamp(0.0, 1.0)
        };
        (cov, exact_ident_hit)
    }
}

fn is_distinctive_identifier(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    let has_digit = tok.chars().any(|c| c.is_ascii_digit());
    let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
    let all_upper_code = tok.len() >= 4
        && has_alpha
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_' || c == '-');
    let is_flag = tok.starts_with("--") && tok.len() >= 4;
    let has_code_punct = tok.contains('_') || tok.contains("::") || tok.contains('@');
    let has_internal_upper = tok.chars().skip(1).any(|c| c.is_ascii_uppercase())
        && tok.chars().any(|c| c.is_ascii_lowercase());
    let is_code_id = has_alpha && has_digit && (tok.contains('-') || tok.contains('.'));
    all_upper_code || is_flag || has_code_punct || has_internal_upper || is_code_id
}

/// Calibrate deterministic / degraded-reranker candidate confidence onto `[0.0, 1.0]` so:
/// - Strong in-domain hits (pinpoint identifiers, multi-term BM25F + dense matches) emit `high`/`medium`
///   (`>= 0.72` / `0.45..0.72`).
/// - Out-of-scope queries (zero BM25F hits + low hash/dense cosine, or incidental 1-word noise)
///   reliably emit `low`/`none` (`< 0.45` / `< 0.25`) for >= 0.90 Abstention Precision.
/// - Multi-hop PPR-connected neighbors preserve rankable scores when anchored by a relevant seed.
fn compute_deterministic_calibrated_score(
    cand: &CandidateChunk,
    term_cov: f32,
    exact_ident_hit: bool,
    seed_has_strong_lexical: bool,
    apply_deprecated_demotion: bool,
) -> f32 {
    let bm25_sig = if cand.raw_bm25_score > 0.0 {
        cand.raw_bm25_score / (cand.raw_bm25_score + 3.5)
    } else {
        0.0
    };
    let vec_sig = cand.raw_vec_score.clamp(0.0, 1.0);
    let auth_boost = cand.authority_tier.prior_boost();

    let mut score = if cand.raw_bm25_score > 0.0 && (term_cov >= 0.35 || exact_ident_hit) {
        let ident_bonus = if exact_ident_hit { 0.22 } else { 0.0 };
        0.46 * term_cov
            + 0.28 * bm25_sig
            + 0.16 * vec_sig
            + ident_bonus
            + 0.10 * cand.ppr_mass.min(1.0)
            + auth_boost
    } else if cand.raw_bm25_score > 0.0 {
        // Weak partial lexical overlap (e.g., 1 generic word out of an out-of-scope query):
        // cap strictly below the `medium` cutoff (0.45) so out-of-scope queries abstain cleanly.
        (0.55 * term_cov + 0.18 * vec_sig + 0.12 * bm25_sig * term_cov).min(0.42)
    } else if cand.ppr_mass > 0.0 && seed_has_strong_lexical {
        // Multi-hop graph-discovered neighbor anchored by a genuine high-confidence seed!
        let base = 0.42 * cand.ppr_mass.min(1.0) + 0.30 * vec_sig + 0.28 * term_cov + auth_boost;
        base.clamp(0.22, 0.70)
    } else if vec_sig >= 0.50 {
        // Strong neural semantic hit even without exact lexical keyword overlap.
        (0.76 * vec_sig + 0.24 * term_cov + auth_boost).clamp(0.0, 0.90)
    } else {
        // Pure noise / unrelated dense neighbor (e.g., DeterministicHashEmbedder low cosine).
        (0.65 * vec_sig + 0.35 * term_cov).clamp(0.0, 0.36)
    };

    if apply_deprecated_demotion
        && matches!(cand.status, DocStatus::Deprecated | DocStatus::Superseded)
    {
        score -= 0.22;
    }

    score.clamp(0.0, 0.99)
}

fn round_score4(score: f32) -> f32 {
    if !score.is_finite() {
        return 0.0;
    }
    (score * 10_000.0).round() / 10_000.0
}

fn build_crag_hint(verdict: CragVerdict, req: &SearchRequest, card_count: usize) -> Option<String> {
    if !verdict.is_weak() {
        return None;
    }
    let mut active_filters = Vec::new();
    if req.domain.is_some() {
        active_filters.push("domain");
    }
    if req.scope.is_some() {
        active_filters.push("scope");
    }
    if req.library.is_some() {
        active_filters.push("library");
    }
    if req.version.is_some() || req.version_range.is_some() {
        active_filters.push("version");
    }
    if !req.doc_types.is_empty() {
        active_filters.push("doc_types");
    }
    if req.authority_min.is_some() {
        active_filters.push("authority_min");
    }
    if req.as_of.is_some() {
        active_filters.push("as_of");
    }
    if !req.tags.is_empty() {
        active_filters.push("tags");
    }

    let filter_advice = if active_filters.is_empty() {
        "Try rephrasing with exact identifiers/error codes, checking `kb://standards/hot-core`, or consulting external docs/live codebase if this topic is out of vault scope."
            .to_string()
    } else {
        format!(
            "Active filters ({}) may be excluding matches; try relaxing filters or setting `include_deprecated=true` for historical context, or verify via external docs if out of vault scope.",
            active_filters.join(", ")
        )
    };

    let prefix = match verdict {
        CragVerdict::None => format!(
            "No confident vault match found ({card_count} weak/zero cards); abstain from relying on vault context."
        ),
        CragVerdict::Low => format!(
            "Low retrieval confidence ({card_count} weak card(s)); do not trust snippets blindly without verifying via `kb_outline`/`kb_read`."
        ),
        _ => return None,
    };
    Some(format!("{prefix} {filter_advice}"))
}

fn build_status_banner(
    status: DocStatus,
    superseded_by: Option<&str>,
    exclude_local_only: bool,
    privacy_fence: &LocalOnlyPrivacyFence,
) -> Option<String> {
    match status {
        DocStatus::Superseded => {
            let target = superseded_by
                .filter(|p| !exclude_local_only || !privacy_fence.is_local_only(p))
                .unwrap_or("a newer active document");
            Some(format!("[SUPERSEDED BY {target}]"))
        }
        DocStatus::Deprecated => Some("[DEPRECATED]".to_string()),
        _ => None,
    }
}

/// Strip synthetic `[doc_type | status] Title > Breadcrumb` prefix injected during chunk hydration
/// so compact `SearchCard.snippet` carries pure evidence tokens without duplicating structured fields.
fn strip_synthetic_breadcrumb_prefix(text: &str) -> &str {
    let trimmed = text.trim_start();
    if trimmed.starts_with('[')
        && let Some((first_line, rest)) = trimmed.split_once("\n\n")
        && first_line.contains(" | ")
        && first_line.contains("] ")
    {
        return rest.trim_start();
    }
    trimmed
}

/// Split a Markdown body into scorable spans for compact query-centered snippet extraction.
///
/// - Code fence lines and Markdown table rows remain atomic line spans (never split on `.`).
/// - Long single-line prose paragraphs are split into individual sentences (respecting inline
///   backticks, decimal/semver numbers, and common abbreviations) so a matching sentence 2+
///   inside a >48-token paragraph is NEVER chopped off by leading truncation!
fn split_body_into_snippet_spans(clean_body: &str, body_budget: usize) -> Vec<String> {
    let mut spans: Vec<String> = Vec::new();
    let mut in_fence = false;

    for raw_line in clean_body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.starts_with('|') || trimmed.starts_with('#') {
            spans.push(trimmed.to_string());
            continue;
        }

        // Split prose lines that exceed half of `body_budget` (or 24 tokens) into sentences so
        // symmetric expansion can pair matching sentences cleanly inside `body_budget`.
        if estimate_tokens(trimmed) > body_budget.min(24) {
            let sentences = split_prose_into_sentences(trimmed);
            if sentences.len() > 1 {
                spans.extend(sentences);
                continue;
            }
        }
        spans.push(trimmed.to_string());
    }

    spans
}

/// Split a single-line prose paragraph into sentences while avoiding false splits inside inline
/// backtick code spans (`` `foo.bar` ``), semver/decimal numbers (`3.13.0`, `0.72`), or common
/// abbreviations (`e.g.`, `i.e.`, `vs.`, `etc.`, `Dr.`, `Fig.`).
fn split_prose_into_sentences(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut in_backticks = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' {
            in_backticks = !in_backticks;
            i += 1;
            continue;
        }
        if !in_backticks && matches!(b, b'.' | b'!' | b'?') {
            // Skip optional closing quotes/parens right after sentence punctuation.
            let mut end_punct = i + 1;
            while end_punct < bytes.len()
                && matches!(bytes[end_punct], b'"' | b'\'' | b')' | b']')
            {
                end_punct += 1;
            }

            // Must be followed by whitespace and a plausible sentence starter (not inside decimals/paths).
            if end_punct < bytes.len() && bytes[end_punct].is_ascii_whitespace() {
                let mut next_non_ws = end_punct;
                while next_non_ws < bytes.len() && bytes[next_non_ws].is_ascii_whitespace() {
                    next_non_ws += 1;
                }
                if next_non_ws < bytes.len() {
                    let prefix_word = line[start..=i]
                        .rsplit_once(|c: char| c.is_whitespace() || c == '(' || c == '[')
                        .map_or(&line[start..=i], |(_, w)| w)
                        .to_ascii_lowercase();
                    let is_abbrev = matches!(
                        prefix_word.as_str(),
                        "e.g." | "i.e." | "vs." | "etc." | "dr." | "mr." | "ms." | "fig." | "no."
                            | "sec." | "cf." | "al."
                    );
                    let next_ch = line[next_non_ws..].chars().next().unwrap_or('a');
                    let looks_like_sentence_start = next_ch.is_uppercase()
                        || next_ch.is_ascii_digit()
                        || matches!(next_ch, '`' | '[' | '"' | '\'' | '(' | '*');
                    // Avoid splitting `1. Foo` numbered list marker at the very start of a line.
                    let is_list_num = b == b'.'
                        && line[start..i].trim().chars().all(|c| c.is_ascii_digit())
                        && !line[start..i].trim().is_empty();

                    if !is_abbrev && !is_list_num && looks_like_sentence_start {
                        let seg = line[start..end_punct].trim();
                        if !seg.is_empty() {
                            out.push(seg.to_string());
                        }
                        start = next_non_ws;
                        i = next_non_ws;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    let tail = line[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Score a single span for query identifier + informative term overlap.
fn score_snippet_span(span: &str, q_sig: &QuerySignal) -> f32 {
    let lower = span.to_ascii_lowercase();
    let mut sc = 0.0f32;
    for id in &q_sig.identifiers {
        if lower.contains(id.as_str()) {
            sc += 3.5;
        }
    }
    for term in &q_sig.terms {
        if lower.contains(term.as_str()) {
            sc += 1.0;
        }
    }
    if span.starts_with('#') && sc > 0.0 {
        sc *= 0.85;
    }
    sc
}

/// If an individual selected span still exceeds `body_budget` (e.g., an extra-long run-on
/// sentence or code line), slide a word window centered around the highest-scoring query match
/// instead of blindly truncating from byte 0.
fn center_long_span_around_query(span: &str, q_sig: &QuerySignal, body_budget: usize) -> String {
    if estimate_tokens(span) <= body_budget {
        return span.to_string();
    }
    let words: Vec<&str> = span.split_whitespace().collect();
    if words.is_empty() {
        return fit_content_to_budget(span, body_budget);
    }

    let mut anchor_idx: Option<usize> = None;
    let mut best_word_score = 0.0f32;
    for (idx, w) in words.iter().enumerate() {
        let lower = w.to_ascii_lowercase();
        let mut ws = 0.0f32;
        for id in &q_sig.identifiers {
            if lower.contains(id.as_str()) {
                ws += 3.5;
            }
        }
        for term in &q_sig.terms {
            if lower.contains(term.as_str()) {
                ws += 1.0;
            }
        }
        if ws > best_word_score {
            best_word_score = ws;
            anchor_idx = Some(idx);
        }
    }

    let Some(center) = anchor_idx else {
        return fit_content_to_budget(span, body_budget);
    };

    let mut lo = center;
    let mut hi = center;
    // Grow symmetrically around the anchor word (bias slightly forward so values after keys stay intact!).
    while lo > 0 || hi + 1 < words.len() {
        let mut grew = false;
        if hi + 1 < words.len() {
            let cand = words[lo..=hi + 1].join(" ");
            if estimate_tokens(&cand) <= body_budget {
                hi += 1;
                grew = true;
            }
        }
        if lo > 0 {
            let cand = words[lo - 1..=hi].join(" ");
            if estimate_tokens(&cand) <= body_budget {
                lo -= 1;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let joined = words[lo..=hi].join(" ");
    fit_content_to_budget(&joined, body_budget)
}

/// Extract a query-centered compact snippet (preserving status warning banners and technical
/// identifiers/code evidence) bounded strictly to `max_tokens`.
pub(crate) fn extract_compact_snippet(
    raw_text: &str,
    query: &str,
    status_banner: Option<&str>,
    max_tokens: usize,
) -> String {
    let clean_body = strip_synthetic_breadcrumb_prefix(raw_text);
    let banner_prefix = status_banner
        .map(|b| format!("{b} "))
        .unwrap_or_default();
    let banner_tokens = estimate_tokens(&banner_prefix);
    let body_budget = max_tokens.saturating_sub(banner_tokens);
    if body_budget == 0 {
        return fit_content_to_budget(&banner_prefix, max_tokens);
    }

    if estimate_tokens(clean_body) <= body_budget {
        return format!("{banner_prefix}{}", clean_body.trim());
    }

    let q_sig = QuerySignal::parse(query);
    let spans = split_body_into_snippet_spans(clean_body, body_budget);

    if spans.is_empty() {
        return format!(
            "{banner_prefix}{}",
            fit_content_to_budget(clean_body, body_budget)
        );
    }

    // Score each sentence/code/table span by query identifier + informative term overlap!
    let mut best_idx = 0usize;
    let mut best_span_score = -1.0f32;
    for (idx, span) in spans.iter().enumerate() {
        let sc = score_snippet_span(span, &q_sig);
        if sc > best_span_score {
            best_span_score = sc;
            best_idx = idx;
        }
    }

    // Expand symmetrically around `best_idx` while staying inside `body_budget`.
    let mut start = best_idx;
    let mut end = best_idx;
    let mut window = spans[best_idx].clone();
    while estimate_tokens(&window) < body_budget {
        let mut grew = false;
        if end + 1 < spans.len() {
            let cand = format!("{window} {}", spans[end + 1]);
            if estimate_tokens(&cand) <= body_budget {
                end += 1;
                window = cand;
                grew = true;
            }
        }
        if start > 0 {
            let cand = format!("{} {window}", spans[start - 1]);
            if estimate_tokens(&cand) <= body_budget {
                start -= 1;
                window = cand;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let fitted = center_long_span_around_query(&window, &q_sig, body_budget);
    format!("{banner_prefix}{fitted}")
}

fn match_candidate_heading<'a>(
    cand: &CandidateChunk,
    headings: &'a [CatalogHeading],
) -> Option<&'a CatalogHeading> {
    if let Some(ref pid) = cand.parent_heading_id
        && let Some(h) = headings.iter().find(|h| h.section_id == *pid)
    {
        return Some(h);
    }
    if !cand.section_path.is_empty()
        && let Some(h) = headings
            .iter()
            .find(|h| h.breadcrumb.eq_ignore_ascii_case(&cand.section_path))
    {
        return Some(h);
    }
    headings
        .iter()
        .filter(|h| h.line_start <= cand.line_start && h.line_end >= cand.line_start)
        .max_by_key(|h| h.level)
}

fn read_intact_heading_section(
    vault_root: &Path,
    rel_path: &str,
    heading: Option<&CatalogHeading>,
    fallback_text: &str,
    exclude_local_only: bool,
    privacy_fence: &LocalOnlyPrivacyFence,
    file_cache: &mut HashMap<String, Option<String>>,
) -> Option<String> {
    if exclude_local_only
        && (privacy_fence.is_local_only(rel_path)
            || is_forbidden_config_or_override_path(rel_path)
            || validate_mcp_read_path(rel_path).is_err())
    {
        return None;
    }

    let raw_opt: Option<&str> = if let Some(cached) = file_cache.get(rel_path) {
        cached.as_deref()
    } else {
        let loaded = (|| -> Option<String> {
            let abs = resolve_vault_path(vault_root, rel_path).ok()?;
            if !abs.is_file() {
                return None;
            }
            let canon_rel = canonical_vault_rel_path(vault_root, &abs).ok()?;
            if exclude_local_only
                && (privacy_fence.is_local_only(&canon_rel)
                    || is_forbidden_config_or_override_path(&canon_rel)
                    || validate_mcp_read_path(&canon_rel).is_err())
            {
                return None;
            }
            let content = std::fs::read_to_string(&abs).ok()?;
            if exclude_local_only && split_frontmatter(&content).0.is_some() {
                match parse_frontmatter(&content) {
                    Ok((fm, _)) if fm.effective_privacy() == PrivacyLevel::LocalOnly => return None,
                    Ok(_) => {}
                    Err(_) => return None, // fail closed on unparseable frontmatter
                }
            }
            Some(content)
        })();
        file_cache.insert(rel_path.to_string(), loaded);
        file_cache.get(rel_path).and_then(|o| o.as_deref())
    };

    // If an MCP call tried to expand a file that failed on-disk canonical/privacy checks, fail closed!
    let raw = raw_opt?;

    if let Some(h) = heading {
        if h.byte_end > h.byte_start
            && h.byte_end <= raw.len()
            && raw.is_char_boundary(h.byte_start)
            && raw.is_char_boundary(h.byte_end)
        {
            let slice = raw[h.byte_start..h.byte_end].trim();
            if !slice.is_empty() {
                return Some(fit_content_to_budget(slice, EXPANDED_SECTION_MAX_TOKENS));
            }
        }
        let all_lines: Vec<&str> = raw.lines().collect();
        let s = h.line_start.saturating_sub(1).min(all_lines.len());
        let e = h.line_end.min(all_lines.len()).max(s);
        let joined = all_lines[s..e].join("\n");
        if !joined.trim().is_empty() {
            return Some(fit_content_to_budget(
                joined.trim(),
                EXPANDED_SECTION_MAX_TOKENS,
            ));
        }
    }
    Some(fit_content_to_budget(
        strip_synthetic_breadcrumb_prefix(fallback_text),
        EXPANDED_SECTION_MAX_TOKENS,
    ))
}

#[allow(clippy::too_many_arguments)]
fn assemble_search_response(
    config: &KbConfig,
    catalog: &CatalogSqliteStore,
    graph: &LiveGraph,
    req: &SearchRequest,
    privacy_fence: &LocalOnlyPrivacyFence,
    outcome: &PipelineOutcome,
    limit: usize,
    expand_top: usize,
) -> KbResult<SearchResponse> {
    let _span = tracing::info_span!("kb.stage5_crag_assemble").entered();
    let filter = &outcome.filter;

    // Filter out pure zero-signal tail noise so compact cards preserve high Token IoU and low token cost.
    let mut filtered_cands: Vec<&CandidateChunk> = Vec::new();
    for cand in &outcome.candidates {
        // Final mandatory defense-in-depth live privacy check before MCP output!
        if filter.exclude_local_only
            && (cand.privacy == PrivacyLevel::LocalOnly
                || privacy_fence.is_local_only(&cand.rel_path))
        {
            continue;
        }
        // When abstaining (`CragVerdict::None`) with ultra-low noise score (< 0.14), omit bogus cards.
        if outcome.crag_verdict == CragVerdict::None && cand.final_score < 0.14 {
            continue;
        }
        // When we already have real hits, drop pure-noise tail candidates with zero lexical/PPR signal.
        if !filtered_cands.is_empty()
            && !outcome.confidence_calibrated
            && cand.raw_bm25_score <= 0.0
            && cand.ppr_mass <= 0.0
            && cand.lexical_coverage <= 0.0
            && cand.raw_vec_score < 0.22
        {
            continue;
        }
        filtered_cands.push(cand);
        if filtered_cands.len() >= limit {
            break;
        }
    }

    let mut headings_cache: HashMap<String, Vec<CatalogHeading>> = HashMap::new();
    let mut file_cache: HashMap<String, Option<String>> = HashMap::new();
    let mut cards: Vec<SearchCard> = Vec::with_capacity(filtered_cands.len());
    let mut returned_paths: HashSet<String> = HashSet::new();
    let mut returned_doc_ids: Vec<String> = Vec::new();
    let mut seen_returned_doc_ids: HashSet<String> = HashSet::new();

    for (idx, cand) in filtered_cands.iter().enumerate() {
        let doc_headings = headings_cache
            .entry(cand.doc_id.clone())
            .or_insert_with(|| catalog.list_doc_headings(&cand.doc_id).unwrap_or_default());
        let matched_heading = match_candidate_heading(cand, doc_headings);

        let section_id = matched_heading
            .map(|h| h.section_id.clone())
            .or_else(|| cand.parent_heading_id.clone())
            .unwrap_or_else(|| format!("{}#L{}", cand.doc_id, cand.line_start));
        let breadcrumb = matched_heading
            .map(|h| h.breadcrumb.clone())
            .filter(|b| !b.is_empty())
            .unwrap_or_else(|| {
                if cand.section_path.is_empty() {
                    cand.title.clone()
                } else {
                    cand.section_path.clone()
                }
            });
        let section_tokens = matched_heading
            .map(|h| h.token_count)
            .filter(|&t| t > 0)
            .unwrap_or_else(|| estimate_tokens(strip_synthetic_breadcrumb_prefix(&cand.text)));

        let safe_superseded_by = cand
            .superseded_by
            .as_deref()
            .filter(|p| {
                !filter.exclude_local_only
                    || (!privacy_fence.is_local_only(p)
                        && catalog
                            .resolve_doc_id_or_path(p)
                            .ok()
                            .flatten()
                            .is_none_or(|d| {
                                d.privacy != PrivacyLevel::LocalOnly
                                    && !privacy_fence.is_local_only(&d.rel_path)
                            }))
            })
            .map(str::to_string);
        let status_banner = build_status_banner(
            cand.status,
            safe_superseded_by.as_deref(),
            filter.exclude_local_only,
            privacy_fence,
        );

        let snippet_budget = if idx == 0 {
            68
        } else if idx < 3 {
            60
        } else if idx < 6 {
            26
        } else {
            16
        };
        let snippet = extract_compact_snippet(
            &cand.text,
            &req.query,
            status_banner.as_deref(),
            snippet_budget,
        );

        let expanded_section = if idx < expand_top {
            read_intact_heading_section(
                &config.vault_root,
                &cand.rel_path,
                matched_heading,
                &cand.text,
                filter.exclude_local_only,
                privacy_fence,
                &mut file_cache,
            )
            .map(|intact| match status_banner {
                Some(ref b) => format!("{b}\n{intact}"),
                None => intact,
            })
        } else {
            None
        };

        returned_paths.insert(cand.rel_path.clone());
        if seen_returned_doc_ids.insert(cand.doc_id.clone()) {
            returned_doc_ids.push(cand.doc_id.clone());
        }

        cards.push(SearchCard {
            doc_id: cand.doc_id.clone(),
            path: cand.rel_path.clone(),
            title: cand.title.clone(),
            doc_type: cand.doc_type.clone(),
            authority_tier: cand.authority_tier.as_str().to_string(),
            status: cand.status.as_str().to_string(),
            superseded_by: safe_superseded_by,
            library: cand.library.clone(),
            version_range: cand.version_range.clone(),
            section_id,
            breadcrumb,
            score: round_score4(cand.final_score),
            snippet,
            section_tokens,
            blake3_hash: cand.content_hash.clone(),
            expanded_section,
            line_start: cand.line_start,
            line_end: cand.line_end,
        });
    }

    // O(1) indexed lookup in `temporal_conflicts_cache` scoped strictly to returned doc_ids!
    let cached_conflicts =
        catalog.get_conflicts_for_doc_ids(&returned_doc_ids, filter.exclude_local_only)?;
    let conflicts = materialize_visible_conflicts(
        &cached_conflicts,
        catalog,
        privacy_fence,
        filter.exclude_local_only,
        filter.include_proposed,
    )?;

    // Compact Frontier (strictly live privacy-filtered & status/filter-checked!)
    let snap = graph.snapshot();
    let mut doc_cache: HashMap<String, Option<CatalogDocument>> = HashMap::new();
    let mut is_frontier_path_allowed = |p: &str| -> bool {
        if (filter.exclude_local_only && privacy_fence.is_local_only(p))
            || is_forbidden_config_or_override_path(p)
        {
            return false;
        }
        let doc_opt = doc_cache
            .entry(p.to_string())
            .or_insert_with(|| catalog.get_document_by_path(p).ok().flatten())
            .clone();
        match doc_opt {
            Some(doc) => filter.matches_doc(&doc, privacy_fence),
            None => {
                let lower = p.to_ascii_lowercase();
                !((!filter.include_proposed && lower.starts_with("proposed/"))
                    || (filter.trust_tier == Some(TrustTier::TrustedLocal)
                        && lower.starts_with("raw/")))
            }
        }
    };

    let mut related_nodes: Vec<SearchRelatedNode> = Vec::new();
    if !outcome.crag_verdict.is_weak() {
        for (node, score) in &outcome.ppr_nodes {
            if *score < 0.015 {
                continue;
            }
            let candidate_path = node.path.as_deref().or_else(|| {
                if node.kind == NodeKind::Document {
                    node.key.strip_prefix("doc:")
                } else {
                    None
                }
            });
            if let Some(p) = candidate_path {
                if returned_paths.contains(p) || !is_frontier_path_allowed(p) {
                    continue;
                }
            } else if node.kind == NodeKind::Chunk {
                let Some(cid) = node.key.strip_prefix("chunk:") else {
                    continue;
                };
                let Ok(Some(manifest)) = catalog.get_chunk_manifest(cid) else {
                    continue;
                };
                let Ok(Some(doc)) = catalog.get_document_by_id(&manifest.doc_id) else {
                    continue;
                };
                if returned_paths.contains(&doc.rel_path) || !is_frontier_path_allowed(&doc.rel_path)
                {
                    continue;
                }
            } else {
                let has_allowed_edge = snap.has_live_edge_matching(node.id, |edge: &CsrEdge| {
                    let Some(ref src_doc) = edge.source_doc_path else {
                        return false;
                    };
                    if matches!(src_doc.as_str(), "_git_cochange" | "_synonymy") {
                        return false;
                    }
                    (!filter.exclude_local_only || !privacy_fence.is_local_only(src_doc))
                        && !is_forbidden_config_or_override_path(src_doc)
                        && catalog
                            .get_document_by_path(src_doc)
                            .ok()
                            .flatten()
                            .is_some_and(|d| filter.matches_doc(&d, privacy_fence))
                });
                if !has_allowed_edge {
                    continue;
                }
            }

            related_nodes.push(SearchRelatedNode {
                node_id: node.key.clone(),
                label: node.label.clone(),
                path: node.path.clone(),
                score: round_score4(*score),
            });
            if related_nodes.len() >= 3 {
                break;
            }
        }
    }

    let mut outlines: Vec<SearchOutlineStub> = Vec::new();
    let returned_docs_map = catalog.get_documents_by_ids(&returned_doc_ids)?;
    for doc_id in &returned_doc_ids {
        if let Some(doc) = returned_docs_map.get(doc_id)
            && doc.token_count >= 1500
            && (!filter.exclude_local_only
                || (doc.privacy != PrivacyLevel::LocalOnly
                    && !privacy_fence.is_local_only(&doc.rel_path)))
        {
            let headings = headings_cache
                .entry(doc.doc_id.clone())
                .or_insert_with(|| catalog.list_doc_headings(&doc.doc_id).unwrap_or_default());
            if headings.is_empty() {
                continue;
            }
            let mut top_headings: Vec<String> = headings
                .iter()
                .filter(|h| h.level <= 2)
                .take(4)
                .map(|h| h.breadcrumb.clone())
                .collect();
            if top_headings.is_empty() {
                top_headings = headings
                    .iter()
                    .take(4)
                    .map(|h| h.breadcrumb.clone())
                    .collect();
            }
            outlines.push(SearchOutlineStub {
                doc_id: doc.doc_id.clone(),
                path: doc.rel_path.clone(),
                token_count: doc.token_count,
                top_headings,
            });
            if outlines.len() >= 3 {
                break;
            }
        }
    }

    let crag_hint = build_crag_hint(outcome.crag_verdict, req, cards.len());

    let mut resp = SearchResponse {
        crag_verdict: outcome.crag_verdict,
        crag_hint,
        conflicts,
        cards,
        frontier: SearchFrontier {
            outlines,
            related_nodes,
        },
        total_tokens: 0,
        latency_ms: outcome.latency_ms,
        degraded_reason: outcome.degraded.clone(),
        reranker: outcome.reranker.clone(),
        tier: outcome.tier.clone(),
    };

    // Enforce the compact token budget (`<= 1,050` tokens when `expand_top == 0`) to prevent
    // context rot while always keeping top-ranked cards & gold evidence intact.
    if expand_top == 0 {
        enforce_compact_search_budget(&mut resp, COMPACT_SEARCH_RESPONSE_TARGET_TOKENS);
    }

    let serialized = serde_json::to_string(&resp).unwrap_or_default();
    resp.total_tokens = estimate_tokens(&serialized);
    Ok(resp)
}

fn enforce_compact_search_budget(resp: &mut SearchResponse, target_tokens: usize) {
    let measure = |r: &SearchResponse| {
        estimate_tokens(&serde_json::to_string(r).unwrap_or_default())
    };
    if measure(resp) <= target_tokens {
        return;
    }
    // Step 1: Trim frontier outlines & related nodes first (metadata secondary to primary cards).
    if resp.frontier.outlines.len() > 1 {
        resp.frontier.outlines.truncate(1);
    }
    if resp.frontier.related_nodes.len() > 2 {
        resp.frontier.related_nodes.truncate(2);
    }
    if measure(resp) <= target_tokens {
        return;
    }
    // Step 2: Tighten tail card snippets (rank >= 3) while keeping top-3 evidence intact.
    for card in resp.cards.iter_mut().skip(3) {
        card.snippet = fit_content_to_budget(&card.snippet, 16);
    }
    if measure(resp) <= target_tokens {
        return;
    }
    // Step 3: Clear frontier if still over target, then tighten lower-rank cards gracefully.
    resp.frontier.outlines.clear();
    resp.frontier.related_nodes.clear();
    if measure(resp) <= target_tokens {
        return;
    }
    for card in resp.cards.iter_mut().skip(3) {
        card.snippet = fit_content_to_budget(&card.snippet, 10);
    }
    // Step 4: If caller requested many cards (e.g., limit=15) and serialized JSON still exceeds
    // the compact ceiling, keep at least the top 5 highest-scoring cards.
    while resp.cards.len() > 5 && measure(resp) > target_tokens {
        resp.cards.pop();
    }
}

/// Redact sensitive tokens, credentials, emails, and high-entropy secrets from a query before
/// persisting into `mcp_trajectories.query_norm_redacted` for behavioral gap clustering.
pub fn redact_query_for_telemetry(raw: &str) -> String {
    let mut out_tokens: Vec<String> = Vec::new();
    let mut prev_was_secret_key = false;

    for raw_tok in raw.split_whitespace() {
        let lower = raw_tok.to_ascii_lowercase();
        let trimmed = raw_tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';'));

        if prev_was_secret_key {
            out_tokens.push("[REDACTED]".to_string());
            prev_was_secret_key = false;
            continue;
        }
        if matches!(
            lower.as_str(),
            "bearer" | "token" | "password" | "passwd" | "secret" | "apikey" | "api_key"
        ) {
            out_tokens.push(lower);
            prev_was_secret_key = true;
            continue;
        }
        if looks_like_secret_token(trimmed) {
            out_tokens.push("[REDACTED]".to_string());
            continue;
        }
        if let Some((k, _)) = trimmed.split_once('=') {
            let kl = k.to_ascii_lowercase();
            if kl.contains("key")
                || kl.contains("token")
                || kl.contains("secret")
                || kl.contains("pass")
            {
                out_tokens.push(format!("{kl}=[REDACTED]"));
                continue;
            }
        }
        out_tokens.push(lower);
    }

    let joined = out_tokens.join(" ");
    if joined.len() <= 160 {
        joined
    } else {
        let mut end = 160;
        while end > 0 && !joined.is_char_boundary(end) {
            end -= 1;
        }
        joined[..end].to_string()
    }
}

fn looks_like_secret_token(tok: &str) -> bool {
    if tok.contains('@') && tok.contains('.') && !tok.contains("://") {
        // Email address (preserve library@version like `rmcp@3.8` which has digits after `@`)
        if let Some((_, rhs)) = tok.split_once('@')
            && rhs.chars().any(|c| c.is_ascii_alphabetic())
        {
            return true;
        }
    }
    let lower = tok.to_ascii_lowercase();
    if lower.starts_with("sk-")
        || lower.starts_with("pk_")
        || lower.starts_with("ghp_")
        || lower.starts_with("gho_")
        || lower.starts_with("xoxb-")
        || lower.starts_with("xoxp-")
        || lower.starts_with("aiza")
        || lower.starts_with("akia")
    {
        return true;
    }
    // Long pure-hex or base64-like secret strings (>= 24 chars without spaces/hyphens)
    if tok.len() >= 24
        && tok.chars().all(|c| c.is_ascii_hexdigit())
    {
        return true;
    }
    if tok.len() >= 32
        && !tok.contains('/')
        && tok.chars().any(|c| c.is_ascii_uppercase())
        && tok.chars().any(|c| c.is_ascii_lowercase())
        && tok.chars().any(|c| c.is_ascii_digit())
    {
        return true;
    }
    false
}

fn record_search_telemetry(
    catalog: &CatalogSqliteStore,
    telemetry: &Mutex<TelemetryStore>,
    req: &SearchRequest,
    resp: &SearchResponse,
    session_id: &str,
    record_redacted_queries: bool,
) {
    let q_hash = blake3_hex(req.query.as_bytes());
    let ev = QueryTelemetryEvent {
        query_hash: q_hash.clone(),
        mode: format!("{:?}", req.mode).to_ascii_lowercase(),
        tier: resp.tier.clone(),
        reranker: resp.reranker.clone(),
        cloud_rtts: 0,
        degraded: resp.degraded_reason.clone(),
        hit_count: resp.cards.len(),
        latency_ms: resp.latency_ms,
        top_paths: resp.cards.iter().take(5).map(|c| c.path.clone()).collect(),
    };
    let _ = telemetry.lock().log_query(&ev);

    let query_norm_redacted = if record_redacted_queries {
        Some(redact_query_for_telemetry(&req.query))
    } else {
        None
    };

    let traj = McpTrajectoryEvent {
        event_id: None,
        session_id: session_id.to_string(),
        ts_epoch: Utc::now().timestamp(),
        tool_name: "kb_search".to_string(),
        query_hash: Some(q_hash),
        query_norm_redacted,
        crag_verdict: Some(resp.crag_verdict.as_str().to_string()),
        top_doc_ids: resp
            .cards
            .iter()
            .take(5)
            .map(|c| c.doc_id.clone())
            .collect(),
        opened_doc_id: None,
        opened_section_id: None,
        latency_ms: resp.latency_ms,
        tokens_returned: resp.total_tokens,
        degraded_reason: resp.degraded_reason.clone(),
    };
    let _ = catalog.record_mcp_trajectory(&traj);
}

fn record_query_telemetry(
    catalog: &CatalogSqliteStore,
    telemetry: &Mutex<TelemetryStore>,
    req: &QueryRequest,
    resp: &QueryResponse,
    crag_verdict: CragVerdict,
) {
    let q_hash = blake3_hex(req.query.as_bytes());
    let ev = QueryTelemetryEvent {
        query_hash: q_hash.clone(),
        mode: format!("{:?}", req.mode).to_ascii_lowercase(),
        tier: resp.meta.tier.clone(),
        reranker: resp.meta.reranker.clone(),
        cloud_rtts: resp.meta.cloud_rtts,
        degraded: resp.meta.degraded.clone(),
        hit_count: resp.hits.len(),
        latency_ms: resp.meta.latency_ms,
        top_paths: resp.hits.iter().take(5).map(|h| h.path.clone()).collect(),
    };
    let _ = telemetry.lock().log_query(&ev);

    let traj = McpTrajectoryEvent {
        event_id: None,
        session_id: "default".to_string(),
        ts_epoch: Utc::now().timestamp(),
        tool_name: "kb_query".to_string(),
        query_hash: Some(q_hash),
        query_norm_redacted: None,
        crag_verdict: Some(crag_verdict.as_str().to_string()),
        top_doc_ids: resp.hits.iter().take(5).map(|h| h.doc_id.clone()).collect(),
        opened_doc_id: None,
        opened_section_id: None,
        latency_ms: resp.meta.latency_ms,
        tokens_returned: resp.meta.token_budget_used,
        degraded_reason: resp.meta.degraded.clone(),
    };
    let _ = catalog.record_mcp_trajectory(&traj);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(
        cid: &str,
        idx: usize,
        ls: usize,
        le: usize,
        txt: &str,
        raw_bm25: f32,
        raw_vec: f32,
    ) -> CandidateChunk {
        CandidateChunk {
            chunk_id: cid.into(),
            doc_id: "doc1".into(),
            rel_path: "wiki/spec.md".into(),
            parent_heading_id: Some("doc1#sec-a".into()),
            chunk_idx: idx,
            section_path: "# Sec A".into(),
            line_start: ls,
            line_end: le,
            chunk_hash: cid.into(),
            content_hash: "h".into(),
            l0_abstract: "abs".into(),
            title: "Spec".into(),
            doc_type: "adr".into(),
            library: None,
            version_range: None,
            status: DocStatus::Active,
            superseded_by: None,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
            authority_tier: AuthorityTier::ArchitectureSpec,
            embedding_space_id: Some("qwen3_06b_mrl512".into()),
            text: txt.into(),
            raw_bm25_score: raw_bm25,
            raw_vec_score: raw_vec,
            ppr_mass: 0.0,
            lexical_coverage: 0.0,
            fused_score: 0.8,
            final_score: 0.8,
            from_cloud: false,
        }
    }

    #[test]
    fn dbsf_and_convex_fusion_normalize_arms_cleanly() {
        let bm25 = vec![vec![
            ("c1".to_string(), "d1".to_string(), 14.2),
            ("c2".to_string(), "d2".to_string(), 6.1),
            ("c3".to_string(), "d3".to_string(), 2.0),
        ]];
        let dense = vec![vec![
            ("c2".to_string(), "d2".to_string(), 0.92),
            ("c1".to_string(), "d1".to_string(), 0.85),
            ("c4".to_string(), "d4".to_string(), 0.40),
        ]];

        let dbsf = fuse_arms(&bm25, &dense, FusionMode::Dbsf, 0.6);
        assert!(dbsf["c1"] > dbsf["c3"]);
        assert!(dbsf["c2"] > dbsf["c4"]);
        assert!(dbsf.values().all(|&v| (0.0..=1.0).contains(&v)));

        let convex = fuse_arms(&bm25, &dense, FusionMode::Convex, 0.7);
        assert!(convex["c2"] > convex["c3"]);
        assert!(convex.values().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn fts_query_sanitizer_strips_adversarial_operators_and_preserves_identifiers() {
        let q = build_fts_query_text("\"foo\" (bar) * AND OR NOT ::: -> [[]] SQLiteWAL rmcp@3.8");
        assert!(!q.contains('"'));
        assert!(!q.contains('*'));
        assert!(q.contains("foo"));
        assert!(q.contains("SQLiteWAL"));
        assert!(q.to_ascii_lowercase().contains("sqlite"));
        assert!(q.contains("rmcp"));
        assert!(q.contains("3.8"));
    }

    #[test]
    fn compiled_version_filter_enforces_exact_semver_matching() {
        let exact = CompiledVersionFilter::parse("3.13.0");
        assert!(exact.matches_doc_range(Some(">=3.0.0, <4.0.0")));
        assert!(exact.matches_doc_range(Some("3.x")));
        assert!(!exact.matches_doc_range(Some(">=4.0.0")));
        assert!(!exact.matches_doc_range(None));

        let range = CompiledVersionFilter::parse(">=3.0.0, <4.0.0");
        assert!(range.matches_doc_range(Some("3.x")));
        assert!(!range.matches_doc_range(Some("2.x")));
    }

    #[test]
    fn sibling_span_coalescing_merges_adjacent_chunks_under_same_heading() {
        let merged = coalesce_sibling_spans(vec![
            mk_cand("c0", 0, 10, 20, "First paragraph.", 4.0, 0.7),
            mk_cand("c1", 1, 21, 30, "Second paragraph.", 2.0, 0.6),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].line_start, 10);
        assert_eq!(merged[0].line_end, 30);
        assert!(merged[0].text.contains("First paragraph."));
        assert!(merged[0].text.contains("Second paragraph."));
        assert_eq!(merged[0].raw_bm25_score, 4.0);
    }

    #[test]
    fn deterministic_crag_calibration_separates_in_domain_hits_from_out_of_scope_noise() {
        let ranking = kb_core::RankingConfig::default();

        // 1. Pinpoint error code in-domain hit -> High
        let c_hit = mk_cand(
            "c1",
            0,
            1,
            20,
            "When upstream returns ECONNRESET during retry, use exponential backoff with --max-retries=3.",
            11.5,
            0.48,
        );
        let q_pin = QuerySignal::parse("ECONNRESET retry policy --max-retries");
        let (cov_pin, id_pin) = q_pin.score_candidate(&c_hit);
        assert!(id_pin);
        let s_pin = compute_deterministic_calibrated_score(&c_hit, cov_pin, id_pin, true, true);
        assert_eq!(
            ranking.classify_crag(s_pin),
            CragVerdict::High,
            "pinpoint hit score={s_pin}"
        );

        // 2. Out-of-scope query with zero BM25 and low hash cosine -> None
        let c_noise = mk_cand(
            "c2",
            0,
            1,
            20,
            "Embedded LanceDB IVF_RQ vector search with SQLite WAL control plane.",
            0.0,
            0.11,
        );
        let q_oos = QuerySignal::parse("how to bake sourdough bread hydration schedule");
        let (cov_oos, id_oos) = q_oos.score_candidate(&c_noise);
        let s_oos = compute_deterministic_calibrated_score(&c_noise, cov_oos, id_oos, false, true);
        assert!(
            ranking.classify_crag(s_oos).is_weak(),
            "out-of-scope noise must emit Low/None, got score={s_oos}"
        );

        // 3. Out-of-scope query sharing 1 incidental word ("control") -> Low/None
        let c_incidental = mk_cand(
            "c3",
            0,
            1,
            20,
            "SQLite WAL control plane and outbox reconciliation.",
            1.4,
            0.09,
        );
        let q_inc = QuerySignal::parse("Nintendo Switch Joy-Con drift control calibration");
        let (cov_inc, id_inc) = q_inc.score_candidate(&c_incidental);
        let s_inc =
            compute_deterministic_calibrated_score(&c_incidental, cov_inc, id_inc, false, true);
        assert!(
            ranking.classify_crag(s_inc).is_weak(),
            "single incidental word match must abstain (Low/None), got score={s_inc}"
        );
    }

    #[test]
    fn query_centered_snippet_preserves_banner_and_pinpoint_evidence() {
        let body = "[runbook | active] Network Runbook > ## Retries\n\n\
            Introductory context line one about service topology and deployment regions.\n\
            Background line two explaining historical load balancer migrations.\n\
            Background line three covering TLS certificate provisioning across clusters.\n\
            CRITICAL: On ECONNRESET apply 250ms exponential backoff with --max-retries=3.\n\
            Closing notes about dashboard widgets.";

        let snippet = extract_compact_snippet(
            body,
            "ECONNRESET --max-retries",
            Some("[SUPERSEDED BY wiki/net-v2.md]"),
            36,
        );
        assert!(snippet.starts_with("[SUPERSEDED BY wiki/net-v2.md] "));
        assert!(
            snippet.contains("ECONNRESET") && snippet.contains("--max-retries=3"),
            "query-centered snippet missed pinpoint evidence: {snippet}"
        );
        assert!(estimate_tokens(&snippet) <= 38);

        // Regression test: single-line multi-sentence Markdown paragraph (>64 tokens) where the
        // exact answer & identifier sit in sentence 2+ MUST be centered, NOT truncated from front!
        let single_line_para = "[rfc | active] RFC HTTP/2 Flow Control > ## Window Tuning\n\n\
            Our edge ingress fleet terminates millions of concurrent multiplexed HTTP/2 streams across regional PoPs, and legacy static buffers routinely suffered head-of-line stalling during bursty fan-out workloads under high BDP links across continents. \
            To eliminate receive-window starvation, `Http2GatewayConfig` mandates `initial_connection_window_size = 4_194_304` (4 MiB) paired with `initial_stream_window_size = 1_048_576` (1 MiB) and adaptive BDP probing enabled on all production gateways. \
            Operators should additionally monitor `h2_flow_control_blocked_ms` in Grafana dashboards during canary rollouts.";

        let http2_snippet = extract_compact_snippet(
            single_line_para,
            "What `initial_connection_window_size` is specified in `Http2GatewayConfig`?",
            None,
            64,
        );
        assert!(
            http2_snippet.contains("Http2GatewayConfig")
                && http2_snippet.contains("initial_connection_window_size = 4_194_304"),
            "sentence-aware snippet dropped sentence 2 answer: {http2_snippet}"
        );
        assert!(estimate_tokens(&http2_snippet) <= 66);

        // Regression test: single extra-long run-on sentence (>64 tokens) still centers around the
        // matching identifier instead of truncating from index 0!
        let runon = format!(
            "{} configuring TARGET_QUORUM_TIMEOUT_MS=7500 for Raft leader election stability {}",
            "distributed systems background context explanation ".repeat(14),
            "trailing operational monitoring details ".repeat(10),
        );
        let runon_snippet = extract_compact_snippet(
            &runon,
            "What is TARGET_QUORUM_TIMEOUT_MS?",
            None,
            40,
        );
        assert!(
            runon_snippet.contains("TARGET_QUORUM_TIMEOUT_MS=7500"),
            "word-centered long span dropped pinpoint identifier: {runon_snippet}"
        );
        assert!(estimate_tokens(&runon_snippet) <= 42);
    }

    #[test]
    fn telemetry_query_redactor_scrubs_secrets_emails_and_preserves_library_versions() {
        let raw = "rmcp@3.8 error with Bearer eyJhbGciOiJIUzI1NiJ9SecretToken123456 and user@example.com api_key=sk-1234567890abcdef123456";
        let redacted = redact_query_for_telemetry(raw);
        assert!(redacted.contains("rmcp@3.8"), "must keep lib@ver: {redacted}");
        assert!(!redacted.contains("eyJhbGciOi"));
        assert!(!redacted.contains("user@example.com"));
        assert!(!redacted.contains("sk-1234567890"));
        assert!(redacted.contains("[REDACTED]"));
    }
}
