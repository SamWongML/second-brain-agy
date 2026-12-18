//! Slim SQLite WAL Control Plane (`.kb/catalog.db`, `PRAGMA user_version = 2`).
//!
//! Architecture (ADR-003, §2.3A):
//! - Concurrent `r2d2` read-only SQLite WAL connection pool (`SQLITE_OPEN_READ_ONLY`, configurable
//!   via `StorageConfig::sqlite_read_pool_size`) eliminates v1's single-mutex read serialization.
//! - Dedicated single writer (`parking_lot::Mutex<Connection>`) guarantees strict ACID commits.
//! - Standalone non-cascading `lance_outbox` table (ZERO `ON DELETE CASCADE` FK to `documents`)
//!   ensures delete/upsert/privacy tombstones survive document deletions and daemon crashes.
//! - Guardrail #1 freshness verification (`is_outbox_entry_fresh`) compares `outbox.chunk_hash`
//!   against current `chunks_manifest.chunk_hash` so rapid edits skip superseded work before
//!   embedding; transient `staged_payload_json` protects mid-flight file moves/edits.
//! - Materialized `temporal_conflicts_cache` + atomic in-memory `CatalogStats` counters eliminate
//!   all v1 O(N) per-query pre-flight scans and 9-COUNT `stats()` overhead.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use chrono::Utc;
use kb_core::taxonomy::{normalize_taxonomy_slug, version_range_bounds};
use kb_core::{
    AuthorityTier, CachedTemporalConflict, DEFAULT_REQUERY_WINDOW_SECS, DocStatus, DocumentRecord,
    KbError, KbResult, LanceOutboxEntry, LocalOnlyPrivacyFence, OutboxOp, OutboxTableKind,
    PrivacyLevel, StorageConfig, TemporalConflictKind, TrustTier, blake3_hex,
    pretokenize_identifiers, resolve_vault_path,
};
use parking_lot::Mutex;
use percent_encoding::percent_decode_str;
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::search_trait::IndexChunkDoc;
use crate::store::PrivacySweepStats;

/// Current catalog control-plane schema version stored in `PRAGMA user_version`.
pub const CATALOG_SCHEMA_VERSION: i64 = 2;

/// Minimum top-3 impressions required before a document can be flagged as a low-conversion card.
pub const LOW_CONVERSION_MIN_IMPRESSIONS: usize = 5;

/// Card-to-read conversion rate threshold below which high-impression docs are flagged (`< 5%`).
pub const LOW_CONVERSION_MAX_RATE: f64 = 0.05;

/// Minimum token/bigram Jaccard similarity required to merge weak queries into the same gap cluster.
pub const GAP_CLUSTER_MIN_JACCARD: f64 = 0.30;

/// Canonical document row stored in `.kb/catalog.db`'s `documents` table (§2.3A).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogDocument {
    pub doc_id: String,
    pub rel_path: String,
    pub title: String,
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    pub status: DocStatus,
    pub superseded_by: Option<String>,
    pub trust_tier: TrustTier,
    pub privacy: PrivacyLevel,
    pub pinned: bool,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub version_min_num: Option<i64>,
    pub version_max_num: Option<i64>,
    pub tags: Vec<String>,
    pub applies_to: Vec<String>,
    pub supersedes: Vec<String>,
    pub source_url: Option<String>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub ingested_at_epoch: i64,
    pub content_hash: String,
    pub chunk_merkle_root: String,
    pub token_count: usize,
    pub l0_abstract: String,
    pub updated_at: i64,
}

impl CatalogDocument {
    /// Convert a `kb-core` [`DocumentRecord`] into a [`CatalogDocument`], deriving authority tier,
    /// normalized taxonomy slugs, and packed semver bounds automatically.
    pub fn from_document_record(
        doc: &DocumentRecord,
        chunk_merkle_root: impl Into<String>,
    ) -> Self {
        let bounds = doc
            .version_range
            .as_deref()
            .and_then(|raw| version_range_bounds(raw).ok());
        let updated_ts = doc.updated_at.timestamp();
        Self {
            doc_id: doc.doc_id.clone(),
            rel_path: doc.rel_path.clone(),
            title: doc.title.clone(),
            doc_type: doc.doc_type.clone(),
            authority_tier: doc.effective_authority_tier(),
            status: doc.status,
            superseded_by: None,
            trust_tier: doc.trust_tier,
            privacy: doc.privacy,
            pinned: doc.pinned,
            domain: doc.domain.as_deref().and_then(normalize_taxonomy_slug),
            scope: doc.scope.as_deref().and_then(normalize_taxonomy_slug),
            library: doc.library.as_deref().and_then(normalize_taxonomy_slug),
            version_range: doc.version_range.clone(),
            version_min_num: bounds.map(|b| b.version_min_num),
            version_max_num: bounds.map(|b| b.version_max_num),
            tags: doc.tags.clone(),
            applies_to: Vec::new(),
            supersedes: doc.supersedes.clone(),
            source_url: doc.source_url.clone(),
            valid_from_epoch: doc.valid_from_epoch,
            valid_until_epoch: doc.valid_until_epoch,
            ingested_at_epoch: updated_ts,
            content_hash: doc.content_hash.clone(),
            chunk_merkle_root: chunk_merkle_root.into(),
            token_count: doc.token_count,
            l0_abstract: doc.l0_abstract.clone(),
            updated_at: updated_ts,
        }
    }
}

/// Chunk manifest row stored in `chunks_manifest` (Merkle chunk lineage).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogChunkManifest {
    pub chunk_id: String,
    pub doc_id: String,
    pub parent_heading_id: Option<String>,
    pub chunk_idx: usize,
    pub section_breadcrumb: String,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_count: usize,
    pub is_atomic_block: bool,
    pub is_pinned_callout: bool,
    pub chunk_hash: String,
    pub embedding_space_id: Option<String>,
    pub updated_at: i64,
}

/// Heading node stored in `headings` (PageIndex L1 outline tree).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogHeading {
    pub section_id: String,
    pub doc_id: String,
    pub parent_section_id: Option<String>,
    pub level: u8,
    pub title: String,
    pub breadcrumb: String,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_count: usize,
}

/// Deterministic citation / ADR-supersession / bi-temporal link stored in `links`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogLink {
    pub link_id: String,
    pub source_doc_id: String,
    pub target_key: String,
    pub edge_kind: String,
    pub weight: f32,
    pub evidence_span: Option<String>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub source_privacy: PrivacyLevel,
    pub created_at: i64,
}

/// Chunk manifest paired with its optional transient staging payload for Guardrail #1 outbox replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedCatalogChunk {
    pub manifest: CatalogChunkManifest,
    /// Optional serialized lexical payload stored transiently in `lance_outbox.staged_payload_json`
    /// so the reconciler can still index cleanly even if the underlying file moves mid-flight.
    pub staged_doc: Option<IndexChunkDoc>,
}

/// Atomic commit bundle written to `.kb/catalog.db` in a single SQLite WAL transaction.
#[derive(Debug, Clone)]
pub struct CatalogDocumentBundle {
    pub doc: CatalogDocument,
    pub chunks: Vec<StagedCatalogChunk>,
    pub headings: Vec<CatalogHeading>,
    pub links: Vec<CatalogLink>,
    /// Target `embedding_space_id` for vector outbox rows (e.g. `qwen3_06b_mrl512`).
    pub embedding_space_id: Option<String>,
}

/// Summary returned by [`CatalogSqliteStore::upsert_document_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogUpsertOutcome {
    pub chunks_unchanged: usize,
    pub chunks_enqueued_upsert: usize,
    pub chunks_enqueued_delete: usize,
    pub outbox_rows_enqueued: usize,
    pub conflicts_refreshed: usize,
}

/// Standalone `lance_outbox` row paired with its optional transient staging JSON payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogOutboxRow {
    pub entry: LanceOutboxEntry,
    pub staged_payload_json: Option<String>,
}

impl CatalogOutboxRow {
    /// Returns `true` when this tombstone represents a full document deletion (`target_id == doc_id`).
    pub fn is_doc_level_delete(&self) -> bool {
        self.entry.op == OutboxOp::Delete && self.entry.target_id == self.entry.doc_id
    }

    /// Deserialize the transient staging payload as an [`IndexChunkDoc`] when present.
    pub fn parse_staged_chunk_doc(&self) -> KbResult<Option<IndexChunkDoc>> {
        let Some(ref raw) = self.staged_payload_json else {
            return Ok(None);
        };
        serde_json::from_str::<IndexChunkDoc>(raw)
            .map(Some)
            .map_err(|e| KbError::Storage(format!("invalid staged chunk payload json: {e}")))
    }

    /// Deserialize the transient staging payload as a [`PrivacyLevel`] for `update_privacy` ops.
    pub fn parse_staged_privacy(&self) -> Option<PrivacyLevel> {
        let raw = self.staged_payload_json.as_deref()?;
        serde_json::from_str::<PrivacyLevel>(raw)
            .ok()
            .or_else(|| Some(PrivacyLevel::parse(raw.trim_matches('"'))))
    }
}

/// Implicit MCP behavioral telemetry row stored in `mcp_trajectories`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTrajectoryEvent {
    pub event_id: Option<i64>,
    pub session_id: String,
    pub ts_epoch: i64,
    pub tool_name: String,
    pub query_hash: Option<String>,
    pub query_norm_redacted: Option<String>,
    pub crag_verdict: Option<String>,
    pub top_doc_ids: Vec<String>,
    pub opened_doc_id: Option<String>,
    pub opened_section_id: Option<String>,
    pub latency_ms: u64,
    pub tokens_returned: usize,
    pub degraded_reason: Option<String>,
}

/// O(1) atomic stats snapshot returned by [`CatalogSqliteStore::stats`] (zero SQL queries!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogStats {
    pub sqlite_version: String,
    pub doc_count: usize,
    pub chunk_count: usize,
    pub heading_count: usize,
    pub link_count: usize,
    pub pending_outbox_count: usize,
    pub conflict_count: usize,
    pub read_pool_size: u32,
}

/// Outgoing and incoming typed links incident on a single document (`O(deg)` indexed lookups).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DocLinksSummary {
    pub doc_id: String,
    pub rel_path: String,
    pub outgoing: Vec<CatalogLink>,
    pub incoming: Vec<CatalogLink>,
}

/// Distinct version ranges and active document counts for an indexed library.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryVersionSummary {
    pub library: String,
    pub version_ranges: Vec<String>,
    pub doc_count: usize,
}

/// Deterministic taxonomy overview of active, non-private, non-proposed catalog documents
/// powering `kb://standards/hot-core`'s `llms.txt`-style KB Table of Contents.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogTaxonomySummary {
    pub total_active_docs: usize,
    pub domains: BTreeMap<String, usize>,
    pub libraries: Vec<LibraryVersionSummary>,
    pub doc_counts_by_type: BTreeMap<String, usize>,
}

/// Per-document top-3 card impression vs `kb_read`/`kb_outline` open conversion statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocConversionMetric {
    pub doc_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rel_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub top3_impressions: usize,
    pub opens: usize,
    pub conversion_rate: f64,
    pub low_conversion_flagged: bool,
}

/// Deterministic cluster of recurring zero-hit or weak (`crag_verdict IN ('low', 'none')`) queries
/// representing an item in the ranked Missing Documentation Backlog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocGapCluster {
    pub cluster_id: String,
    pub representative_query: String,
    pub keywords: Vec<String>,
    pub query_count: usize,
    pub low_crag_count: usize,
    pub zero_hit_count: usize,
    pub sample_queries: Vec<String>,
    pub last_seen_epoch: i64,
}

/// Implicit MCP behavioral telemetry & missing-documentation gap report produced by
/// [`CatalogSqliteStore::analyze_mcp_trajectories`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DocGapReport {
    pub window_days: u32,
    pub requery_window_secs: u64,
    pub total_events: usize,
    pub total_searches: usize,
    pub total_opens: usize,
    pub requery_count: usize,
    pub requery_reformulation_rate: f64,
    pub avg_search_latency_ms: f64,
    pub avg_search_tokens_returned: f64,
    pub doc_conversions: Vec<DocConversionMetric>,
    pub low_conversion_docs: Vec<DocConversionMetric>,
    pub total_weak_or_zero_hit_queries: usize,
    pub missing_doc_clusters: Vec<DocGapCluster>,
}

/// Alias for [`DocGapReport`] when referenced as behavioral trajectory analytics.
pub type TrajectoryAnalyticsReport = DocGapReport;

#[derive(Debug, Default)]
struct AtomicCatalogCounters {
    doc_count: AtomicUsize,
    chunk_count: AtomicUsize,
    heading_count: AtomicUsize,
    link_count: AtomicUsize,
    pending_outbox_count: AtomicUsize,
    conflict_count: AtomicUsize,
}

impl AtomicCatalogCounters {
    fn sync_from_conn(&self, conn: &Connection) -> KbResult<()> {
        let count = |sql: &str| -> KbResult<usize> {
            let n: i64 = conn
                .query_row(sql, [], |r| r.get(0))
                .map_err(|e| KbError::Storage(e.to_string()))?;
            Ok(n.max(0) as usize)
        };
        self.doc_count
            .store(count("SELECT COUNT(*) FROM documents")?, Ordering::Release);
        self.chunk_count.store(
            count("SELECT COUNT(*) FROM chunks_manifest")?,
            Ordering::Release,
        );
        self.heading_count
            .store(count("SELECT COUNT(*) FROM headings")?, Ordering::Release);
        self.link_count
            .store(count("SELECT COUNT(*) FROM links")?, Ordering::Release);
        self.pending_outbox_count.store(
            count("SELECT COUNT(*) FROM lance_outbox")?,
            Ordering::Release,
        );
        self.conflict_count.store(
            count("SELECT COUNT(*) FROM temporal_conflicts_cache")?,
            Ordering::Release,
        );
        Ok(())
    }

    fn apply_delta(counter: &AtomicUsize, delta: isize) {
        if delta == 0 {
            return;
        }
        let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            let next = if delta > 0 {
                cur.saturating_add(delta as usize)
            } else {
                cur.saturating_sub(delta.unsigned_abs())
            };
            Some(next)
        });
    }
}

/// Slim SQLite WAL ACID Control Plane with concurrent `r2d2` read-only pool + dedicated writer.
pub struct CatalogSqliteStore {
    writer: Mutex<Connection>,
    read_pool: Pool<SqliteConnectionManager>,
    sqlite_version: String,
    read_pool_size: u32,
    counters: AtomicCatalogCounters,
}

impl CatalogSqliteStore {
    /// Open (or initialize) `.kb/catalog.db` with a concurrent `r2d2` read-only WAL pool sized
    /// from `read_pool_size` and a dedicated single writer connection.
    pub fn open(path: &Path, read_pool_size: u32) -> KbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let pool_size = read_pool_size.max(1);
        let writer = Connection::open(path).map_err(|e| KbError::Storage(e.to_string()))?;
        Self::init_writer_schema(&writer, true)?;

        let sqlite_version: String = writer
            .query_row("SELECT sqlite_version()", [], |r| r.get(0))
            .unwrap_or_else(|_| "unknown".to_string());

        let counters = AtomicCatalogCounters::default();
        counters.sync_from_conn(&writer)?;

        let manager = SqliteConnectionManager::file(path)
            .with_flags(OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
            .with_init(|conn| {
                conn.execute_batch(
                    "PRAGMA busy_timeout=5000;
                     PRAGMA query_only=ON;
                     PRAGMA foreign_keys=ON;",
                )
            });
        let read_pool = Pool::builder()
            .max_size(pool_size)
            .min_idle(Some(1))
            .idle_timeout(Some(Duration::from_secs(60)))
            .build(manager)
            .map_err(|e| KbError::Storage(format!("failed to build r2d2 read pool: {e}")))?;

        Ok(Self {
            writer: Mutex::new(writer),
            read_pool,
            sqlite_version,
            read_pool_size: pool_size,
            counters,
        })
    }

    /// Open `.kb/catalog.db` using settings from [`StorageConfig`].
    pub fn open_with_config(path: &Path, storage: &StorageConfig) -> KbResult<Self> {
        Self::open(path, storage.sqlite_read_pool_size)
    }

    /// Open an isolated in-memory shared-cache catalog with a concurrent `r2d2` read-only pool.
    pub fn open_in_memory(read_pool_size: u32) -> KbResult<Self> {
        let pool_size = read_pool_size.max(1);
        let uri = format!(
            "file:kb_catalog_{}?mode=memory&cache=shared",
            Uuid::new_v4()
        );
        let writer = Connection::open_with_flags(
            &uri,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_URI
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Self::init_writer_schema(&writer, false)?;

        let sqlite_version: String = writer
            .query_row("SELECT sqlite_version()", [], |r| r.get(0))
            .unwrap_or_else(|_| "unknown".to_string());

        let counters = AtomicCatalogCounters::default();
        counters.sync_from_conn(&writer)?;

        let manager = SqliteConnectionManager::file(&uri)
            .with_flags(
                OpenFlags::SQLITE_OPEN_READ_ONLY
                    | OpenFlags::SQLITE_OPEN_URI
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .with_init(|conn| {
                conn.execute_batch(
                    "PRAGMA busy_timeout=5000;
                     PRAGMA query_only=ON;
                     PRAGMA foreign_keys=ON;",
                )
            });
        let read_pool = Pool::builder()
            .max_size(pool_size)
            .min_idle(Some(1))
            .idle_timeout(Some(Duration::from_secs(60)))
            .build(manager)
            .map_err(|e| KbError::Storage(format!("failed to build in-memory read pool: {e}")))?;

        Ok(Self {
            writer: Mutex::new(writer),
            read_pool,
            sqlite_version,
            read_pool_size: pool_size,
            counters,
        })
    }

    fn init_writer_schema(conn: &Connection, enable_wal: bool) -> KbResult<()> {
        if enable_wal {
            conn.execute_batch(
                "PRAGMA busy_timeout=5000;
                 PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA foreign_keys=ON;",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        } else {
            conn.execute_batch(
                "PRAGMA busy_timeout=5000;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA foreign_keys=ON;",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        let current_version: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .map_err(|e| KbError::Storage(e.to_string()))?;

        if current_version > CATALOG_SCHEMA_VERSION {
            return Err(KbError::Storage(format!(
                "unsupported catalog.db schema user_version={current_version} (max supported {CATALOG_SCHEMA_VERSION})"
            )));
        }

        if current_version < CATALOG_SCHEMA_VERSION {
            let existing_tables: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'",
                    [],
                    |r| r.get(0),
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            if existing_tables > 0 {
                // Clean lossless rebuild of derived catalog tables (vault Markdown files are canonical).
                conn.execute_batch(
                    "PRAGMA foreign_keys=OFF;
                     DROP TABLE IF EXISTS temporal_conflicts_cache;
                     DROP TABLE IF EXISTS mcp_trajectories;
                     DROP TABLE IF EXISTS links;
                     DROP TABLE IF EXISTS headings;
                     DROP TABLE IF EXISTS chunks_manifest;
                     DROP TABLE IF EXISTS lance_outbox;
                     DROP TABLE IF EXISTS chunks_fts;
                     DROP TABLE IF EXISTS vec_chunks;
                     DROP TABLE IF EXISTS vec_triples;
                     DROP TABLE IF EXISTS chunks;
                     DROP TABLE IF EXISTS symbols;
                     DROP TABLE IF EXISTS triples;
                     DROP TABLE IF EXISTS graph_edges;
                     DROP TABLE IF EXISTS documents;
                     PRAGMA foreign_keys=ON;",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            }
        }

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS documents (
                 doc_id             TEXT PRIMARY KEY,
                 rel_path           TEXT NOT NULL UNIQUE,
                 title              TEXT NOT NULL,
                 doc_type           TEXT NOT NULL DEFAULT 'note',
                 authority_tier     TEXT NOT NULL DEFAULT 'scratch',
                 status             TEXT NOT NULL DEFAULT 'active',
                 superseded_by      TEXT,
                 trust_tier         TEXT NOT NULL DEFAULT 'trusted_local',
                 privacy            TEXT NOT NULL DEFAULT 'standard',
                 pinned             INTEGER NOT NULL DEFAULT 0,
                 domain             TEXT,
                 scope              TEXT,
                 library            TEXT,
                 version_range      TEXT,
                 version_min_num    INTEGER,
                 version_max_num    INTEGER,
                 tags_json          TEXT NOT NULL DEFAULT '[]',
                 applies_to_json    TEXT NOT NULL DEFAULT '[]',
                 supersedes_json    TEXT NOT NULL DEFAULT '[]',
                 source_url         TEXT,
                 valid_from_epoch   INTEGER,
                 valid_until_epoch  INTEGER,
                 ingested_at_epoch  INTEGER NOT NULL,
                 content_hash       TEXT NOT NULL,
                 chunk_merkle_root  TEXT NOT NULL,
                 token_count        INTEGER NOT NULL,
                 l0_abstract        TEXT NOT NULL,
                 updated_at         INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_docs_taxonomy
                 ON documents(status, privacy, domain, library);
             CREATE INDEX IF NOT EXISTS idx_docs_rel_path_lower
                 ON documents(LOWER(rel_path));
             CREATE INDEX IF NOT EXISTS idx_docs_hot_core
                 ON documents(status, privacy, pinned, authority_tier);
             CREATE INDEX IF NOT EXISTS idx_docs_supersedes
                 ON documents(status)
                 WHERE supersedes_json != '[]' OR superseded_by IS NOT NULL;
             CREATE INDEX IF NOT EXISTS idx_docs_library
                 ON documents(library)
                 WHERE library IS NOT NULL;

             CREATE TABLE IF NOT EXISTS chunks_manifest (
                 chunk_id           TEXT PRIMARY KEY,
                 doc_id             TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                 parent_heading_id  TEXT,
                 chunk_idx          INTEGER NOT NULL,
                 section_breadcrumb TEXT NOT NULL,
                 line_start         INTEGER NOT NULL,
                 line_end           INTEGER NOT NULL,
                 byte_start         INTEGER NOT NULL,
                 byte_end           INTEGER NOT NULL,
                 token_count        INTEGER NOT NULL,
                 is_atomic_block    INTEGER NOT NULL DEFAULT 0,
                 is_pinned_callout  INTEGER NOT NULL DEFAULT 0,
                 chunk_hash         TEXT NOT NULL,
                 embedding_space_id TEXT,
                 updated_at         INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_chunks_doc
                 ON chunks_manifest(doc_id, chunk_idx);

             -- STANDALONE NON-CASCADING Transactional Outbox for LanceDB.
             -- CRITICAL: ZERO ON DELETE CASCADE FK to documents!
             CREATE TABLE IF NOT EXISTS lance_outbox (
                 outbox_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                 table_kind          TEXT NOT NULL,
                 embedding_space_id  TEXT,
                 target_id           TEXT NOT NULL,
                 doc_id              TEXT NOT NULL,
                 op                  TEXT NOT NULL,
                 chunk_hash          TEXT,
                 staged_payload_json TEXT,
                 enqueued_at         INTEGER NOT NULL,
                 attempts            INTEGER NOT NULL DEFAULT 0
             );
             CREATE INDEX IF NOT EXISTS idx_outbox_pending
                 ON lance_outbox(outbox_id, table_kind, embedding_space_id);

             CREATE TABLE IF NOT EXISTS headings (
                 section_id         TEXT PRIMARY KEY,
                 doc_id             TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                 parent_section_id  TEXT,
                 level              INTEGER NOT NULL,
                 title              TEXT NOT NULL,
                 breadcrumb         TEXT NOT NULL,
                 line_start         INTEGER NOT NULL,
                 line_end           INTEGER NOT NULL,
                 byte_start         INTEGER NOT NULL,
                 byte_end           INTEGER NOT NULL,
                 token_count        INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_headings_doc
                 ON headings(doc_id, line_start);

             CREATE TABLE IF NOT EXISTS links (
                 link_id            TEXT PRIMARY KEY,
                 source_doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                 target_key         TEXT NOT NULL,
                 edge_kind          TEXT NOT NULL,
                 weight             REAL NOT NULL DEFAULT 1.0,
                 evidence_span      TEXT,
                 valid_from_epoch   INTEGER,
                 valid_until_epoch  INTEGER,
                 source_privacy     TEXT NOT NULL DEFAULT 'standard',
                 created_at         INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_links_src
                 ON links(source_doc_id, edge_kind);
             CREATE INDEX IF NOT EXISTS idx_links_dst
                 ON links(target_key, edge_kind);

             CREATE TABLE IF NOT EXISTS temporal_conflicts_cache (
                 conflict_id        TEXT PRIMARY KEY,
                 doc_a_id           TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                 doc_b_id           TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                 conflict_kind      TEXT NOT NULL,
                 summary            TEXT NOT NULL,
                 privacy_scope      TEXT NOT NULL DEFAULT 'standard',
                 detected_at        INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_conflicts_doc_a
                 ON temporal_conflicts_cache(doc_a_id);
             CREATE INDEX IF NOT EXISTS idx_conflicts_doc_b
                 ON temporal_conflicts_cache(doc_b_id);

             CREATE TABLE IF NOT EXISTS mcp_trajectories (
                 event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id          TEXT NOT NULL,
                 ts_epoch            INTEGER NOT NULL,
                 tool_name           TEXT NOT NULL,
                 query_hash          TEXT,
                 query_norm_redacted TEXT,
                 crag_verdict        TEXT,
                 top_doc_ids_json    TEXT,
                 opened_doc_id       TEXT,
                 opened_section_id   TEXT,
                 latency_ms          INTEGER NOT NULL,
                 tokens_returned     INTEGER NOT NULL,
                 degraded_reason     TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_trajectories_session
                 ON mcp_trajectories(session_id, ts_epoch);
             CREATE INDEX IF NOT EXISTS idx_trajectories_ts
                 ON mcp_trajectories(ts_epoch);
             CREATE INDEX IF NOT EXISTS idx_trajectories_tool_ts
                 ON mcp_trajectories(tool_name, ts_epoch);

             PRAGMA user_version = 2;",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn reader(&self) -> KbResult<r2d2::PooledConnection<SqliteConnectionManager>> {
        self.read_pool
            .get()
            .map_err(|e| KbError::Storage(format!("failed to acquire sqlite read conn: {e}")))
    }

    /// Configured maximum size of the concurrent `r2d2` read-only connection pool.
    pub fn read_pool_size(&self) -> u32 {
        self.read_pool_size
    }

    /// Return the persisted SQLite `PRAGMA user_version` (`CATALOG_SCHEMA_VERSION == 2`).
    pub fn schema_version(&self) -> KbResult<i64> {
        let conn = self.reader()?;
        conn.query_row("PRAGMA user_version", [], |r| r.get(0))
            .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Return current `r2d2` pool state `(total_connections, idle_connections)` for diagnostics.
    pub fn read_pool_state(&self) -> (u32, u32) {
        let state = self.read_pool.state();
        (state.connections, state.idle_connections)
    }

    /// O(1) atomic stats snapshot (ZERO SQL queries!).
    pub fn stats(&self) -> CatalogStats {
        CatalogStats {
            sqlite_version: self.sqlite_version.clone(),
            doc_count: self.counters.doc_count.load(Ordering::Acquire),
            chunk_count: self.counters.chunk_count.load(Ordering::Acquire),
            heading_count: self.counters.heading_count.load(Ordering::Acquire),
            link_count: self.counters.link_count.load(Ordering::Acquire),
            pending_outbox_count: self.counters.pending_outbox_count.load(Ordering::Acquire),
            conflict_count: self.counters.conflict_count.load(Ordering::Acquire),
            read_pool_size: self.read_pool_size,
        }
    }

    /// Re-synchronize in-memory atomic counters directly from SQLite (rarely needed).
    pub fn refresh_counters(&self) -> KbResult<CatalogStats> {
        let conn = self.reader()?;
        self.counters.sync_from_conn(&conn)?;
        Ok(self.stats())
    }

    /// O(1) concurrent read lookup of `(content_hash, privacy)` for file-level Merkle CDC skip.
    pub fn get_doc_index_state(&self, rel_path: &str) -> KbResult<Option<(String, PrivacyLevel)>> {
        let conn = self.reader()?;
        conn.query_row(
            "SELECT content_hash, privacy FROM documents WHERE rel_path = ?1",
            params![rel_path],
            |r| {
                let hash: String = r.get(0)?;
                let privacy: String = r.get(1)?;
                Ok((hash, PrivacyLevel::parse(&privacy)))
            },
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Concurrent read lookup of a document by `doc_id`.
    pub fn get_document_by_id(&self, doc_id: &str) -> KbResult<Option<CatalogDocument>> {
        let conn = self.reader()?;
        conn.query_row(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents WHERE doc_id = ?1",
            params![doc_id],
            row_to_catalog_doc,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Concurrent read lookup of a document by `rel_path`.
    pub fn get_document_by_path(&self, rel_path: &str) -> KbResult<Option<CatalogDocument>> {
        let conn = self.reader()?;
        conn.query_row(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents WHERE rel_path = ?1",
            params![rel_path],
            row_to_catalog_doc,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Concurrent batch lookup of documents by `doc_id` (eliminates N+1 queries on Stage-4 hydration).
    pub fn get_documents_by_ids(
        &self,
        doc_ids: &[String],
    ) -> KbResult<HashMap<String, CatalogDocument>> {
        if doc_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.reader()?;
        let mut out = HashMap::with_capacity(doc_ids.len());
        for group in doc_ids.chunks(500) {
            let placeholders = vec!["?"; group.len()].join(", ");
            let sql = format!(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents WHERE doc_id IN ({placeholders})"
            );
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params_from_iter(group.iter()), row_to_catalog_doc)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for r in rows {
                let doc = r.map_err(|e| KbError::Storage(e.to_string()))?;
                out.insert(doc.doc_id.clone(), doc);
            }
        }
        Ok(out)
    }

    /// Concurrent batch lookup of chunk manifests by `chunk_id` (eliminates N+1 queries).
    pub fn get_chunk_manifests(
        &self,
        chunk_ids: &[String],
    ) -> KbResult<HashMap<String, CatalogChunkManifest>> {
        if chunk_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.reader()?;
        let mut out = HashMap::with_capacity(chunk_ids.len());
        for group in chunk_ids.chunks(500) {
            let placeholders = vec!["?"; group.len()].join(", ");
            let sql = format!(
                "SELECT chunk_id, doc_id, parent_heading_id, chunk_idx, section_breadcrumb,
                        line_start, line_end, byte_start, byte_end, token_count, is_atomic_block,
                        is_pinned_callout, chunk_hash, embedding_space_id, updated_at
                 FROM chunks_manifest WHERE chunk_id IN ({placeholders})"
            );
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params_from_iter(group.iter()), row_to_chunk_manifest)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for r in rows {
                let manifest = r.map_err(|e| KbError::Storage(e.to_string()))?;
                out.insert(manifest.chunk_id.clone(), manifest);
            }
        }
        Ok(out)
    }

    /// Concurrent read listing of long documents with their PageIndex L1 headings (for tree/frontier ToC).
    pub fn list_long_docs_toc(
        &self,
        min_tokens: usize,
        exclude_local_only: bool,
        include_proposed: bool,
        limit: usize,
    ) -> KbResult<Vec<(CatalogDocument, Vec<CatalogHeading>)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.reader()?;
        let mut sql = String::from(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents WHERE token_count >= ?1",
        );
        if exclude_local_only {
            sql.push_str(" AND privacy != 'local_only'");
        }
        if !include_proposed {
            sql.push_str(" AND status != 'proposed'");
        }
        sql.push_str(" ORDER BY token_count DESC, rel_path ASC LIMIT ?2");

        let docs: Vec<CatalogDocument> = {
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params![min_tokens as i64, limit as i64], row_to_catalog_doc)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let mut list = Vec::new();
            for r in rows {
                list.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
            }
            list
        };

        let mut h_stmt = conn
            .prepare(
                "SELECT section_id, doc_id, parent_section_id, level, title, breadcrumb,
                        line_start, line_end, byte_start, byte_end, token_count
                 FROM headings WHERE doc_id = ?1 ORDER BY line_start ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            let rows = h_stmt
                .query_map(params![doc.doc_id], row_to_catalog_heading)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let mut headings = Vec::new();
            for r in rows {
                headings.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
            }
            out.push((doc, headings));
        }
        Ok(out)
    }

    /// Concurrent read listing of incoming links matching any of `target_keys`.
    pub fn list_incoming_links(&self, target_keys: &[String]) -> KbResult<Vec<CatalogLink>> {
        if target_keys.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.reader()?;
        let mut out = Vec::new();
        for group in target_keys.chunks(500) {
            let placeholders = vec!["?"; group.len()].join(", ");
            let sql = format!(
                "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                        valid_from_epoch, valid_until_epoch, source_privacy, created_at
                 FROM links WHERE target_key IN ({placeholders})"
            );
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params_from_iter(group.iter()), row_to_catalog_link)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for r in rows {
                out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
            }
        }
        Ok(out)
    }

    /// Concurrent read listing of all indexed documents ordered by `rel_path`.
    pub fn list_all_documents(&self) -> KbResult<Vec<CatalogDocument>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents ORDER BY rel_path ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_catalog_doc)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Concurrent read lookup of a single chunk manifest row by `chunk_id`.
    pub fn get_chunk_manifest(&self, chunk_id: &str) -> KbResult<Option<CatalogChunkManifest>> {
        let conn = self.reader()?;
        conn.query_row(
            "SELECT chunk_id, doc_id, parent_heading_id, chunk_idx, section_breadcrumb,
                    line_start, line_end, byte_start, byte_end, token_count, is_atomic_block,
                    is_pinned_callout, chunk_hash, embedding_space_id, updated_at
             FROM chunks_manifest WHERE chunk_id = ?1",
            params![chunk_id],
            row_to_chunk_manifest,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Concurrent read listing of chunk manifests for a document ordered by `chunk_idx`.
    pub fn list_doc_chunks(&self, doc_id: &str) -> KbResult<Vec<CatalogChunkManifest>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT chunk_id, doc_id, parent_heading_id, chunk_idx, section_breadcrumb,
                        line_start, line_end, byte_start, byte_end, token_count, is_atomic_block,
                        is_pinned_callout, chunk_hash, embedding_space_id, updated_at
                 FROM chunks_manifest WHERE doc_id = ?1 ORDER BY chunk_idx ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![doc_id], row_to_chunk_manifest)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Concurrent read listing of L1 PageIndex headings for a document ordered by `line_start`.
    pub fn list_doc_headings(&self, doc_id: &str) -> KbResult<Vec<CatalogHeading>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT section_id, doc_id, parent_section_id, level, title, breadcrumb,
                        line_start, line_end, byte_start, byte_end, token_count
                 FROM headings WHERE doc_id = ?1 ORDER BY line_start ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![doc_id], row_to_catalog_heading)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// O(1) primary-key lookup of a single heading section by exact `section_id`.
    pub fn get_heading_by_id(&self, section_id: &str) -> KbResult<Option<CatalogHeading>> {
        let trimmed = section_id.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let conn = self.reader()?;
        conn.query_row(
            "SELECT section_id, doc_id, parent_section_id, level, title, breadcrumb,
                    line_start, line_end, byte_start, byte_end, token_count
             FROM headings WHERE section_id = ?1",
            params![trimmed],
            row_to_catalog_heading,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Resolve a heading within `doc_id` by exact `section_id`, fragment slug (`#slug` or `slug`),
    /// disambiguated breadcrumb (`# Overview > ## Retry Policy` or `Overview > Retry Policy`), or
    /// plain heading title (case-insensitive). Scoped strictly to `doc_id` (`O(headings_in_doc)`).
    pub fn find_heading_by_id_or_breadcrumb(
        &self,
        doc_id: &str,
        selector: &str,
    ) -> KbResult<Option<CatalogHeading>> {
        let sel = selector.trim();
        if doc_id.trim().is_empty() || sel.is_empty() {
            return Ok(None);
        }

        // Fast O(1) PK path for exact `section_id` or `<doc_id>#<slug>`.
        if let Some(h) = self.get_heading_by_id(sel)?
            && h.doc_id == doc_id
        {
            return Ok(Some(h));
        }
        let prefixed = format!("{doc_id}#{}", sel.trim_start_matches('#'));
        if let Some(h) = self.get_heading_by_id(&prefixed)?
            && h.doc_id == doc_id
        {
            return Ok(Some(h));
        }

        let headings = self.list_doc_headings(doc_id)?;
        if headings.is_empty() {
            return Ok(None);
        }

        // 1. Case-insensitive section_id match
        if let Some(h) = headings.iter().find(|h| {
            h.section_id.eq_ignore_ascii_case(sel) || h.section_id.eq_ignore_ascii_case(&prefixed)
        }) {
            return Ok(Some(h.clone()));
        }

        // 2. Exact case-insensitive breadcrumb match
        if let Some(h) = headings
            .iter()
            .find(|h| h.breadcrumb.eq_ignore_ascii_case(sel))
        {
            return Ok(Some(h.clone()));
        }

        // 3. Normalized breadcrumb match (strips leading `#` per `>` segment)
        let norm_sel_bc = normalize_breadcrumb_selector(sel);
        if !norm_sel_bc.is_empty()
            && let Some(h) = headings
                .iter()
                .find(|h| normalize_breadcrumb_selector(&h.breadcrumb) == norm_sel_bc)
        {
            return Ok(Some(h.clone()));
        }

        // 4. Case-insensitive plain heading title match
        let plain_title = sel.trim_start_matches('#').trim();
        if !plain_title.is_empty()
            && let Some(h) = headings
                .iter()
                .find(|h| h.title.eq_ignore_ascii_case(plain_title))
        {
            return Ok(Some(h.clone()));
        }

        // 5. Case-insensitive fragment slug match (`doc_id#<slug>`)
        let frag = sel.trim_start_matches('#').trim();
        let frag_slug = slugify_selector(frag);
        if !frag.is_empty()
            && let Some(h) = headings.iter().find(|h| {
                h.section_id
                    .split_once('#')
                    .map(|(_, s)| s.eq_ignore_ascii_case(frag) || s.eq_ignore_ascii_case(&frag_slug))
                    .unwrap_or(false)
            })
        {
            return Ok(Some(h.clone()));
        }

        Ok(None)
    }

    /// O(1) primary-key join returning the parent heading of `section_id`, if any.
    pub fn get_parent_heading(&self, section_id: &str) -> KbResult<Option<CatalogHeading>> {
        let trimmed = section_id.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let conn = self.reader()?;
        conn.query_row(
            "SELECT p.section_id, p.doc_id, p.parent_section_id, p.level, p.title, p.breadcrumb,
                    p.line_start, p.line_end, p.byte_start, p.byte_end, p.token_count
             FROM headings c
             JOIN headings p ON p.section_id = c.parent_section_id
             WHERE c.section_id = ?1",
            params![trimmed],
            row_to_catalog_heading,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    /// Resolve a document target specified as `doc_id`, vault-relative `rel_path`, `kb://` URI
    /// (`kb://doc/...`, `kb://outline/...`, `kb://toc/...`, `kb://links/...`, `kb://claims/...`),
    /// `doc:<path>` key, `[[wikilink]]`, or bare filename stem using indexed O(1)/O(log N) lookups.
    pub fn resolve_doc_id_or_path(&self, target: &str) -> KbResult<Option<CatalogDocument>> {
        let conn = self.reader()?;
        resolve_doc_target_on_conn(&conn, target)
    }

    /// O(deg) lookup of outgoing and incoming typed links incident on `doc_id`
    /// (uses `idx_links_src` and `idx_links_dst` with zero full-table scans).
    pub fn list_doc_links_for_traverse(&self, doc_id: &str) -> KbResult<DocLinksSummary> {
        self.list_doc_links_for_traverse_filtered(doc_id, false)
    }

    /// O(deg) lookup of outgoing and incoming typed links incident on `doc_id`, optionally
    /// excluding `local_only` documents and links from `local_only` sources fail-closed.
    pub fn list_doc_links_for_traverse_filtered(
        &self,
        doc_id: &str,
        exclude_local_only: bool,
    ) -> KbResult<DocLinksSummary> {
        let Some(doc) = self.get_document_by_id(doc_id)? else {
            return Ok(DocLinksSummary {
                doc_id: doc_id.to_string(),
                rel_path: String::new(),
                outgoing: Vec::new(),
                incoming: Vec::new(),
            });
        };
        if exclude_local_only && doc.privacy == PrivacyLevel::LocalOnly {
            return Ok(DocLinksSummary {
                doc_id: doc.doc_id,
                rel_path: String::new(),
                outgoing: Vec::new(),
                incoming: Vec::new(),
            });
        }

        let conn = self.reader()?;
        let out_sql = if exclude_local_only {
            "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                    valid_from_epoch, valid_until_epoch, source_privacy, created_at
             FROM links
             WHERE source_doc_id = ?1 AND source_privacy != 'local_only'
             ORDER BY edge_kind ASC, target_key ASC, link_id ASC"
        } else {
            "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                    valid_from_epoch, valid_until_epoch, source_privacy, created_at
             FROM links
             WHERE source_doc_id = ?1
             ORDER BY edge_kind ASC, target_key ASC, link_id ASC"
        };
        let mut outgoing = Vec::new();
        {
            let mut stmt = conn
                .prepare(out_sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params![doc.doc_id], row_to_catalog_link)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for r in rows {
                let link = r.map_err(|e| KbError::Storage(e.to_string()))?;
                if exclude_local_only
                    && resolve_doc_target_on_conn(&conn, &link.target_key)?
                        .is_some_and(|dst| dst.privacy == PrivacyLevel::LocalOnly)
                {
                    continue;
                }
                outgoing.push(link);
            }
        }

        let candidate_keys = build_doc_target_keys(&doc);
        let mut incoming = Vec::new();
        let mut seen_in: HashSet<String> = HashSet::new();
        for group in candidate_keys.chunks(500) {
            let placeholders = vec!["?"; group.len()].join(", ");
            let mut in_sql = format!(
                "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                        valid_from_epoch, valid_until_epoch, source_privacy, created_at
                 FROM links
                 WHERE target_key IN ({placeholders}) AND source_doc_id != ?{}",
                group.len() + 1
            );
            if exclude_local_only {
                in_sql.push_str(" AND source_privacy != 'local_only'");
            }
            in_sql.push_str(" ORDER BY edge_kind ASC, source_doc_id ASC, link_id ASC");

            let mut bound: Vec<String> = Vec::with_capacity(group.len() + 1);
            bound.extend(group.iter().cloned());
            bound.push(doc.doc_id.clone());

            let mut stmt = conn
                .prepare(&in_sql)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), row_to_catalog_link)
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for r in rows {
                let link = r.map_err(|e| KbError::Storage(e.to_string()))?;
                if seen_in.insert(link.link_id.clone()) {
                    incoming.push(link);
                }
            }
        }

        Ok(DocLinksSummary {
            doc_id: doc.doc_id,
            rel_path: doc.rel_path,
            outgoing,
            incoming,
        })
    }

    /// Return all active, non-`local_only`, non-`proposed/` documents eligible for the
    /// `kb://standards/hot-core` CAG constitution (`pinned = 1 OR authority_tier = 'canonical_standard'`),
    /// ordered deterministically by semantic `authority_tier DESC, pinned DESC, rel_path ASC`.
    pub fn list_hot_core_candidates(&self) -> KbResult<Vec<CatalogDocument>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents
                 WHERE status = 'active'
                   AND privacy != 'local_only'
                   AND trust_tier != 'untrusted_external'
                   AND LOWER(rel_path) NOT LIKE 'proposed/%'
                   AND LOWER(rel_path) NOT LIKE 'raw/%'
                   AND (pinned = 1 OR authority_tier = 'canonical_standard')
                 ORDER BY
                   CASE authority_tier
                     WHEN 'canonical_standard' THEN 5
                     WHEN 'decision_record' THEN 4
                     WHEN 'architecture_spec' THEN 3
                     WHEN 'operational_memory' THEN 2
                     WHEN 'external_doc' THEN 1
                     ELSE 0
                   END DESC,
                   pinned DESC,
                   rel_path ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_catalog_doc)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Return a deterministic taxonomy summary (domains, libraries with distinct sorted
    /// `version_range`s, doc counts by `doc_type`, total active docs) excluding `local_only`
    /// and `proposed/` documents.
    pub fn catalog_taxonomy_summary(&self) -> KbResult<CatalogTaxonomySummary> {
        self.catalog_taxonomy_summary_filtered(|_| true)
    }

    /// Return a deterministic taxonomy summary with an additional live path predicate
    /// (e.g. `|p| !privacy_fence.is_local_only(p)`) to guarantee zero live-edit privacy leakage.
    pub fn catalog_taxonomy_summary_filtered<F>(
        &self,
        allow_rel_path: F,
    ) -> KbResult<CatalogTaxonomySummary>
    where
        F: Fn(&str) -> bool,
    {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT rel_path, doc_type, domain, library, version_range
                 FROM documents
                 WHERE status = 'active'
                   AND privacy != 'local_only'
                   AND LOWER(rel_path) NOT LIKE 'proposed/%'
                 ORDER BY rel_path ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                ))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let mut total_active_docs = 0usize;
        let mut domains: BTreeMap<String, usize> = BTreeMap::new();
        let mut doc_counts_by_type: BTreeMap<String, usize> = BTreeMap::new();
        let mut lib_acc: BTreeMap<String, (BTreeSet<String>, usize)> = BTreeMap::new();

        for row in rows {
            let (rel_path, doc_type, domain, library, version_range) =
                row.map_err(|e| KbError::Storage(e.to_string()))?;
            if !allow_rel_path(&rel_path) {
                continue;
            }
            total_active_docs += 1;

            let clean_type = doc_type.trim().to_ascii_lowercase();
            let type_key = if clean_type.is_empty() {
                "note".to_string()
            } else {
                clean_type
            };
            *doc_counts_by_type.entry(type_key).or_insert(0) += 1;

            if let Some(dom) = domain
                && let Some(slug) = normalize_taxonomy_slug(&dom)
            {
                *domains.entry(slug).or_insert(0) += 1;
            }

            if let Some(lib) = library
                && let Some(slug) = normalize_taxonomy_slug(&lib)
            {
                let entry = lib_acc.entry(slug).or_default();
                entry.1 += 1;
                if let Some(vr) = version_range {
                    let clean_vr = vr.trim();
                    if !clean_vr.is_empty() {
                        entry.0.insert(clean_vr.to_string());
                    }
                }
            }
        }

        let libraries = lib_acc
            .into_iter()
            .map(|(library, (ranges, doc_count))| LibraryVersionSummary {
                library,
                version_ranges: ranges.into_iter().collect(),
                doc_count,
            })
            .collect();

        Ok(CatalogTaxonomySummary {
            total_active_docs,
            domains,
            libraries,
            doc_counts_by_type,
        })
    }

    /// Update `superseded_by` on `target_doc_id` and incrementally refresh `temporal_conflicts_cache`.
    pub fn set_document_superseded_by(
        &self,
        target_doc_id: &str,
        superseded_by: Option<&str>,
    ) -> KbResult<bool> {
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let now = Utc::now().timestamp();
        let clean = superseded_by
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let updated = tx
            .execute(
                "UPDATE documents SET superseded_by = ?1, updated_at = ?2 WHERE doc_id = ?3",
                params![clean, now, target_doc_id],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut conflict_delta: isize = 0;
        if updated > 0
            && let Some(doc) = load_doc_by_id_on_conn(&tx, target_doc_id)?
        {
            let (delta, _) = refresh_conflicts_for_doc_in_tx(&tx, &doc, now)?;
            conflict_delta += delta;
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        AtomicCatalogCounters::apply_delta(&self.counters.conflict_count, conflict_delta);
        Ok(updated > 0)
    }

    /// Reconcile reverse `superseded_by` links across all active documents declaring `supersedes`
    /// (respecting privacy boundaries so `local_only` docs never leak paths onto `standard` docs)
    /// and keep `temporal_conflicts_cache` synchronized. Returns the count of updated targets.
    pub fn reconcile_supersession_links(&self) -> KbResult<usize> {
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let now = Utc::now().timestamp();

        let superseders: Vec<CatalogDocument> = {
            let mut stmt = tx
                .prepare(
                    "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                            trust_tier, privacy, pinned, domain, scope, library, version_range,
                            version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                            source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                            content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                     FROM documents
                     WHERE status != 'proposed'
                       AND supersedes_json != '[]'
                       AND LOWER(rel_path) NOT LIKE 'proposed/%'
                     ORDER BY
                       CASE status WHEN 'active' THEN 0 ELSE 1 END ASC,
                       rel_path ASC",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            stmt.query_map([], row_to_catalog_doc)
                .map_err(|e| KbError::Storage(e.to_string()))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| KbError::Storage(e.to_string()))?
        };

        let mut updated_count = 0usize;
        let mut conflict_delta: isize = 0;

        for newer in &superseders {
            let (changed_ids, c_delta) =
                apply_reverse_supersession_for_doc_in_tx(&tx, newer, now)?;
            updated_count += changed_ids.len();
            conflict_delta += c_delta;
            let (self_delta, _) = refresh_conflicts_for_doc_in_tx(&tx, newer, now)?;
            conflict_delta += self_delta;
        }

        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        AtomicCatalogCounters::apply_delta(&self.counters.conflict_count, conflict_delta);
        Ok(updated_count)
    }

    /// Concurrent read listing of outgoing deterministic links for a document.
    pub fn list_doc_links(&self, doc_id: &str) -> KbResult<Vec<CatalogLink>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                        valid_from_epoch, valid_until_epoch, source_privacy, created_at
                 FROM links WHERE source_doc_id = ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![doc_id], row_to_catalog_link)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Concurrent read listing of all links in the catalog (used at boot to build `FrozenCsr`).
    pub fn list_all_links(&self) -> KbResult<Vec<CatalogLink>> {
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                        valid_from_epoch, valid_until_epoch, source_privacy, created_at
                 FROM links",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_catalog_link)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Atomically commit a document, its Merkle chunk diff, headings, links, standalone
    /// `lance_outbox` rows, and incremental `temporal_conflicts_cache` refresh in ONE SQLite WAL tx.
    pub fn upsert_document_bundle(
        &self,
        bundle: &CatalogDocumentBundle,
    ) -> KbResult<CatalogUpsertOutcome> {
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let now = Utc::now().timestamp();
        let mut doc = bundle.doc.clone();
        if doc.chunk_merkle_root.is_empty() {
            doc.chunk_merkle_root = compute_chunk_merkle_root(&bundle.chunks);
        }
        if doc.version_range.is_some()
            && (doc.version_min_num.is_none() || doc.version_max_num.is_none())
            && let Ok(bounds) = version_range_bounds(doc.version_range.as_deref().unwrap_or(""))
        {
            doc.version_min_num = Some(bounds.version_min_num);
            doc.version_max_num = Some(bounds.version_max_num);
        }

        // Handle rare rel_path collision with a different doc_id cleanly.
        let path_owner: Option<String> = tx
            .query_row(
                "SELECT doc_id FROM documents WHERE rel_path = ?1",
                params![doc.rel_path],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut outbox_added = 0usize;
        let mut doc_delta: isize = 0;
        let mut chunk_delta: isize = 0;
        let mut heading_delta: isize = 0;
        let mut link_delta: isize = 0;
        let mut conflict_delta: isize = 0;

        if let Some(other_doc_id) = path_owner
            && other_doc_id != doc.doc_id
        {
            let deleted = delete_doc_in_tx(&tx, &other_doc_id, now)?;
            outbox_added += deleted.outbox_enqueued;
            doc_delta -= 1;
            chunk_delta -= deleted.chunks_deleted as isize;
            heading_delta -= deleted.headings_deleted as isize;
            link_delta -= deleted.links_deleted as isize;
            conflict_delta -= deleted.conflicts_deleted as isize;
        }

        // Snapshot previous document metadata & chunks for 2-level Merkle diffing.
        let prev_doc: Option<CatalogDocument> = tx
            .query_row(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents WHERE doc_id = ?1",
                params![doc.doc_id],
                row_to_catalog_doc,
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let filter_meta_changed = prev_doc.as_ref().is_none_or(|old| {
            old.title != doc.title
                || old.privacy != doc.privacy
                || old.status != doc.status
                || old.trust_tier != doc.trust_tier
                || old.doc_type != doc.doc_type
                || old.authority_tier != doc.authority_tier
                || old.domain != doc.domain
                || old.scope != doc.scope
                || old.library != doc.library
                || old.version_range != doc.version_range
                || old.version_min_num != doc.version_min_num
                || old.version_max_num != doc.version_max_num
                || old.valid_from_epoch != doc.valid_from_epoch
                || old.valid_until_epoch != doc.valid_until_epoch
                || old.rel_path != doc.rel_path
        });

        let mut prev_chunks: HashMap<String, (String, Option<String>)> = HashMap::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT chunk_id, chunk_hash, embedding_space_id
                     FROM chunks_manifest WHERE doc_id = ?1",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params![doc.doc_id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Option<String>>(2)?,
                    ))
                })
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for row in rows {
                let (cid, hash, space) = row.map_err(|e| KbError::Storage(e.to_string()))?;
                prev_chunks.insert(cid, (hash, space));
            }
        }

        let tags_json = serde_json::to_string(&doc.tags).unwrap_or_else(|_| "[]".into());
        let applies_to_json =
            serde_json::to_string(&doc.applies_to).unwrap_or_else(|_| "[]".into());
        let supersedes_json =
            serde_json::to_string(&doc.supersedes).unwrap_or_else(|_| "[]".into());

        if prev_doc.is_none() {
            doc_delta += 1;
        }

        // If this document didn't explicitly declare `superseded_by`, inherit reverse supersession
        // from any already-indexed active, privacy-compatible document that supersedes it.
        if doc
            .superseded_by
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
            && let Some(active_superseder) = find_active_superseder_in_tx(&tx, &doc)?
        {
            doc.superseded_by = Some(active_superseder);
        }

        tx.execute(
            "INSERT INTO documents (
                 doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                 trust_tier, privacy, pinned, domain, scope, library, version_range,
                 version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                 source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                 content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             ) VALUES (
                 ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                 ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28
             )
             ON CONFLICT(doc_id) DO UPDATE SET
                 rel_path = excluded.rel_path,
                 title = excluded.title,
                 doc_type = excluded.doc_type,
                 authority_tier = excluded.authority_tier,
                 status = excluded.status,
                 superseded_by = excluded.superseded_by,
                 trust_tier = excluded.trust_tier,
                 privacy = excluded.privacy,
                 pinned = excluded.pinned,
                 domain = excluded.domain,
                 scope = excluded.scope,
                 library = excluded.library,
                 version_range = excluded.version_range,
                 version_min_num = excluded.version_min_num,
                 version_max_num = excluded.version_max_num,
                 tags_json = excluded.tags_json,
                 applies_to_json = excluded.applies_to_json,
                 supersedes_json = excluded.supersedes_json,
                 source_url = excluded.source_url,
                 valid_from_epoch = excluded.valid_from_epoch,
                 valid_until_epoch = excluded.valid_until_epoch,
                 content_hash = excluded.content_hash,
                 chunk_merkle_root = excluded.chunk_merkle_root,
                 token_count = excluded.token_count,
                 l0_abstract = excluded.l0_abstract,
                 updated_at = excluded.updated_at",
            params![
                doc.doc_id,
                doc.rel_path,
                doc.title,
                doc.doc_type,
                doc.authority_tier.as_str(),
                doc.status.as_str(),
                doc.superseded_by,
                doc.trust_tier.as_str(),
                doc.privacy.as_str(),
                if doc.pinned { 1i64 } else { 0i64 },
                doc.domain,
                doc.scope,
                doc.library,
                doc.version_range,
                doc.version_min_num,
                doc.version_max_num,
                tags_json,
                applies_to_json,
                supersedes_json,
                doc.source_url,
                doc.valid_from_epoch,
                doc.valid_until_epoch,
                doc.ingested_at_epoch,
                doc.content_hash,
                doc.chunk_merkle_root,
                doc.token_count as i64,
                doc.l0_abstract,
                doc.updated_at,
            ],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

        let mut outcome = CatalogUpsertOutcome::default();
        let mut incoming_ids: HashSet<&str> = HashSet::with_capacity(bundle.chunks.len());

        for staged in &bundle.chunks {
            let ch = &staged.manifest;
            let is_new_incoming = incoming_ids.insert(ch.chunk_id.as_str());
            let target_space = ch
                .embedding_space_id
                .clone()
                .or_else(|| bundle.embedding_space_id.clone());

            let prev = prev_chunks.get(&ch.chunk_id);
            let is_unchanged = prev.is_some_and(|(old_hash, old_space)| {
                !filter_meta_changed && old_hash == &ch.chunk_hash && old_space == &target_space
            });

            if prev.is_none() && is_new_incoming {
                chunk_delta += 1;
            }

            tx.execute(
                "INSERT INTO chunks_manifest (
                     chunk_id, doc_id, parent_heading_id, chunk_idx, section_breadcrumb,
                     line_start, line_end, byte_start, byte_end, token_count, is_atomic_block,
                     is_pinned_callout, chunk_hash, embedding_space_id, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
                 ON CONFLICT(chunk_id) DO UPDATE SET
                     doc_id = excluded.doc_id,
                     parent_heading_id = excluded.parent_heading_id,
                     chunk_idx = excluded.chunk_idx,
                     section_breadcrumb = excluded.section_breadcrumb,
                     line_start = excluded.line_start,
                     line_end = excluded.line_end,
                     byte_start = excluded.byte_start,
                     byte_end = excluded.byte_end,
                     token_count = excluded.token_count,
                     is_atomic_block = excluded.is_atomic_block,
                     is_pinned_callout = excluded.is_pinned_callout,
                     chunk_hash = excluded.chunk_hash,
                     embedding_space_id = excluded.embedding_space_id,
                     updated_at = excluded.updated_at",
                params![
                    ch.chunk_id,
                    doc.doc_id,
                    ch.parent_heading_id,
                    ch.chunk_idx as i64,
                    ch.section_breadcrumb,
                    ch.line_start as i64,
                    ch.line_end as i64,
                    ch.byte_start as i64,
                    ch.byte_end as i64,
                    ch.token_count as i64,
                    if ch.is_atomic_block { 1i64 } else { 0i64 },
                    if ch.is_pinned_callout { 1i64 } else { 0i64 },
                    ch.chunk_hash,
                    target_space,
                    ch.updated_at,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;

            if is_unchanged {
                outcome.chunks_unchanged += 1;
                continue;
            }

            // If a chunk migrated between vector spaces (e.g. cloud <-> local_only), emit a
            // delete tombstone against the old space so zero cross-space ghost vectors remain.
            if let Some((_, Some(old_space))) = prev
                && target_space.as_deref() != Some(old_space.as_str())
            {
                enqueue_outbox_in_tx(
                    &tx,
                    OutboxTableKind::ChunksVec,
                    Some(old_space.as_str()),
                    &ch.chunk_id,
                    &doc.doc_id,
                    OutboxOp::Delete,
                    None,
                    None,
                    now,
                )?;
                outbox_added += 1;
            }

            let staged_json = staged
                .staged_doc
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .map_err(|e| KbError::Storage(format!("serialize staged chunk doc: {e}")))?;

            enqueue_outbox_in_tx(
                &tx,
                OutboxTableKind::ChunksFts,
                None,
                &ch.chunk_id,
                &doc.doc_id,
                OutboxOp::Upsert,
                Some(ch.chunk_hash.as_str()),
                staged_json.as_deref(),
                now,
            )?;
            outbox_added += 1;

            if let Some(ref space_id) = target_space {
                enqueue_outbox_in_tx(
                    &tx,
                    OutboxTableKind::ChunksVec,
                    Some(space_id.as_str()),
                    &ch.chunk_id,
                    &doc.doc_id,
                    OutboxOp::Upsert,
                    Some(ch.chunk_hash.as_str()),
                    staged_json.as_deref(),
                    now,
                )?;
                outbox_added += 1;
            }
            outcome.chunks_enqueued_upsert += 1;
        }

        // Remove chunks that no longer exist in the updated document and enqueue delete tombstones.
        for (old_chunk_id, (_, old_space)) in &prev_chunks {
            if incoming_ids.contains(old_chunk_id.as_str()) {
                continue;
            }
            let removed = tx
                .execute(
                    "DELETE FROM chunks_manifest WHERE chunk_id = ?1",
                    params![old_chunk_id],
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            chunk_delta -= removed as isize;

            enqueue_outbox_in_tx(
                &tx,
                OutboxTableKind::ChunksFts,
                None,
                old_chunk_id,
                &doc.doc_id,
                OutboxOp::Delete,
                None,
                None,
                now,
            )?;
            outbox_added += 1;

            if let Some(space_id) = old_space {
                enqueue_outbox_in_tx(
                    &tx,
                    OutboxTableKind::ChunksVec,
                    Some(space_id.as_str()),
                    old_chunk_id,
                    &doc.doc_id,
                    OutboxOp::Delete,
                    None,
                    None,
                    now,
                )?;
                outbox_added += 1;
            }
            outcome.chunks_enqueued_delete += 1;
        }

        // Replace headings for this document.
        let prev_headings = tx
            .execute(
                "DELETE FROM headings WHERE doc_id = ?1",
                params![doc.doc_id],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        heading_delta -= prev_headings as isize;
        for h in &bundle.headings {
            tx.execute(
                "INSERT INTO headings (
                     section_id, doc_id, parent_section_id, level, title, breadcrumb,
                     line_start, line_end, byte_start, byte_end, token_count
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    h.section_id,
                    doc.doc_id,
                    h.parent_section_id,
                    h.level as i64,
                    h.title,
                    h.breadcrumb,
                    h.line_start as i64,
                    h.line_end as i64,
                    h.byte_start as i64,
                    h.byte_end as i64,
                    h.token_count as i64,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
            heading_delta += 1;
        }

        // Replace outgoing links for this document.
        let prev_links = tx
            .execute(
                "DELETE FROM links WHERE source_doc_id = ?1",
                params![doc.doc_id],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        link_delta -= prev_links as isize;
        for link in &bundle.links {
            tx.execute(
                "INSERT INTO links (
                     link_id, source_doc_id, target_key, edge_kind, weight, evidence_span,
                     valid_from_epoch, valid_until_epoch, source_privacy, created_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    link.link_id,
                    doc.doc_id,
                    link.target_key,
                    link.edge_kind,
                    link.weight as f64,
                    link.evidence_span,
                    link.valid_from_epoch,
                    link.valid_until_epoch,
                    link.source_privacy.as_str(),
                    link.created_at,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
            link_delta += 1;
        }

        // Propagate reverse `superseded_by` links when a non-proposed doc declares `supersedes`,
        // and clean up stale reverse pointers if `supersedes` was edited, doc became `proposed`,
        // or doc escalated to `local_only` (preventing secret path leakage onto `standard` docs).
        if doc.privacy == PrivacyLevel::LocalOnly {
            tx.execute(
                "UPDATE documents SET superseded_by = NULL, updated_at = ?1
                 WHERE (superseded_by = ?2 OR superseded_by = ?3)
                   AND privacy != 'local_only'",
                params![now, doc.rel_path, doc.doc_id],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
            if let Some(ref old) = prev_doc
                && old.rel_path != doc.rel_path
            {
                tx.execute(
                    "UPDATE documents SET superseded_by = NULL, updated_at = ?1
                     WHERE superseded_by = ?2 AND privacy != 'local_only'",
                    params![now, old.rel_path],
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            }
        }
        if let Some(ref old) = prev_doc
            && !old.supersedes.is_empty()
            && (doc.status == DocStatus::Proposed || old.supersedes != doc.supersedes)
        {
            tx.execute(
                "UPDATE documents SET superseded_by = NULL, updated_at = ?1 WHERE superseded_by = ?2",
                params![now, old.rel_path],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }
        if doc.status != DocStatus::Proposed
            && !doc.supersedes.is_empty()
            && !doc.rel_path.to_ascii_lowercase().starts_with("proposed/")
        {
            let (_, rev_c_delta) = apply_reverse_supersession_for_doc_in_tx(&tx, &doc, now)?;
            conflict_delta += rev_c_delta;
        }

        // Incrementally refresh materialized temporal_conflicts_cache for this doc.
        let (refreshed_delta, conflicts_refreshed) =
            refresh_conflicts_for_doc_in_tx(&tx, &doc, now)?;
        conflict_delta += refreshed_delta;
        outcome.conflicts_refreshed = conflicts_refreshed;
        outcome.outbox_rows_enqueued = outbox_added;

        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;

        // Update atomic in-memory counters only after commit succeeds.
        AtomicCatalogCounters::apply_delta(&self.counters.doc_count, doc_delta);
        AtomicCatalogCounters::apply_delta(&self.counters.chunk_count, chunk_delta);
        AtomicCatalogCounters::apply_delta(&self.counters.heading_count, heading_delta);
        AtomicCatalogCounters::apply_delta(&self.counters.link_count, link_delta);
        AtomicCatalogCounters::apply_delta(
            &self.counters.pending_outbox_count,
            outbox_added as isize,
        );
        AtomicCatalogCounters::apply_delta(&self.counters.conflict_count, conflict_delta);

        Ok(outcome)
    }

    /// Atomically delete a document by `doc_id` AND enqueue durable non-cascading `delete`
    /// tombstones into `lance_outbox` inside the SAME SQLite WAL transaction.
    pub fn delete_document_by_id(&self, doc_id: &str) -> KbResult<bool> {
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let now = Utc::now().timestamp();
        let res = delete_doc_in_tx(&tx, doc_id, now)?;
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;

        if res.deleted {
            AtomicCatalogCounters::apply_delta(&self.counters.doc_count, -1);
            AtomicCatalogCounters::apply_delta(
                &self.counters.chunk_count,
                -(res.chunks_deleted as isize),
            );
            AtomicCatalogCounters::apply_delta(
                &self.counters.heading_count,
                -(res.headings_deleted as isize),
            );
            AtomicCatalogCounters::apply_delta(
                &self.counters.link_count,
                -(res.links_deleted as isize),
            );
            AtomicCatalogCounters::apply_delta(
                &self.counters.conflict_count,
                -(res.conflicts_deleted as isize),
            );
            AtomicCatalogCounters::apply_delta(
                &self.counters.pending_outbox_count,
                res.outbox_enqueued as isize,
            );
        }
        Ok(res.deleted)
    }

    /// Atomically delete a document by `rel_path` AND enqueue durable non-cascading `delete`
    /// tombstones into `lance_outbox` inside the SAME SQLite WAL transaction.
    pub fn delete_document_by_path(&self, rel_path: &str) -> KbResult<bool> {
        let doc_id: Option<String> = {
            let conn = self.reader()?;
            conn.query_row(
                "SELECT doc_id FROM documents WHERE rel_path = ?1",
                params![rel_path],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?
        };
        let Some(doc_id) = doc_id else {
            return Ok(false);
        };
        self.delete_document_by_id(&doc_id)
    }

    /// Sweep indexed documents against a live [`LocalOnlyPrivacyFence`], atomically updating
    /// `documents.privacy`, `links.source_privacy`, `temporal_conflicts_cache.privacy_scope`,
    /// AND enqueuing `update_privacy` outbox rows in the SAME SQLite transaction.
    pub fn reconcile_privacy_with_fence(
        &self,
        fence: &LocalOnlyPrivacyFence,
        known_spaces: &[String],
    ) -> KbResult<PrivacySweepStats> {
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let now = Utc::now().timestamp();

        let docs: Vec<(String, String, String)> = {
            let mut stmt = tx
                .prepare("SELECT doc_id, rel_path, privacy FROM documents ORDER BY rel_path ASC")
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let mut list = Vec::new();
            for row in rows {
                list.push(row.map_err(|e| KbError::Storage(e.to_string()))?);
            }
            list
        };

        let mut stats = PrivacySweepStats {
            scanned_docs: docs.len(),
            ..Default::default()
        };
        let mut outbox_added = 0usize;

        for (doc_id, rel_path, privacy_str) in docs {
            let current = PrivacyLevel::parse(&privacy_str);
            let fenced = fence.is_local_only(&rel_path);
            let target = if fenced {
                PrivacyLevel::LocalOnly
            } else if current == PrivacyLevel::LocalOnly {
                if let Some(vault_root) = fence.vault_root()
                    && let Ok(abs) = kb_core::resolve_vault_path(vault_root, &rel_path)
                    && let Ok(raw) = std::fs::read_to_string(&abs)
                    && let Ok((fm, _)) = kb_core::parse_frontmatter(&raw)
                    && fm.effective_privacy() == PrivacyLevel::Standard
                {
                    PrivacyLevel::Standard
                } else {
                    PrivacyLevel::LocalOnly
                }
            } else {
                current
            };

            if target != current {
                let target_str = target.as_str();
                tx.execute(
                    "UPDATE documents SET privacy = ?1, updated_at = ?2 WHERE doc_id = ?3",
                    params![target_str, now, doc_id],
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
                tx.execute(
                    "UPDATE links SET source_privacy = ?1 WHERE source_doc_id = ?2",
                    params![target_str, doc_id],
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;

                // Fail-closed privacy boundary: if a document escalates to `local_only`, scrub any
                // reverse `superseded_by` pointer referencing it from `standard` documents.
                if target == PrivacyLevel::LocalOnly {
                    tx.execute(
                        "UPDATE documents SET superseded_by = NULL, updated_at = ?1
                         WHERE (superseded_by = ?2 OR superseded_by = ?3)
                           AND privacy != 'local_only'",
                        params![now, rel_path, doc_id],
                    )
                    .map_err(|e| KbError::Storage(e.to_string()))?;
                }

                // Recompute privacy_scope on any cached conflict touching doc_id (fail-closed).
                tx.execute(
                    "UPDATE temporal_conflicts_cache
                     SET privacy_scope = CASE
                         WHEN (SELECT privacy FROM documents WHERE doc_id = temporal_conflicts_cache.doc_a_id) = 'local_only'
                           OR (SELECT privacy FROM documents WHERE doc_id = temporal_conflicts_cache.doc_b_id) = 'local_only'
                         THEN 'local_only'
                         ELSE 'standard'
                     END
                     WHERE doc_a_id = ?1 OR doc_b_id = ?1",
                    params![doc_id],
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;

                let staged_privacy = serde_json::to_string(&target).ok();
                enqueue_outbox_in_tx(
                    &tx,
                    OutboxTableKind::ChunksFts,
                    None,
                    &doc_id,
                    &doc_id,
                    OutboxOp::UpdatePrivacy,
                    None,
                    staged_privacy.as_deref(),
                    now,
                )?;
                outbox_added += 1;

                // Collect chunk spaces for this doc + caller-supplied known spaces.
                let mut spaces: HashSet<String> = known_spaces.iter().cloned().collect();
                {
                    let mut stmt = tx
                        .prepare(
                            "SELECT DISTINCT embedding_space_id FROM chunks_manifest
                             WHERE doc_id = ?1 AND embedding_space_id IS NOT NULL",
                        )
                        .map_err(|e| KbError::Storage(e.to_string()))?;
                    let rows = stmt
                        .query_map(params![doc_id], |r| r.get::<_, String>(0))
                        .map_err(|e| KbError::Storage(e.to_string()))?;
                    for space in rows.flatten() {
                        spaces.insert(space);
                    }
                }
                let mut sorted_spaces: Vec<String> = spaces.into_iter().collect();
                sorted_spaces.sort();
                for space in sorted_spaces {
                    enqueue_outbox_in_tx(
                        &tx,
                        OutboxTableKind::ChunksVec,
                        Some(space.as_str()),
                        &doc_id,
                        &doc_id,
                        OutboxOp::UpdatePrivacy,
                        None,
                        staged_privacy.as_deref(),
                        now,
                    )?;
                    outbox_added += 1;
                }

                match target {
                    PrivacyLevel::LocalOnly => stats.upgraded_to_local_only.push(rel_path.clone()),
                    PrivacyLevel::Standard => stats.downgraded_to_standard.push(rel_path.clone()),
                }
                stats.affected_paths.push(rel_path);
            }
        }

        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        AtomicCatalogCounters::apply_delta(
            &self.counters.pending_outbox_count,
            outbox_added as isize,
        );
        Ok(stats)
    }

    /// Guardrail #1 freshness verification: checks whether a pending `lance_outbox` entry is still
    /// current against `chunks_manifest.chunk_hash` (and newer outbox rows) before doing expensive
    /// embedding/upsert work.
    ///
    /// - `Delete` and `UpdatePrivacy` entries ALWAYS return `Ok(true)`.
    /// - `Upsert` entries for `ChunksFts`/`ChunksVec` return `Ok(false)` if:
    ///   1. The chunk was deleted from `chunks_manifest`,
    ///   2. `outbox.chunk_hash` no longer matches current `chunks_manifest.chunk_hash`,
    ///   3. The chunk migrated to a different `embedding_space_id`, OR
    ///   4. A strictly newer `Upsert` row (`outbox_id > entry.outbox_id`) exists in `lance_outbox`
    ///      for the same `(table_kind, embedding_space_id, target_id)` (e.g. rapid `v1 -> v2 -> v1`
    ///      or metadata-only saves).
    pub fn is_outbox_entry_fresh(&self, entry: &LanceOutboxEntry) -> KbResult<bool> {
        match entry.op {
            OutboxOp::Delete | OutboxOp::UpdatePrivacy => Ok(true),
            OutboxOp::Upsert => {
                let conn = self.reader()?;
                let superseded_by_newer: bool = conn
                    .query_row(
                        "SELECT 1 FROM lance_outbox
                         WHERE outbox_id > ?1
                           AND table_kind = ?2
                           AND target_id = ?3
                           AND op = 'upsert'
                           AND embedding_space_id IS ?4
                         LIMIT 1",
                        params![
                            entry.outbox_id,
                            entry.table_kind.as_str(),
                            entry.target_id,
                            entry.embedding_space_id.as_deref(),
                        ],
                        |_| Ok(true),
                    )
                    .optional()
                    .map_err(|e| KbError::Storage(e.to_string()))?
                    .unwrap_or(false);
                if superseded_by_newer {
                    return Ok(false);
                }

                match entry.table_kind {
                    OutboxTableKind::ChunksFts | OutboxTableKind::ChunksVec => {
                        let current: Option<(String, Option<String>)> = conn
                            .query_row(
                                "SELECT chunk_hash, embedding_space_id
                                 FROM chunks_manifest
                                 WHERE chunk_id = ?1 AND doc_id = ?2",
                                params![entry.target_id, entry.doc_id],
                                |r| Ok((r.get(0)?, r.get(1)?)),
                            )
                            .optional()
                            .map_err(|e| KbError::Storage(e.to_string()))?;

                        let Some((current_hash, current_space)) = current else {
                            return Ok(false);
                        };
                        if let Some(ref expected_hash) = entry.chunk_hash
                            && &current_hash != expected_hash
                        {
                            return Ok(false);
                        }
                        if entry.table_kind == OutboxTableKind::ChunksVec
                            && let Some(ref expected_space) = entry.embedding_space_id
                            && current_space.as_deref() != Some(expected_space.as_str())
                        {
                            return Ok(false);
                        }
                        Ok(true)
                    }
                    OutboxTableKind::ClaimsVec | OutboxTableKind::VisualPages => {
                        let exists: bool = conn
                            .query_row(
                                "SELECT 1 FROM documents WHERE doc_id = ?1",
                                params![entry.doc_id],
                                |_| Ok(true),
                            )
                            .optional()
                            .map_err(|e| KbError::Storage(e.to_string()))?
                            .unwrap_or(false);
                        Ok(exists)
                    }
                }
            }
        }
    }

    /// Guardrail #1 payload resolver for the async outbox reconciler:
    /// 1. Verifies freshness via [`Self::is_outbox_entry_fresh`]; returns `Ok(None)` if superseded/stale.
    /// 2. Uses transient `staged_payload_json` when present (survives mid-flight file moves/renames).
    /// 3. Falls back to slicing canonical `(byte_start..byte_end)` from `vault_root / doc.rel_path`
    ///    when `staged_payload_json` is `None` AND on-disk BLAKE3 matches `doc.content_hash`, returning
    ///    `Ok(None)` cleanly (no error/panic) if the file moved, was deleted, or changed mid-flight.
    pub fn resolve_outbox_chunk_doc(
        &self,
        row: &CatalogOutboxRow,
        vault_root: &Path,
    ) -> KbResult<Option<IndexChunkDoc>> {
        if row.entry.op != OutboxOp::Upsert
            || !matches!(
                row.entry.table_kind,
                OutboxTableKind::ChunksFts | OutboxTableKind::ChunksVec
            )
        {
            return Ok(None);
        }
        if !self.is_outbox_entry_fresh(&row.entry)? {
            return Ok(None);
        }
        if let Some(staged) = row.parse_staged_chunk_doc()? {
            return Ok(Some(staged));
        }

        let Some(doc) = self.get_document_by_id(&row.entry.doc_id)? else {
            return Ok(None);
        };
        let Some(manifest) = self.get_chunk_manifest(&row.entry.target_id)? else {
            return Ok(None);
        };
        if manifest.doc_id != doc.doc_id {
            return Ok(None);
        }

        let Ok(abs_path) = resolve_vault_path(vault_root, &doc.rel_path) else {
            return Ok(None);
        };
        let Ok(raw_bytes) = std::fs::read(&abs_path) else {
            return Ok(None);
        };
        if blake3_hex(&raw_bytes) != doc.content_hash {
            // File was modified on disk after this manifest commit; skip cleanly until new commit arrives.
            return Ok(None);
        }
        let Ok(raw_text) = std::str::from_utf8(&raw_bytes) else {
            return Ok(None);
        };
        if manifest.byte_start > manifest.byte_end
            || manifest.byte_end > raw_text.len()
            || !raw_text.is_char_boundary(manifest.byte_start)
            || !raw_text.is_char_boundary(manifest.byte_end)
        {
            return Ok(None);
        }

        let slice = &raw_text[manifest.byte_start..manifest.byte_end];
        let body = if manifest.section_breadcrumb.is_empty() {
            slice.to_string()
        } else {
            format!("{}\n\n{slice}", manifest.section_breadcrumb)
        };
        let mut tht_parts: Vec<&str> = Vec::new();
        if !doc.title.trim().is_empty() {
            tht_parts.push(doc.title.trim());
        }
        if !manifest.section_breadcrumb.trim().is_empty() {
            tht_parts.push(manifest.section_breadcrumb.trim());
        }
        for tag in &doc.tags {
            let clean = tag.trim();
            if !clean.is_empty() {
                tht_parts.push(clean);
            }
        }
        let title_headings_tags = tht_parts.join(" ");
        let ident_tokens = pretokenize_identifiers(slice);
        let section_id = manifest
            .parent_heading_id
            .clone()
            .unwrap_or_else(|| format!("{}#root", doc.doc_id));

        Ok(Some(IndexChunkDoc {
            chunk_id: manifest.chunk_id,
            doc_id: doc.doc_id,
            rel_path: doc.rel_path,
            section_id,
            chunk_hash: manifest.chunk_hash,
            title_headings_tags,
            ident_tokens,
            body,
            privacy: doc.privacy,
            status: doc.status,
            trust_tier: doc.trust_tier,
            doc_type: doc.doc_type,
            authority_tier: doc.authority_tier,
            domain: doc.domain,
            scope: doc.scope,
            library: doc.library,
            version_range: doc.version_range,
            version_min_num: doc.version_min_num,
            version_max_num: doc.version_max_num,
            valid_from_epoch: doc.valid_from_epoch,
            valid_until_epoch: doc.valid_until_epoch,
            is_pinned_callout: manifest.is_pinned_callout,
        }))
    }

    /// Manually enqueue a standalone `lance_outbox` entry (e.g. for `claims_vec` or `visual_pages`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_outbox_entry(
        &self,
        table_kind: OutboxTableKind,
        embedding_space_id: Option<&str>,
        target_id: &str,
        doc_id: &str,
        op: OutboxOp,
        chunk_hash: Option<&str>,
        staged_payload_json: Option<&str>,
    ) -> KbResult<i64> {
        let conn = self.writer.lock();
        let now = Utc::now().timestamp();
        let id = enqueue_outbox_in_tx(
            &conn,
            table_kind,
            embedding_space_id,
            target_id,
            doc_id,
            op,
            chunk_hash,
            staged_payload_json,
            now,
        )?;
        AtomicCatalogCounters::apply_delta(&self.counters.pending_outbox_count, 1);
        Ok(id)
    }

    /// Fetch up to `limit` pending rows from `lance_outbox` in strict FIFO (`outbox_id ASC`) order.
    pub fn fetch_pending_outbox(&self, limit: usize) -> KbResult<Vec<CatalogOutboxRow>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT outbox_id, table_kind, embedding_space_id, target_id, doc_id,
                        op, chunk_hash, staged_payload_json, enqueued_at, attempts
                 FROM lance_outbox
                 ORDER BY outbox_id ASC
                 LIMIT ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                let table_kind_str: String = r.get(1)?;
                let op_str: String = r.get(5)?;
                Ok(CatalogOutboxRow {
                    entry: LanceOutboxEntry {
                        outbox_id: r.get(0)?,
                        table_kind: OutboxTableKind::parse(&table_kind_str)
                            .unwrap_or(OutboxTableKind::ChunksFts),
                        embedding_space_id: r.get(2)?,
                        target_id: r.get(3)?,
                        doc_id: r.get(4)?,
                        op: OutboxOp::parse(&op_str).unwrap_or(OutboxOp::Upsert),
                        chunk_hash: r.get(6)?,
                        enqueued_at: r.get(8)?,
                        attempts: r.get::<_, i64>(9)?.max(0) as u32,
                    },
                    staged_payload_json: r.get(7)?,
                })
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Acknowledge and delete processed outbox rows atomically after LanceDB commit + `checkout_latest()`.
    pub fn ack_outbox_ids(&self, outbox_ids: &[i64]) -> KbResult<usize> {
        if outbox_ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut removed = 0usize;
        {
            let mut stmt = tx
                .prepare("DELETE FROM lance_outbox WHERE outbox_id = ?1")
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for &id in outbox_ids {
                removed += stmt
                    .execute(params![id])
                    .map_err(|e| KbError::Storage(e.to_string()))?;
            }
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        AtomicCatalogCounters::apply_delta(
            &self.counters.pending_outbox_count,
            -(removed as isize),
        );
        Ok(removed)
    }

    /// Increment `attempts` for transient outbox failures so the reconciler can apply backoff.
    pub fn increment_outbox_attempts(&self, outbox_ids: &[i64]) -> KbResult<()> {
        if outbox_ids.is_empty() {
            return Ok(());
        }
        let mut conn = self.writer.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        {
            let mut stmt = tx
                .prepare("UPDATE lance_outbox SET attempts = attempts + 1 WHERE outbox_id = ?1")
                .map_err(|e| KbError::Storage(e.to_string()))?;
            for &id in outbox_ids {
                stmt.execute(params![id])
                    .map_err(|e| KbError::Storage(e.to_string()))?;
            }
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    /// O(1) indexed query-time lookup of materialized temporal conflicts touching any of `doc_ids`.
    /// Eliminates v1's O(N) full-table `documents` scan!
    pub fn get_conflicts_for_doc_ids(
        &self,
        doc_ids: &[String],
        exclude_local_only: bool,
    ) -> KbResult<Vec<CachedTemporalConflict>> {
        if doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.reader()?;
        let placeholders = vec!["?"; doc_ids.len()].join(", ");
        let mut sql = format!(
            "SELECT conflict_id, doc_a_id, doc_b_id, conflict_kind, summary, privacy_scope, detected_at
             FROM temporal_conflicts_cache
             WHERE (doc_a_id IN ({placeholders}) OR doc_b_id IN ({placeholders}))"
        );
        if exclude_local_only {
            sql.push_str(" AND privacy_scope != 'local_only'");
        }
        sql.push_str(" ORDER BY detected_at DESC, conflict_id ASC");

        let mut bound: Vec<String> = Vec::with_capacity(doc_ids.len() * 2);
        bound.extend(doc_ids.iter().cloned());
        bound.extend(doc_ids.iter().cloned());

        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params_from_iter(bound.iter()), row_to_cached_conflict)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// List all materialized temporal conflicts (e.g. for `kb conflicts`).
    pub fn list_cached_conflicts(
        &self,
        exclude_local_only: bool,
    ) -> KbResult<Vec<CachedTemporalConflict>> {
        let conn = self.reader()?;
        let sql = if exclude_local_only {
            "SELECT conflict_id, doc_a_id, doc_b_id, conflict_kind, summary, privacy_scope, detected_at
             FROM temporal_conflicts_cache
             WHERE privacy_scope != 'local_only'
             ORDER BY detected_at DESC, conflict_id ASC"
        } else {
            "SELECT conflict_id, doc_a_id, doc_b_id, conflict_kind, summary, privacy_scope, detected_at
             FROM temporal_conflicts_cache
             ORDER BY detected_at DESC, conflict_id ASC"
        };
        let mut stmt = conn
            .prepare(sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_cached_conflict)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Persist a detected contradiction (e.g. from Moonshot #2 async contradiction classifier)
    /// into `temporal_conflicts_cache`.
    pub fn upsert_cached_conflict(&self, conflict: &CachedTemporalConflict) -> KbResult<()> {
        let conn = self.writer.lock();
        let existed: bool = conn
            .query_row(
                "SELECT 1 FROM temporal_conflicts_cache WHERE conflict_id = ?1",
                params![conflict.conflict_id],
                |_| Ok(true),
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?
            .unwrap_or(false);

        conn.execute(
            "INSERT INTO temporal_conflicts_cache (
                 conflict_id, doc_a_id, doc_b_id, conflict_kind, summary, privacy_scope, detected_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(conflict_id) DO UPDATE SET
                 conflict_kind = excluded.conflict_kind,
                 summary = excluded.summary,
                 privacy_scope = excluded.privacy_scope,
                 detected_at = excluded.detected_at",
            params![
                conflict.conflict_id,
                conflict.doc_a_id,
                conflict.doc_b_id,
                conflict.conflict_kind.as_str(),
                conflict.summary,
                conflict.privacy_scope.as_str(),
                conflict.detected_at,
            ],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

        if !existed {
            AtomicCatalogCounters::apply_delta(&self.counters.conflict_count, 1);
        }
        Ok(())
    }

    /// Append an implicit MCP trajectory event for behavioral telemetry & gap clustering.
    pub fn record_mcp_trajectory(&self, event: &McpTrajectoryEvent) -> KbResult<i64> {
        let conn = self.writer.lock();
        let top_ids_json = if event.top_doc_ids.is_empty() {
            None
        } else {
            Some(serde_json::to_string(&event.top_doc_ids).unwrap_or_else(|_| "[]".into()))
        };
        conn.execute(
            "INSERT INTO mcp_trajectories (
                 session_id, ts_epoch, tool_name, query_hash, query_norm_redacted,
                 crag_verdict, top_doc_ids_json, opened_doc_id, opened_section_id,
                 latency_ms, tokens_returned, degraded_reason
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                event.session_id,
                event.ts_epoch,
                event.tool_name,
                event.query_hash,
                event.query_norm_redacted,
                event.crag_verdict,
                top_ids_json,
                event.opened_doc_id,
                event.opened_section_id,
                event.latency_ms as i64,
                event.tokens_returned as i64,
                event.degraded_reason,
            ],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(conn.last_insert_rowid())
    }

    /// Read recent MCP trajectory events in reverse chronological order.
    pub fn list_recent_trajectories(&self, limit: usize) -> KbResult<Vec<McpTrajectoryEvent>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.reader()?;
        let mut stmt = conn
            .prepare(
                "SELECT event_id, session_id, ts_epoch, tool_name, query_hash, query_norm_redacted,
                        crag_verdict, top_doc_ids_json, opened_doc_id, opened_section_id,
                        latency_ms, tokens_returned, degraded_reason
                 FROM mcp_trajectories
                 ORDER BY event_id DESC
                 LIMIT ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                let top_json: Option<String> = r.get(7)?;
                let top_doc_ids = top_json
                    .as_deref()
                    .and_then(|raw| serde_json::from_str::<Vec<String>>(raw).ok())
                    .unwrap_or_default();
                Ok(McpTrajectoryEvent {
                    event_id: Some(r.get(0)?),
                    session_id: r.get(1)?,
                    ts_epoch: r.get(2)?,
                    tool_name: r.get(3)?,
                    query_hash: r.get(4)?,
                    query_norm_redacted: r.get(5)?,
                    crag_verdict: r.get(6)?,
                    top_doc_ids,
                    opened_doc_id: r.get(8)?,
                    opened_section_id: r.get(9)?,
                    latency_ms: r.get::<_, i64>(10)?.max(0) as u64,
                    tokens_returned: r.get::<_, i64>(11)?.max(0) as usize,
                    degraded_reason: r.get(12)?,
                })
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    /// Analyze implicit MCP behavioral trajectories over the trailing `window_days` (or all time
    /// when `window_days == 0`) using the default `DEFAULT_REQUERY_WINDOW_SECS` (15s).
    pub fn analyze_mcp_trajectories_default(&self, window_days: u32) -> KbResult<DocGapReport> {
        self.analyze_mcp_trajectories(window_days, DEFAULT_REQUERY_WINDOW_SECS)
    }

    /// Analyze implicit MCP behavioral trajectories over the trailing `window_days` (or all time
    /// when `window_days == 0`), computing:
    /// - Re-query reformulation rate (`kb_search` followed within `requery_window_secs` by another
    ///   `kb_search` in the same `session_id` with 0 intervening `kb_read`/`kb_outline` calls)
    /// - Card-to-read conversion rate per document (flagging high-impression top-3 docs with
    ///   `< 5%` `kb_read`/`kb_outline` opens; redacting/excluding `local_only` docs fail-closed)
    /// - Deterministic token/bigram Jaccard clustering of zero-hit / `crag_verdict IN ('low','none')`
    ///   queries (with `query_hash` fallback when `query_norm_redacted` is absent) producing a
    ///   ranked Missing Documentation Backlog (`missing_doc_clusters`).
    pub fn analyze_mcp_trajectories(
        &self,
        window_days: u32,
        requery_window_secs: u64,
    ) -> KbResult<DocGapReport> {
        let effective_requery_secs = if requery_window_secs == 0 {
            DEFAULT_REQUERY_WINDOW_SECS
        } else {
            requery_window_secs
        };
        let cutoff_epoch = if window_days == 0 {
            i64::MIN
        } else {
            Utc::now()
                .timestamp()
                .saturating_sub(i64::from(window_days).saturating_mul(86_400))
        };

        let events: Vec<McpTrajectoryEvent> = {
            let conn = self.reader()?;
            let mut stmt = conn
                .prepare(
                    "SELECT event_id, session_id, ts_epoch, tool_name, query_hash, query_norm_redacted,
                            crag_verdict, top_doc_ids_json, opened_doc_id, opened_section_id,
                            latency_ms, tokens_returned, degraded_reason
                     FROM mcp_trajectories
                     WHERE ts_epoch >= ?1
                     ORDER BY session_id ASC, ts_epoch ASC, event_id ASC",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let rows = stmt
                .query_map(params![cutoff_epoch], |r| {
                    let top_json: Option<String> = r.get(7)?;
                    let top_doc_ids = top_json
                        .as_deref()
                        .and_then(|raw| serde_json::from_str::<Vec<String>>(raw).ok())
                        .unwrap_or_default();
                    Ok(McpTrajectoryEvent {
                        event_id: Some(r.get(0)?),
                        session_id: r.get(1)?,
                        ts_epoch: r.get(2)?,
                        tool_name: r.get(3)?,
                        query_hash: r.get(4)?,
                        query_norm_redacted: r.get(5)?,
                        crag_verdict: r.get(6)?,
                        top_doc_ids,
                        opened_doc_id: r.get(8)?,
                        opened_section_id: r.get(9)?,
                        latency_ms: r.get::<_, i64>(10)?.max(0) as u64,
                        tokens_returned: r.get::<_, i64>(11)?.max(0) as usize,
                        degraded_reason: r.get(12)?,
                    })
                })
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let mut list = Vec::new();
            for r in rows {
                list.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
            }
            list
        };

        let total_events = events.len();
        let mut total_searches = 0usize;
        let mut total_opens = 0usize;
        let mut requery_count = 0usize;
        let mut search_latency_sum: u128 = 0;
        let mut search_tokens_sum: u128 = 0;

        // Track last search timestamp per session (cleared on any kb_read / kb_outline).
        let mut last_search_ts_by_session: HashMap<&str, i64> = HashMap::new();
        let mut top3_impressions: HashMap<String, usize> = HashMap::new();
        let mut doc_opens: HashMap<String, usize> = HashMap::new();
        let mut weak_queries: Vec<WeakQuerySample> = Vec::new();

        for ev in &events {
            let tool = ev.tool_name.trim().to_ascii_lowercase();
            let is_search = tool == "kb_search" || tool == "kb_query";
            let is_open = tool == "kb_read" || tool == "kb_outline";

            if is_search {
                total_searches += 1;
                search_latency_sum += u128::from(ev.latency_ms);
                search_tokens_sum += ev.tokens_returned as u128;

                if let Some(&prev_ts) = last_search_ts_by_session.get(ev.session_id.as_str())
                    && ev.ts_epoch >= prev_ts
                    && (ev.ts_epoch - prev_ts) as u64 <= effective_requery_secs
                {
                    requery_count += 1;
                }
                last_search_ts_by_session.insert(ev.session_id.as_str(), ev.ts_epoch);

                // Count top-3 card impressions (deduplicated within a single search response).
                let mut seen_in_search: HashSet<&str> = HashSet::new();
                for doc_id in ev.top_doc_ids.iter().take(3) {
                    let clean = doc_id.trim();
                    if !clean.is_empty() && seen_in_search.insert(clean) {
                        *top3_impressions.entry(clean.to_string()).or_insert(0) += 1;
                    }
                }

                // Collect zero-hit or low/none CRAG queries for missing-doc backlog clustering.
                let is_zero_hit = ev.top_doc_ids.is_empty();
                let is_low_crag = ev
                    .crag_verdict
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|v| v.eq_ignore_ascii_case("low") || v.eq_ignore_ascii_case("none"));
                if is_zero_hit || is_low_crag {
                    let raw_label = ev
                        .query_norm_redacted
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| (s.to_string(), false))
                        .or_else(|| {
                            ev.query_hash
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(|h| (format!("query_hash:{h}"), true))
                        });
                    if let Some((label, is_hash_fallback)) = raw_label {
                        weak_queries.push(WeakQuerySample {
                            label,
                            is_hash_fallback,
                            is_zero_hit,
                            is_low_crag,
                            ts_epoch: ev.ts_epoch,
                        });
                    }
                }
            } else if is_open {
                total_opens += 1;
                last_search_ts_by_session.remove(ev.session_id.as_str());
                if let Some(ref opened) = ev.opened_doc_id {
                    let clean = opened.trim();
                    if !clean.is_empty() {
                        *doc_opens.entry(clean.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }

        // Hydrate impressed document metadata in one O(1) batch query and enforce privacy fail-closed.
        let impressed_ids: Vec<String> = top3_impressions.keys().cloned().collect();
        let docs_by_id = self.get_documents_by_ids(&impressed_ids)?;
        let mut doc_conversions: Vec<DocConversionMetric> = Vec::new();
        for (doc_id, impressions) in top3_impressions {
            let doc_meta = docs_by_id.get(&doc_id);
            if doc_meta.is_some_and(|d| d.privacy == PrivacyLevel::LocalOnly) {
                continue;
            }
            let mut opens = doc_opens.get(&doc_id).copied().unwrap_or(0);
            if let Some(doc) = doc_meta
                && doc.rel_path != doc_id
            {
                opens += doc_opens.get(&doc.rel_path).copied().unwrap_or(0);
            }
            let conversion_rate = opens as f64 / impressions as f64;
            let low_conversion_flagged =
                impressions >= LOW_CONVERSION_MIN_IMPRESSIONS && conversion_rate < LOW_CONVERSION_MAX_RATE;
            doc_conversions.push(DocConversionMetric {
                doc_id,
                rel_path: doc_meta.map(|d| d.rel_path.clone()),
                title: doc_meta.map(|d| d.title.clone()),
                top3_impressions: impressions,
                opens,
                conversion_rate,
                low_conversion_flagged,
            });
        }
        doc_conversions.sort_by(|a, b| {
            b.top3_impressions
                .cmp(&a.top3_impressions)
                .then_with(|| {
                    a.conversion_rate
                        .partial_cmp(&b.conversion_rate)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        let low_conversion_docs: Vec<DocConversionMetric> = doc_conversions
            .iter()
            .filter(|m| m.low_conversion_flagged)
            .cloned()
            .collect();

        let total_weak_or_zero_hit_queries = weak_queries.len();
        let missing_doc_clusters = cluster_weak_queries(weak_queries);

        let requery_reformulation_rate = if total_searches > 0 {
            requery_count as f64 / total_searches as f64
        } else {
            0.0
        };
        let avg_search_latency_ms = if total_searches > 0 {
            search_latency_sum as f64 / total_searches as f64
        } else {
            0.0
        };
        let avg_search_tokens_returned = if total_searches > 0 {
            search_tokens_sum as f64 / total_searches as f64
        } else {
            0.0
        };

        Ok(DocGapReport {
            window_days,
            requery_window_secs: effective_requery_secs,
            total_events,
            total_searches,
            total_opens,
            requery_count,
            requery_reformulation_rate,
            avg_search_latency_ms,
            avg_search_tokens_returned,
            doc_conversions,
            low_conversion_docs,
            total_weak_or_zero_hit_queries,
            missing_doc_clusters,
        })
    }

    /// Run passive WAL checkpoint and SQLite query planner optimize.
    pub fn checkpoint_and_optimize(&self) -> KbResult<()> {
        let conn = self.writer.lock();
        conn.execute_batch(
            "PRAGMA wal_checkpoint(TRUNCATE);
             PRAGMA optimize;",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }
}

struct DeleteTxSummary {
    deleted: bool,
    chunks_deleted: usize,
    headings_deleted: usize,
    links_deleted: usize,
    conflicts_deleted: usize,
    outbox_enqueued: usize,
}

fn delete_doc_in_tx(conn: &Connection, doc_id: &str, now: i64) -> KbResult<DeleteTxSummary> {
    let deleted_rel_path: Option<String> = conn
        .query_row(
            "SELECT rel_path FROM documents WHERE doc_id = ?1",
            params![doc_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))?;
    let Some(deleted_rel_path) = deleted_rel_path else {
        return Ok(DeleteTxSummary {
            deleted: false,
            chunks_deleted: 0,
            headings_deleted: 0,
            links_deleted: 0,
            conflicts_deleted: 0,
            outbox_enqueued: 0,
        });
    };

    let chunks_deleted: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM chunks_manifest WHERE doc_id = ?1",
            params![doc_id],
            |r| r.get::<_, i64>(0),
        )
        .map_err(|e| KbError::Storage(e.to_string()))?
        .max(0) as usize;
    let headings_deleted: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM headings WHERE doc_id = ?1",
            params![doc_id],
            |r| r.get::<_, i64>(0),
        )
        .map_err(|e| KbError::Storage(e.to_string()))?
        .max(0) as usize;
    let links_deleted: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM links WHERE source_doc_id = ?1",
            params![doc_id],
            |r| r.get::<_, i64>(0),
        )
        .map_err(|e| KbError::Storage(e.to_string()))?
        .max(0) as usize;
    let conflicts_deleted: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM temporal_conflicts_cache WHERE doc_a_id = ?1 OR doc_b_id = ?1",
            params![doc_id],
            |r| r.get::<_, i64>(0),
        )
        .map_err(|e| KbError::Storage(e.to_string()))?
        .max(0) as usize;

    // Collect distinct embedding spaces for this doc BEFORE cascading delete removes chunks_manifest.
    let spaces: Vec<String> = {
        let mut stmt = conn
            .prepare(
                "SELECT DISTINCT embedding_space_id FROM chunks_manifest
                 WHERE doc_id = ?1 AND embedding_space_id IS NOT NULL
                 ORDER BY embedding_space_id ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        stmt.query_map(params![doc_id], |r| r.get::<_, String>(0))
            .map_err(|e| KbError::Storage(e.to_string()))?
            .filter_map(Result::ok)
            .collect()
    };

    // Enqueue standalone non-cascading delete tombstones BEFORE deleting the document.
    // Even after `DELETE FROM documents`, these rows persist durably in `lance_outbox`.
    let mut outbox_enqueued = 0usize;
    enqueue_outbox_in_tx(
        conn,
        OutboxTableKind::ChunksFts,
        None,
        doc_id,
        doc_id,
        OutboxOp::Delete,
        None,
        None,
        now,
    )?;
    outbox_enqueued += 1;

    if spaces.is_empty() {
        enqueue_outbox_in_tx(
            conn,
            OutboxTableKind::ChunksVec,
            None,
            doc_id,
            doc_id,
            OutboxOp::Delete,
            None,
            None,
            now,
        )?;
        outbox_enqueued += 1;
        enqueue_outbox_in_tx(
            conn,
            OutboxTableKind::ClaimsVec,
            None,
            doc_id,
            doc_id,
            OutboxOp::Delete,
            None,
            None,
            now,
        )?;
        outbox_enqueued += 1;
    } else {
        for space in spaces {
            enqueue_outbox_in_tx(
                conn,
                OutboxTableKind::ChunksVec,
                Some(space.as_str()),
                doc_id,
                doc_id,
                OutboxOp::Delete,
                None,
                None,
                now,
            )?;
            outbox_enqueued += 1;
            enqueue_outbox_in_tx(
                conn,
                OutboxTableKind::ClaimsVec,
                Some(space.as_str()),
                doc_id,
                doc_id,
                OutboxOp::Delete,
                None,
                None,
                now,
            )?;
            outbox_enqueued += 1;
        }
    }

    conn.execute("DELETE FROM documents WHERE doc_id = ?1", params![doc_id])
        .map_err(|e| KbError::Storage(e.to_string()))?;
    conn.execute(
        "UPDATE documents SET superseded_by = NULL WHERE superseded_by = ?1",
        params![deleted_rel_path],
    )
    .map_err(|e| KbError::Storage(e.to_string()))?;

    Ok(DeleteTxSummary {
        deleted: true,
        chunks_deleted,
        headings_deleted,
        links_deleted,
        conflicts_deleted,
        outbox_enqueued,
    })
}

#[allow(clippy::too_many_arguments)]
fn enqueue_outbox_in_tx(
    conn: &Connection,
    table_kind: OutboxTableKind,
    embedding_space_id: Option<&str>,
    target_id: &str,
    doc_id: &str,
    op: OutboxOp,
    chunk_hash: Option<&str>,
    staged_payload_json: Option<&str>,
    enqueued_at: i64,
) -> KbResult<i64> {
    conn.execute(
        "INSERT INTO lance_outbox (
             table_kind, embedding_space_id, target_id, doc_id, op,
             chunk_hash, staged_payload_json, enqueued_at, attempts
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0)",
        params![
            table_kind.as_str(),
            embedding_space_id,
            target_id,
            doc_id,
            op.as_str(),
            chunk_hash,
            staged_payload_json,
            enqueued_at,
        ],
    )
    .map_err(|e| KbError::Storage(e.to_string()))?;
    Ok(conn.last_insert_rowid())
}

/// Incrementally refresh deterministic `ActiveSupersedesActive` and `OverlappingVersionPolicy`
/// entries in `temporal_conflicts_cache` involving `doc`, preserving any manually/LLM-inserted
/// `DetectedContradiction` rows.
fn refresh_conflicts_for_doc_in_tx(
    conn: &Connection,
    doc: &CatalogDocument,
    now: i64,
) -> KbResult<(isize, usize)> {
    let removed = conn
        .execute(
            "DELETE FROM temporal_conflicts_cache
             WHERE (doc_a_id = ?1 OR doc_b_id = ?1)
               AND conflict_kind IN ('active_supersedes_active', 'overlapping_version_policy')",
            params![doc.doc_id],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

    let mut inserted = 0usize;
    if doc.status != DocStatus::Active {
        return Ok((-(removed as isize), 0));
    }

    // Load only active candidate peers that could interact via supersession or library overlap.
    // Avoids O(D^2) scans during bulk indexing of large vaults (e.g. 10K+ docs / 100K chunks).
    let peers: Vec<CatalogDocument> = if !doc.supersedes.is_empty() || doc.superseded_by.is_some() {
        let mut stmt = conn
                .prepare(
                    "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                            trust_tier, privacy, pinned, domain, scope, library, version_range,
                            version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                            source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                            content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                     FROM documents
                     WHERE status = 'active' AND doc_id != ?1",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
        stmt.query_map(params![doc.doc_id], row_to_catalog_doc)
            .map_err(|e| KbError::Storage(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| KbError::Storage(e.to_string()))?
    } else {
        let lib_for_policy = if is_policy_or_decision_tier(doc.authority_tier) {
            doc.library.as_deref()
        } else {
            None
        };
        let mut stmt = conn
                .prepare(
                    "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                            trust_tier, privacy, pinned, domain, scope, library, version_range,
                            version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                            source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                            content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                     FROM documents
                     WHERE status = 'active'
                       AND doc_id != ?1
                       AND (
                           supersedes_json != '[]'
                           OR superseded_by IS NOT NULL
                           OR (?2 IS NOT NULL AND library = ?2)
                       )",
                )
                .map_err(|e| KbError::Storage(e.to_string()))?;
        stmt.query_map(params![doc.doc_id, lib_for_policy], row_to_catalog_doc)
            .map_err(|e| KbError::Storage(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| KbError::Storage(e.to_string()))?
    };

    for peer in &peers {
        let privacy_scope =
            if doc.privacy == PrivacyLevel::LocalOnly || peer.privacy == PrivacyLevel::LocalOnly {
                PrivacyLevel::LocalOnly
            } else {
                PrivacyLevel::Standard
            };

        let doc_supersedes_peer = doc_references_target(doc, peer);
        let peer_supersedes_doc = doc_references_target(peer, doc);

        if doc_supersedes_peer || peer_supersedes_doc {
            let (newer, older) = if doc_supersedes_peer {
                (doc, peer)
            } else {
                (peer, doc)
            };
            let conflict_id = deterministic_conflict_id(
                &newer.doc_id,
                &older.doc_id,
                TemporalConflictKind::ActiveSupersedesActive,
            );
            let summary = format!(
                "Active document `{}` supersedes still-active `{}`",
                newer.rel_path, older.rel_path
            );
            inserted += insert_conflict_if_absent(
                conn,
                &conflict_id,
                &newer.doc_id,
                &older.doc_id,
                TemporalConflictKind::ActiveSupersedesActive,
                &summary,
                privacy_scope,
                now,
            )?;
            continue;
        }

        // Overlapping version policy check: same normalized library (and matching domain if both set),
        // both authoritative policy/decision docs, overlapping packed version & bi-temporal windows.
        if let (Some(lib_a), Some(lib_b)) = (doc.library.as_deref(), peer.library.as_deref())
            && lib_a == lib_b
            && same_optional_slug(doc.domain.as_deref(), peer.domain.as_deref())
            && is_policy_or_decision_tier(doc.authority_tier)
            && is_policy_or_decision_tier(peer.authority_tier)
            && version_bounds_overlap(doc, peer)
            && temporal_windows_overlap(doc, peer)
        {
            let (a_id, b_id) = ordered_pair(&doc.doc_id, &peer.doc_id);
            let conflict_id = deterministic_conflict_id(
                a_id,
                b_id,
                TemporalConflictKind::OverlappingVersionPolicy,
            );
            let summary = format!(
                "Overlapping active policies for library `{lib_a}`: `{}` ({}) vs `{}` ({})",
                doc.rel_path,
                doc.version_range.as_deref().unwrap_or("*"),
                peer.rel_path,
                peer.version_range.as_deref().unwrap_or("*"),
            );
            inserted += insert_conflict_if_absent(
                conn,
                &conflict_id,
                a_id,
                b_id,
                TemporalConflictKind::OverlappingVersionPolicy,
                &summary,
                privacy_scope,
                now,
            )?;
        }
    }

    let delta = inserted as isize - removed as isize;
    Ok((delta, inserted))
}

#[allow(clippy::too_many_arguments)]
fn insert_conflict_if_absent(
    conn: &Connection,
    conflict_id: &str,
    doc_a_id: &str,
    doc_b_id: &str,
    kind: TemporalConflictKind,
    summary: &str,
    privacy_scope: PrivacyLevel,
    detected_at: i64,
) -> KbResult<usize> {
    let rows = conn
        .execute(
            "INSERT OR IGNORE INTO temporal_conflicts_cache (
                 conflict_id, doc_a_id, doc_b_id, conflict_kind, summary, privacy_scope, detected_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                conflict_id,
                doc_a_id,
                doc_b_id,
                kind.as_str(),
                summary,
                privacy_scope.as_str(),
                detected_at,
            ],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
    Ok(rows)
}

fn normalize_doc_ref_token(raw: &str) -> String {
    let stripped = raw
        .trim()
        .trim_start_matches("[[")
        .trim_end_matches("]]")
        .split('|')
        .next()
        .unwrap_or("")
        .split('#')
        .next()
        .unwrap_or("")
        .trim()
        .replace('\\', "/");
    stripped
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn doc_matches_normalized_ref(norm_ref: &str, target: &CatalogDocument) -> bool {
    if norm_ref.is_empty() {
        return false;
    }
    let target_path_lc = target.rel_path.to_ascii_lowercase();
    let target_path_no_ext = target_path_lc
        .strip_suffix(".markdown")
        .or_else(|| target_path_lc.strip_suffix(".md"))
        .unwrap_or(&target_path_lc);
    let target_filename = target_path_lc
        .rsplit('/')
        .next()
        .unwrap_or(&target_path_lc);
    let target_stem = target_filename
        .strip_suffix(".markdown")
        .or_else(|| target_filename.strip_suffix(".md"))
        .unwrap_or(target_filename);

    norm_ref == target.doc_id.to_ascii_lowercase()
        || norm_ref == target_path_lc
        || norm_ref == target_path_no_ext
        || norm_ref == target_filename
        || norm_ref == target_stem
        || (!target.title.is_empty() && norm_ref == target.title.to_ascii_lowercase())
}

fn doc_references_target(source: &CatalogDocument, target: &CatalogDocument) -> bool {
    if source
        .supersedes
        .iter()
        .any(|s| doc_matches_normalized_ref(&normalize_doc_ref_token(s), target))
    {
        return true;
    }
    if let Some(ref sup_by) = target.superseded_by {
        let norm = normalize_doc_ref_token(sup_by);
        if doc_matches_normalized_ref(&norm, source) {
            return true;
        }
    }
    false
}

fn load_doc_by_id_on_conn(conn: &Connection, doc_id: &str) -> KbResult<Option<CatalogDocument>> {
    conn.query_row(
        "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                trust_tier, privacy, pinned, domain, scope, library, version_range,
                version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
         FROM documents WHERE doc_id = ?1",
        params![doc_id],
        row_to_catalog_doc,
    )
    .optional()
    .map_err(|e| KbError::Storage(e.to_string()))
}

fn clean_doc_lookup_target(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for prefix in [
        "kb://doc/",
        "kb://outline/",
        "kb://toc/",
        "kb://links/",
        "kb://claims/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = percent_decode_str(rest).decode_utf8_lossy().into_owned();
            break;
        }
    }
    if let Some(rest) = s.strip_prefix("doc:") {
        s = rest.to_string();
    }
    let stripped = s
        .trim()
        .trim_start_matches("[[")
        .trim_end_matches("]]")
        .split('|')
        .next()
        .unwrap_or("")
        .split('#')
        .next()
        .unwrap_or("")
        .trim()
        .replace('\\', "/");
    stripped
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

fn resolve_doc_target_on_conn(conn: &Connection, target: &str) -> KbResult<Option<CatalogDocument>> {
    let clean = clean_doc_lookup_target(target);
    if clean.is_empty() {
        return Ok(None);
    }

    // 1. O(1) PK lookup by `doc_id`
    if let Some(doc) = load_doc_by_id_on_conn(conn, &clean)? {
        return Ok(Some(doc));
    }

    // 2. O(1) UNIQUE lookup by exact `rel_path`
    if let Some(doc) = conn
        .query_row(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents WHERE rel_path = ?1",
            params![clean],
            row_to_catalog_doc,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))?
    {
        return Ok(Some(doc));
    }

    let lower = clean.to_ascii_lowercase();
    let has_md_ext = lower.ends_with(".md") || lower.ends_with(".markdown");

    // 3. O(1) UNIQUE lookup by `<rel_path>.md`
    if !has_md_ext {
        let with_md = format!("{clean}.md");
        if let Some(doc) = conn
            .query_row(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents WHERE rel_path = ?1",
                params![with_md],
                row_to_catalog_doc,
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?
        {
            return Ok(Some(doc));
        }
    }

    // 4. Indexed case-insensitive `rel_path` lookup (`idx_docs_rel_path_lower`)
    let lower_with_md = if has_md_ext {
        lower.clone()
    } else {
        format!("{lower}.md")
    };
    if let Some(doc) = conn
        .query_row(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents
             WHERE LOWER(rel_path) = ?1 OR LOWER(rel_path) = ?2
             ORDER BY rel_path ASC
             LIMIT 1",
            params![lower, lower_with_md],
            row_to_catalog_doc,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))?
    {
        return Ok(Some(doc));
    }

    // 5. Bare filename / stem lookup (`adr-012` -> `wiki/adr-012.md`) via `idx_docs_rel_path_lower`
    if !lower.contains('/') {
        let suffix_exact = format!("%/{}", escape_sql_like_literal(&lower));
        let suffix_md = format!("%/{}", escape_sql_like_literal(&lower_with_md));
        if let Some(doc) = conn
            .query_row(
                "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                        trust_tier, privacy, pinned, domain, scope, library, version_range,
                        version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                        source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                        content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
                 FROM documents
                 WHERE LOWER(rel_path) LIKE ?1 ESCAPE '\\' OR LOWER(rel_path) LIKE ?2 ESCAPE '\\'
                 ORDER BY
                   CASE WHEN LOWER(rel_path) LIKE 'proposed/%' THEN 1 ELSE 0 END ASC,
                   CASE privacy WHEN 'local_only' THEN 1 ELSE 0 END ASC,
                   CASE status WHEN 'active' THEN 0 ELSE 1 END ASC,
                   rel_path ASC
                 LIMIT 1",
                params![suffix_exact, suffix_md],
                row_to_catalog_doc,
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))?
        {
            return Ok(Some(doc));
        }
    }

    Ok(None)
}

fn escape_sql_like_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '%' => out.push_str("\\%"),
            '_' => out.push_str("\\_"),
            other => out.push(other),
        }
    }
    out
}

fn find_active_superseder_in_tx(
    conn: &Connection,
    doc: &CatalogDocument,
) -> KbResult<Option<String>> {
    let mut stmt = conn
        .prepare(
            "SELECT doc_id, rel_path, title, doc_type, authority_tier, status, superseded_by,
                    trust_tier, privacy, pinned, domain, scope, library, version_range,
                    version_min_num, version_max_num, tags_json, applies_to_json, supersedes_json,
                    source_url, valid_from_epoch, valid_until_epoch, ingested_at_epoch,
                    content_hash, chunk_merkle_root, token_count, l0_abstract, updated_at
             FROM documents
             WHERE status != 'proposed'
               AND supersedes_json != '[]'
               AND doc_id != ?1
               AND LOWER(rel_path) NOT LIKE 'proposed/%'
             ORDER BY
               CASE status WHEN 'active' THEN 0 ELSE 1 END ASC,
               rel_path ASC",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
    let rows = stmt
        .query_map(params![doc.doc_id], row_to_catalog_doc)
        .map_err(|e| KbError::Storage(e.to_string()))?;
    for r in rows {
        let peer = r.map_err(|e| KbError::Storage(e.to_string()))?;
        // Fail-closed privacy boundary: a `local_only` doc must never stamp its path onto a `standard` doc.
        if peer.privacy == PrivacyLevel::LocalOnly && doc.privacy != PrivacyLevel::LocalOnly {
            continue;
        }
        if peer
            .supersedes
            .iter()
            .any(|s| doc_matches_normalized_ref(&normalize_doc_ref_token(s), doc))
        {
            return Ok(Some(peer.rel_path));
        }
    }
    Ok(None)
}

fn apply_reverse_supersession_for_doc_in_tx(
    conn: &Connection,
    newer: &CatalogDocument,
    now: i64,
) -> KbResult<(Vec<String>, isize)> {
    let mut updated_ids = Vec::new();
    let mut conflict_delta: isize = 0;

    for raw_target in &newer.supersedes {
        let Some(mut target_doc) = resolve_doc_target_on_conn(conn, raw_target)? else {
            continue;
        };
        if target_doc.doc_id == newer.doc_id {
            continue;
        }
        // Fail-closed privacy boundary: never leak a `local_only` superseder path onto a `standard` doc.
        if newer.privacy == PrivacyLevel::LocalOnly && target_doc.privacy != PrivacyLevel::LocalOnly
        {
            continue;
        }
        if target_doc
            .superseded_by
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            continue;
        }

        conn.execute(
            "UPDATE documents SET superseded_by = ?1, updated_at = ?2 WHERE doc_id = ?3",
            params![newer.rel_path, now, target_doc.doc_id],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        target_doc.superseded_by = Some(newer.rel_path.clone());
        let (delta, _) = refresh_conflicts_for_doc_in_tx(conn, &target_doc, now)?;
        conflict_delta += delta;
        updated_ids.push(target_doc.doc_id);
    }

    Ok((updated_ids, conflict_delta))
}

fn build_doc_target_keys(doc: &CatalogDocument) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    let mut push_unique = |k: String| {
        let t = k.trim();
        if !t.is_empty() && !keys.iter().any(|existing| existing == t) {
            keys.push(t.to_string());
        }
    };

    push_unique(doc.doc_id.clone());
    push_unique(doc.rel_path.clone());
    let path_lc = doc.rel_path.to_ascii_lowercase();
    push_unique(path_lc.clone());

    if let Some(no_ext) = doc
        .rel_path
        .strip_suffix(".markdown")
        .or_else(|| doc.rel_path.strip_suffix(".md"))
    {
        push_unique(no_ext.to_string());
        push_unique(no_ext.to_ascii_lowercase());
    }

    if let Some(filename) = doc.rel_path.rsplit('/').next() {
        push_unique(filename.to_string());
        push_unique(filename.to_ascii_lowercase());
        if let Some(stem) = filename
            .strip_suffix(".markdown")
            .or_else(|| filename.strip_suffix(".md"))
        {
            push_unique(stem.to_string());
            push_unique(stem.to_ascii_lowercase());
        }
    }

    if !doc.title.trim().is_empty() {
        push_unique(doc.title.trim().to_string());
    }

    keys
}

fn normalize_breadcrumb_selector(raw: &str) -> String {
    raw.split('>')
        .map(|seg| {
            seg.trim()
                .trim_start_matches('#')
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase()
        })
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" > ")
}

fn slugify_selector(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut last_dash = true;
    for ch in raw.chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() {
            slug.push(lc);
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    slug
}

struct WeakQuerySample {
    label: String,
    is_hash_fallback: bool,
    is_zero_hit: bool,
    is_low_crag: bool,
    ts_epoch: i64,
}

struct WeakQueryGroup {
    label: String,
    is_hash_fallback: bool,
    query_count: usize,
    zero_hit_count: usize,
    low_crag_count: usize,
    last_seen_epoch: i64,
    unigrams: Vec<String>,
    features: HashSet<String>,
}

struct GapClusterAcc {
    representative_query: String,
    query_count: usize,
    zero_hit_count: usize,
    low_crag_count: usize,
    last_seen_epoch: i64,
    sample_queries: Vec<String>,
    features: HashSet<String>,
    unigram_freq: BTreeMap<String, usize>,
}

fn is_gap_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "by"
            | "do"
            | "does"
            | "for"
            | "from"
            | "how"
            | "in"
            | "is"
            | "it"
            | "of"
            | "on"
            | "or"
            | "our"
            | "should"
            | "that"
            | "the"
            | "this"
            | "to"
            | "use"
            | "we"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "with"
    )
}

fn extract_gap_features(label: &str, is_hash_fallback: bool) -> (Vec<String>, HashSet<String>) {
    if is_hash_fallback {
        let mut features = HashSet::with_capacity(1);
        features.insert(label.to_string());
        return (Vec::new(), features);
    }

    let raw_tokens: Vec<String> = label
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|s| s.trim_matches(['_', '-']).to_ascii_lowercase())
        .filter(|s| s.len() >= 2)
        .collect();

    let mut unigrams: Vec<String> = raw_tokens
        .iter()
        .filter(|t| !is_gap_stopword(t))
        .cloned()
        .collect();
    if unigrams.is_empty() {
        unigrams = raw_tokens;
    }

    let mut features: HashSet<String> = HashSet::with_capacity(unigrams.len() * 2);
    for tok in &unigrams {
        features.insert(tok.clone());
    }
    for pair in unigrams.windows(2) {
        features.insert(format!("{}_{}", pair[0], pair[1]));
    }
    if features.is_empty() {
        features.insert(label.to_ascii_lowercase());
    }
    (unigrams, features)
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = smaller.iter().filter(|tok| larger.contains(*tok)).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn cluster_weak_queries(samples: Vec<WeakQuerySample>) -> Vec<DocGapCluster> {
    if samples.is_empty() {
        return Vec::new();
    }

    // Group identical normalized queries/hashes first so highest-frequency queries seed clusters.
    let mut grouped: BTreeMap<String, WeakQueryGroup> = BTreeMap::new();
    for s in samples {
        let key = if s.is_hash_fallback {
            s.label.clone()
        } else {
            s.label
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase()
        };
        let entry = grouped.entry(key).or_insert_with(|| {
            let (unigrams, features) = extract_gap_features(&s.label, s.is_hash_fallback);
            WeakQueryGroup {
                label: s.label.clone(),
                is_hash_fallback: s.is_hash_fallback,
                query_count: 0,
                zero_hit_count: 0,
                low_crag_count: 0,
                last_seen_epoch: s.ts_epoch,
                unigrams,
                features,
            }
        });
        entry.query_count += 1;
        if s.is_zero_hit {
            entry.zero_hit_count += 1;
        }
        if s.is_low_crag {
            entry.low_crag_count += 1;
        }
        entry.last_seen_epoch = entry.last_seen_epoch.max(s.ts_epoch);
    }

    let mut groups: Vec<WeakQueryGroup> = grouped.into_values().collect();
    groups.sort_by(|a, b| {
        b.query_count
            .cmp(&a.query_count)
            .then_with(|| b.zero_hit_count.cmp(&a.zero_hit_count))
            .then_with(|| a.label.cmp(&b.label))
    });

    let mut clusters: Vec<GapClusterAcc> = Vec::new();
    for g in groups {
        let mut best_idx: Option<usize> = None;
        let mut best_sim: f64 = 0.0;

        if !g.is_hash_fallback {
            for (idx, c) in clusters.iter().enumerate() {
                if c.representative_query.starts_with("query_hash:") {
                    continue;
                }
                let sim = jaccard_similarity(&g.features, &c.features);
                if sim >= GAP_CLUSTER_MIN_JACCARD && sim > best_sim {
                    best_sim = sim;
                    best_idx = Some(idx);
                }
            }
        }

        if let Some(idx) = best_idx {
            let c = &mut clusters[idx];
            c.query_count += g.query_count;
            c.zero_hit_count += g.zero_hit_count;
            c.low_crag_count += g.low_crag_count;
            c.last_seen_epoch = c.last_seen_epoch.max(g.last_seen_epoch);
            if c.sample_queries.len() < 5 && !c.sample_queries.contains(&g.label) {
                c.sample_queries.push(g.label);
            }
            c.features.extend(g.features);
            for tok in g.unigrams {
                *c.unigram_freq.entry(tok).or_insert(0) += g.query_count;
            }
        } else {
            let mut unigram_freq = BTreeMap::new();
            for tok in g.unigrams {
                *unigram_freq.entry(tok).or_insert(0) += g.query_count;
            }
            clusters.push(GapClusterAcc {
                representative_query: g.label.clone(),
                query_count: g.query_count,
                zero_hit_count: g.zero_hit_count,
                low_crag_count: g.low_crag_count,
                last_seen_epoch: g.last_seen_epoch,
                sample_queries: vec![g.label],
                features: g.features,
                unigram_freq,
            });
        }
    }

    let mut ranked: Vec<DocGapCluster> = clusters
        .into_iter()
        .map(|c| {
            let mut kw_pairs: Vec<(String, usize)> = c.unigram_freq.into_iter().collect();
            kw_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let keywords: Vec<String> = kw_pairs.into_iter().take(6).map(|(k, _)| k).collect();
            let id_seed = if keywords.is_empty() {
                c.representative_query.clone()
            } else {
                keywords.join("|")
            };
            let full_hash = blake3_hex(id_seed.as_bytes());
            let cluster_id = format!("gap-{}", &full_hash[..12]);
            DocGapCluster {
                cluster_id,
                representative_query: c.representative_query,
                keywords,
                query_count: c.query_count,
                low_crag_count: c.low_crag_count,
                zero_hit_count: c.zero_hit_count,
                sample_queries: c.sample_queries,
                last_seen_epoch: c.last_seen_epoch,
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.query_count
            .cmp(&a.query_count)
            .then_with(|| b.zero_hit_count.cmp(&a.zero_hit_count))
            .then_with(|| b.last_seen_epoch.cmp(&a.last_seen_epoch))
            .then_with(|| a.representative_query.cmp(&b.representative_query))
    });
    ranked
}

fn same_optional_slug(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.eq_ignore_ascii_case(y),
        (None, None) => true,
        _ => false,
    }
}

fn is_policy_or_decision_tier(tier: AuthorityTier) -> bool {
    matches!(
        tier,
        AuthorityTier::CanonicalStandard | AuthorityTier::DecisionRecord
    )
}

fn version_bounds_overlap(a: &CatalogDocument, b: &CatalogDocument) -> bool {
    match (
        a.version_min_num,
        a.version_max_num,
        b.version_min_num,
        b.version_max_num,
    ) {
        (Some(amin), Some(amax), Some(bmin), Some(bmax)) => amin <= bmax && bmin <= amax,
        _ => false,
    }
}

fn temporal_windows_overlap(a: &CatalogDocument, b: &CatalogDocument) -> bool {
    let a_from = a.valid_from_epoch.unwrap_or(i64::MIN);
    let a_until = a.valid_until_epoch.unwrap_or(i64::MAX);
    let b_from = b.valid_from_epoch.unwrap_or(i64::MIN);
    let b_until = b.valid_until_epoch.unwrap_or(i64::MAX);
    a_from <= b_until && b_from <= a_until
}

fn ordered_pair<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str) {
    if a <= b { (a, b) } else { (b, a) }
}

fn deterministic_conflict_id(doc_a: &str, doc_b: &str, kind: TemporalConflictKind) -> String {
    let payload = format!("{}:{}:{}", kind.as_str(), doc_a, doc_b);
    blake3_hex(payload.as_bytes())
}

fn compute_chunk_merkle_root(chunks: &[StagedCatalogChunk]) -> String {
    let mut material = String::new();
    for ch in chunks {
        material.push_str(&ch.manifest.chunk_id);
        material.push(':');
        material.push_str(&ch.manifest.chunk_hash);
        material.push('\n');
    }
    blake3_hex(material.as_bytes())
}

fn row_to_catalog_doc(r: &rusqlite::Row<'_>) -> rusqlite::Result<CatalogDocument> {
    let tags_json: String = r.get(16)?;
    let applies_to_json: String = r.get(17)?;
    let supersedes_json: String = r.get(18)?;
    Ok(CatalogDocument {
        doc_id: r.get(0)?,
        rel_path: r.get(1)?,
        title: r.get(2)?,
        doc_type: r.get(3)?,
        authority_tier: AuthorityTier::parse(&r.get::<_, String>(4)?),
        status: DocStatus::parse(&r.get::<_, String>(5)?),
        superseded_by: r.get(6)?,
        trust_tier: TrustTier::parse(&r.get::<_, String>(7)?),
        privacy: PrivacyLevel::parse(&r.get::<_, String>(8)?),
        pinned: r.get::<_, i64>(9)? != 0,
        domain: r.get(10)?,
        scope: r.get(11)?,
        library: r.get(12)?,
        version_range: r.get(13)?,
        version_min_num: r.get(14)?,
        version_max_num: r.get(15)?,
        tags: serde_json::from_str(&tags_json).unwrap_or_default(),
        applies_to: serde_json::from_str(&applies_to_json).unwrap_or_default(),
        supersedes: serde_json::from_str(&supersedes_json).unwrap_or_default(),
        source_url: r.get(19)?,
        valid_from_epoch: r.get(20)?,
        valid_until_epoch: r.get(21)?,
        ingested_at_epoch: r.get(22)?,
        content_hash: r.get(23)?,
        chunk_merkle_root: r.get(24)?,
        token_count: r.get::<_, i64>(25)?.max(0) as usize,
        l0_abstract: r.get(26)?,
        updated_at: r.get(27)?,
    })
}

fn row_to_catalog_heading(r: &rusqlite::Row<'_>) -> rusqlite::Result<CatalogHeading> {
    Ok(CatalogHeading {
        section_id: r.get(0)?,
        doc_id: r.get(1)?,
        parent_section_id: r.get(2)?,
        level: r.get::<_, i64>(3)?.clamp(1, 6) as u8,
        title: r.get(4)?,
        breadcrumb: r.get(5)?,
        line_start: r.get::<_, i64>(6)?.max(1) as usize,
        line_end: r.get::<_, i64>(7)?.max(1) as usize,
        byte_start: r.get::<_, i64>(8)?.max(0) as usize,
        byte_end: r.get::<_, i64>(9)?.max(0) as usize,
        token_count: r.get::<_, i64>(10)?.max(0) as usize,
    })
}

fn row_to_chunk_manifest(r: &rusqlite::Row<'_>) -> rusqlite::Result<CatalogChunkManifest> {
    Ok(CatalogChunkManifest {
        chunk_id: r.get(0)?,
        doc_id: r.get(1)?,
        parent_heading_id: r.get(2)?,
        chunk_idx: r.get::<_, i64>(3)?.max(0) as usize,
        section_breadcrumb: r.get(4)?,
        line_start: r.get::<_, i64>(5)?.max(1) as usize,
        line_end: r.get::<_, i64>(6)?.max(1) as usize,
        byte_start: r.get::<_, i64>(7)?.max(0) as usize,
        byte_end: r.get::<_, i64>(8)?.max(0) as usize,
        token_count: r.get::<_, i64>(9)?.max(0) as usize,
        is_atomic_block: r.get::<_, i64>(10)? != 0,
        is_pinned_callout: r.get::<_, i64>(11)? != 0,
        chunk_hash: r.get(12)?,
        embedding_space_id: r.get(13)?,
        updated_at: r.get(14)?,
    })
}

fn row_to_catalog_link(r: &rusqlite::Row<'_>) -> rusqlite::Result<CatalogLink> {
    Ok(CatalogLink {
        link_id: r.get(0)?,
        source_doc_id: r.get(1)?,
        target_key: r.get(2)?,
        edge_kind: r.get(3)?,
        weight: r.get::<_, f64>(4)? as f32,
        evidence_span: r.get(5)?,
        valid_from_epoch: r.get(6)?,
        valid_until_epoch: r.get(7)?,
        source_privacy: PrivacyLevel::parse(&r.get::<_, String>(8)?),
        created_at: r.get(9)?,
    })
}

fn row_to_cached_conflict(r: &rusqlite::Row<'_>) -> rusqlite::Result<CachedTemporalConflict> {
    let kind_str: String = r.get(3)?;
    let privacy_str: String = r.get(5)?;
    Ok(CachedTemporalConflict {
        conflict_id: r.get(0)?,
        doc_a_id: r.get(1)?,
        doc_b_id: r.get(2)?,
        conflict_kind: TemporalConflictKind::parse(&kind_str)
            .unwrap_or(TemporalConflictKind::ActiveSupersedesActive),
        summary: r.get(4)?,
        privacy_scope: PrivacyLevel::parse(&privacy_str),
        detected_at: r.get(6)?,
    })
}
