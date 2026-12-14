//! Unified Bundled SQLite WAL + FTS5 (`symbols` 3.0x, `code_tokens` 1.5x, `prose` 1.0x)
//! + `vec_chunks` & `vec_triples` (`int8` MRL shortlist + exact `f32` cosine rescore) behind `RetrievalStore`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use chrono::{DateTime, Utc};
use kb_core::{
    ChunkRecord, ClaimTriple, CorpusKind, DocStatus, DocumentRecord, HeadingNode, KbError,
    KbResult, PrivacyLevel, RelationPredicate, SymbolRecord, TemporalConflict, TrustTier,
};
use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value as SqlVal};
use serde::{Deserialize, Serialize};

use crate::graph::{EdgeKind, GraphEdgeInput, NodeKind};
use crate::vector::{
    cosine_f32, decode_f32_blob, decode_i8_blob, dot_i8, encode_f32_blob, encode_i8_blob,
    quantize_i8,
};

#[derive(Debug, Clone)]
pub struct SearchFilter {
    pub corpus_kind: Option<CorpusKind>,
    pub trust_tier: Option<TrustTier>,
    pub privacy_only: Option<PrivacyLevel>,
    pub include_proposed: bool,
    pub include_deprecated: bool,
    pub as_of_epoch: Option<i64>,
    pub repo: Option<String>,
    pub tags: Vec<String>,
}

impl Default for SearchFilter {
    fn default() -> Self {
        Self {
            corpus_kind: None,
            trust_tier: None,
            privacy_only: None,
            include_proposed: false,
            include_deprecated: true,
            as_of_epoch: None,
            repo: None,
            tags: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScoredChunk {
    pub chunk: ChunkRecord,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct ScoredTriple {
    pub triple: ClaimTriple,
    pub score: f32,
    pub source_privacy: PrivacyLevel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreStats {
    pub sqlite_version: String,
    pub sqlite_vec_loaded: bool,
    pub doc_count: usize,
    pub chunk_count: usize,
    pub vec_chunk_count: usize,
    pub vec_pending_docs: usize,
    pub triple_count: usize,
    pub vec_triple_count: usize,
    pub symbol_count: usize,
    pub edge_count: usize,
}

/// Complete document payload committed atomically in one SQLite ACID transaction.
#[derive(Debug, Clone)]
pub struct DocumentBundle {
    pub doc: DocumentRecord,
    pub chunks: Vec<ChunkRecord>,
    pub headings: Vec<HeadingNode>,
    pub symbols: Vec<SymbolRecord>,
    pub edges: Vec<GraphEdgeInput>,
    pub claims: Vec<ClaimTriple>,
}

/// Storage abstraction decoupling V1 Unified SQLite from future V2 LanceDB (>250K–300K chunks).
pub trait RetrievalStore: Send + Sync {
    fn upsert_document_bundle(&self, bundle: &DocumentBundle) -> KbResult<()>;
    fn delete_document(&self, rel_path: &str) -> KbResult<bool>;
    fn upsert_chunk_vectors(&self, vectors: &[(String, CorpusKind, Vec<f32>)]) -> KbResult<()>;
    fn upsert_triple_vectors(&self, vectors: &[(String, Vec<f32>)]) -> KbResult<()>;
    fn search_fts(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredChunk>>;
    fn search_chunks_vector(
        &self,
        query_vec: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredChunk>>;
    fn search_triples_vector(
        &self,
        query_vec: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredTriple>>;
    fn replace_source_graph_edges(
        &self,
        source_doc_path: &str,
        edges: &[GraphEdgeInput],
    ) -> KbResult<()>;
    fn get_document(&self, rel_path: &str) -> KbResult<Option<DocumentRecord>>;
    fn get_chunk(&self, chunk_id: &str) -> KbResult<Option<ChunkRecord>>;
    fn list_doc_chunks(&self, doc_id: &str) -> KbResult<Vec<ChunkRecord>>;
    fn list_doc_headings(&self, rel_path: &str) -> KbResult<Vec<HeadingNode>>;
    fn list_doc_claims(&self, rel_path: &str) -> KbResult<Vec<ClaimTriple>>;
    fn list_doc_symbols(&self, rel_path: &str) -> KbResult<Vec<SymbolRecord>>;
    fn find_exact_symbol(&self, symbol_name: &str, limit: usize) -> KbResult<Vec<SymbolRecord>>;
    fn list_long_docs_toc(
        &self,
        min_tokens: usize,
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<(DocumentRecord, Vec<HeadingNode>)>>;
    fn list_pending_embedding_chunks(&self, limit: usize) -> KbResult<Vec<ChunkRecord>>;
    fn list_pending_embedding_triples(&self, limit: usize) -> KbResult<Vec<ClaimTriple>>;
    fn load_all_graph_edges(&self) -> KbResult<Vec<GraphEdgeInput>>;
    fn list_temporal_conflicts(&self, as_of_epoch: Option<i64>) -> KbResult<Vec<TemporalConflict>>;
    fn compact_and_checkpoint(&self) -> KbResult<()>;
    fn stats(&self) -> KbResult<StoreStats>;
}

/// V1 Single-file ACID SQLite WAL store.
pub struct SqliteRetrievalStore {
    conn: Mutex<Connection>,
    sqlite_vec_loaded: bool,
}

impl SqliteRetrievalStore {
    pub fn open(path: &Path, sqlite_vec_ext: Option<&Path>) -> KbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(|e| KbError::Storage(e.to_string()))?;
        let mut sqlite_vec_loaded = false;
        if let Some(ext_path) = sqlite_vec_ext
            && ext_path.exists()
        {
            // SAFETY: Loading an explicit user-configured SQLite extension path.
            unsafe {
                if conn.load_extension_enable().is_ok() {
                    if conn.load_extension(ext_path, None).is_ok() {
                        sqlite_vec_loaded = true;
                    }
                    let _ = conn.load_extension_disable();
                }
            }
        }

        Self::init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            sqlite_vec_loaded,
        })
    }

    pub fn open_in_memory() -> KbResult<Self> {
        let conn = Connection::open_in_memory().map_err(|e| KbError::Storage(e.to_string()))?;
        Self::init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            sqlite_vec_loaded: false,
        })
    }

    fn init_schema(conn: &Connection) -> KbResult<()> {
        conn.execute_batch(
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;

             CREATE TABLE IF NOT EXISTS documents (
                 doc_id TEXT PRIMARY KEY,
                 rel_path TEXT NOT NULL UNIQUE,
                 title TEXT NOT NULL,
                 corpus_kind TEXT NOT NULL,
                 doc_type TEXT NOT NULL,
                 status TEXT NOT NULL,
                 trust_tier TEXT NOT NULL,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 privacy TEXT NOT NULL,
                 tags_json TEXT NOT NULL,
                 repo TEXT,
                 source_url TEXT,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER,
                 supersedes_json TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 token_count INTEGER NOT NULL,
                 l0_abstract TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS chunks (
                 chunk_id TEXT PRIMARY KEY,
                 doc_id TEXT NOT NULL,
                 rel_path TEXT NOT NULL,
                 corpus_kind TEXT NOT NULL,
                 section_path TEXT NOT NULL,
                 line_start INTEGER NOT NULL,
                 line_end INTEGER NOT NULL,
                 symbols TEXT NOT NULL,
                 code_tokens TEXT NOT NULL,
                 prose TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 token_count INTEGER NOT NULL,
                 status TEXT NOT NULL,
                 trust_tier TEXT NOT NULL,
                 privacy TEXT NOT NULL,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER,
                 is_pinned_callout INTEGER NOT NULL DEFAULT 0,
                 FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
             CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(rel_path);

             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 chunk_id UNINDEXED,
                 symbols,
                 code_tokens,
                 prose,
                 tokenize='unicode61 tokenchars _'
             );

             CREATE TABLE IF NOT EXISTS headings (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 doc_id TEXT NOT NULL,
                 rel_path TEXT NOT NULL,
                 level INTEGER NOT NULL,
                 title TEXT NOT NULL,
                 disambiguated_path TEXT NOT NULL,
                 line_start INTEGER NOT NULL,
                 line_end INTEGER NOT NULL,
                 token_estimate INTEGER NOT NULL,
                 FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_headings_path ON headings(rel_path);

             CREATE TABLE IF NOT EXISTS symbols (
                 symbol_id TEXT PRIMARY KEY,
                 doc_id TEXT NOT NULL,
                 rel_path TEXT NOT NULL,
                 name TEXT NOT NULL,
                 kind TEXT NOT NULL,
                 language TEXT NOT NULL,
                 line_start INTEGER NOT NULL,
                 line_end INTEGER NOT NULL,
                 calls_json TEXT NOT NULL,
                 imports_json TEXT NOT NULL,
                 FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
             CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(rel_path);

             CREATE TABLE IF NOT EXISTS vec_chunks (
                 chunk_id TEXT PRIMARY KEY,
                 corpus_kind TEXT NOT NULL,
                 status TEXT NOT NULL,
                 trust_tier TEXT NOT NULL,
                 privacy TEXT NOT NULL,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER,
                 dim INTEGER NOT NULL,
                 vec_i8 BLOB NOT NULL,
                 vec_f32 BLOB NOT NULL,
                 FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
             );
             CREATE INDEX IF NOT EXISTS idx_vec_chunks_corpus ON vec_chunks(corpus_kind, status, privacy);

             CREATE TABLE IF NOT EXISTS triples (
                 claim_key TEXT PRIMARY KEY,
                 source_path TEXT NOT NULL,
                 chunk_id TEXT,
                 subject TEXT NOT NULL,
                 predicate TEXT NOT NULL,
                 object TEXT NOT NULL,
                 confidence REAL NOT NULL,
                 canonical INTEGER NOT NULL DEFAULT 0,
                 evidence_span TEXT,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_triples_path ON triples(source_path);

             CREATE TABLE IF NOT EXISTS vec_triples (
                 claim_key TEXT PRIMARY KEY,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER,
                 dim INTEGER NOT NULL,
                 vec_i8 BLOB NOT NULL,
                 vec_f32 BLOB NOT NULL,
                 FOREIGN KEY(claim_key) REFERENCES triples(claim_key) ON DELETE CASCADE
             );

             CREATE TABLE IF NOT EXISTS graph_edges (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 source_doc_path TEXT NOT NULL,
                 src_key TEXT NOT NULL,
                 src_kind TEXT NOT NULL,
                 src_label TEXT NOT NULL,
                 src_path TEXT,
                 dst_key TEXT NOT NULL,
                 dst_kind TEXT NOT NULL,
                 dst_label TEXT NOT NULL,
                 dst_path TEXT,
                 edge_kind TEXT NOT NULL,
                 weight REAL NOT NULL,
                 valid_from_epoch INTEGER,
                 valid_until_epoch INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_edges_doc ON graph_edges(source_doc_path);

             CREATE TABLE IF NOT EXISTS mental_models (
                 model_key TEXT PRIMARY KEY,
                 topic TEXT NOT NULL,
                 proposed_path TEXT NOT NULL,
                 source_hashes_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn sqlite_version(&self) -> String {
        let conn = self.conn.lock();
        conn.query_row("SELECT sqlite_version()", [], |r| r.get::<_, String>(0))
            .unwrap_or_else(|_| "unknown".to_string())
    }

    /// Load unique normalized entities (with representative raw surface forms) and undirected
    /// `(min, max)` pairs that co-occur under `contradicts` or `compares_to` predicates.
    fn load_triple_entities_and_exclusions(&self) -> KbResult<TripleEntityCorpus> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT DISTINCT t.subject, t.predicate, t.object
                 FROM triples t
                 INNER JOIN documents d ON d.rel_path = t.source_path
                 WHERE d.privacy != 'local_only'
                   AND d.status != 'proposed'
                   AND d.trust_tier != 'untrusted_external'",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let mut entities: BTreeMap<String, String> = BTreeMap::new();
        let mut excluded_pairs: HashSet<(String, String)> = HashSet::new();

        for row in rows {
            let (subj_raw, pred_raw, obj_raw) = row.map_err(|e| KbError::Storage(e.to_string()))?;
            let subj_trimmed = subj_raw.trim();
            let obj_trimmed = obj_raw.trim();
            let subj_norm = subj_trimmed.to_ascii_lowercase();
            let obj_norm = obj_trimmed.to_ascii_lowercase();

            for (raw, norm) in [(subj_trimmed, &subj_norm), (obj_trimmed, &obj_norm)] {
                if norm.is_empty() {
                    continue;
                }
                let has_upper = raw.chars().any(|c| c.is_uppercase());
                entities
                    .entry(norm.clone())
                    .and_modify(|existing| {
                        if has_upper && !existing.chars().any(|c| c.is_uppercase()) {
                            *existing = raw.to_string();
                        }
                    })
                    .or_insert_with(|| raw.to_string());
            }

            if !subj_norm.is_empty()
                && !obj_norm.is_empty()
                && matches!(
                    RelationPredicate::parse(&pred_raw),
                    Some(RelationPredicate::Contradicts | RelationPredicate::ComparesTo)
                )
            {
                excluded_pairs.insert(ordered_entity_pair(&subj_norm, &obj_norm));
            }
        }

        Ok(TripleEntityCorpus {
            entities,
            excluded_pairs,
        })
    }

    /// Build offline entity synonymy edges (`sim >= threshold`, weight `0.70`) from entity surface
    /// forms in stored triples, excluding `contradicts`/`compares_to` pairs and distinct
    /// numbered/versioned entities.
    pub fn compute_entity_synonymy_edges(&self, threshold: f32) -> KbResult<Vec<GraphEdgeInput>> {
        let TripleEntityCorpus {
            entities: entities_map,
            excluded_pairs,
        } = self.load_triple_entities_and_exclusions()?;
        let prepared: Vec<(String, String, HashMap<String, f32>)> = entities_map
            .into_iter()
            .map(|(norm, raw)| {
                let canon = canonical_alnum_form(&norm);
                let feats = entity_surface_features(&raw, &norm);
                (norm, canon, feats)
            })
            .collect();

        let mut syn_edges = Vec::new();
        for i in 0..prepared.len() {
            for j in (i + 1)..prepared.len() {
                let (ref norm_a, ref canon_a, ref feats_a) = prepared[i];
                let (ref norm_b, ref canon_b, ref feats_b) = prepared[j];
                if excluded_pairs.contains(&ordered_entity_pair(norm_a, norm_b)) {
                    continue;
                }
                if has_conflicting_digit_sequences(norm_a, norm_b) {
                    continue;
                }
                let sim = if !canon_a.is_empty() && canon_a == canon_b {
                    1.0
                } else {
                    sparse_cosine(feats_a, feats_b)
                };
                if sim >= threshold {
                    syn_edges.push(build_synonymy_edge(norm_a, norm_b));
                }
            }
        }
        Ok(syn_edges)
    }

    /// Build entity synonymy edges (`cos >= threshold`, weight `0.70`) from dedicated per-entity
    /// embeddings, still excluding `contradicts`/`compares_to` pairs and distinct
    /// numbered/versioned entities.
    #[cfg(test)]
    pub(crate) fn compute_entity_synonymy_edges_with_embeddings(
        &self,
        threshold: f32,
        entity_embeddings: &HashMap<String, Vec<f32>>,
    ) -> KbResult<Vec<GraphEdgeInput>> {
        let TripleEntityCorpus { excluded_pairs, .. } =
            self.load_triple_entities_and_exclusions()?;
        let mut sorted_inputs: Vec<(&String, &Vec<f32>)> = entity_embeddings.iter().collect();
        sorted_inputs.sort_by(|a, b| a.0.cmp(b.0));
        let mut norm_embeds: BTreeMap<String, &[f32]> = BTreeMap::new();
        for (raw_key, vec) in sorted_inputs {
            let norm = raw_key.trim().to_ascii_lowercase();
            if norm.is_empty() || vec.is_empty() {
                continue;
            }
            norm_embeds.entry(norm).or_insert(vec.as_slice());
        }
        let entities: Vec<(String, &[f32])> = norm_embeds.into_iter().collect();

        let mut syn_edges = Vec::new();
        for i in 0..entities.len() {
            for j in (i + 1)..entities.len() {
                let (ref norm_a, vec_a) = entities[i];
                let (ref norm_b, vec_b) = entities[j];
                if excluded_pairs.contains(&ordered_entity_pair(norm_a, norm_b)) {
                    continue;
                }
                if has_conflicting_digit_sequences(norm_a, norm_b) {
                    continue;
                }
                let sim = cosine_f32(vec_a, vec_b);
                if sim >= threshold {
                    syn_edges.push(build_synonymy_edge(norm_a, norm_b));
                }
            }
        }
        Ok(syn_edges)
    }

    pub fn list_all_documents(&self) -> KbResult<Vec<DocumentRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT doc_id, rel_path, title, corpus_kind, doc_type, status, trust_tier, pinned,
                        privacy, tags_json, repo, source_url, valid_from_epoch, valid_until_epoch,
                        supersedes_json, content_hash, token_count, l0_abstract, updated_at
                 FROM documents ORDER BY rel_path ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_document)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }
}

impl RetrievalStore for SqliteRetrievalStore {
    fn upsert_document_bundle(&self, bundle: &DocumentBundle) -> KbResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;

        // Clean prior FTS entries and child records for this rel_path
        {
            let mut stmt = tx
                .prepare("SELECT chunk_id FROM chunks WHERE rel_path = ?1")
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let old_ids: Vec<String> = stmt
                .query_map(params![bundle.doc.rel_path], |r| r.get(0))
                .map_err(|e| KbError::Storage(e.to_string()))?
                .filter_map(Result::ok)
                .collect();
            for cid in old_ids {
                tx.execute("DELETE FROM chunks_fts WHERE chunk_id = ?1", params![cid])
                    .map_err(|e| KbError::Storage(e.to_string()))?;
            }
        }

        tx.execute(
            "DELETE FROM documents WHERE rel_path = ?1",
            params![bundle.doc.rel_path],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        tx.execute(
            "DELETE FROM graph_edges WHERE source_doc_path = ?1",
            params![bundle.doc.rel_path],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        tx.execute(
            "DELETE FROM triples WHERE source_path = ?1",
            params![bundle.doc.rel_path],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

        let tags_json = serde_json::to_string(&bundle.doc.tags).unwrap_or_else(|_| "[]".into());
        let sup_json =
            serde_json::to_string(&bundle.doc.supersedes).unwrap_or_else(|_| "[]".into());

        tx.execute(
            "INSERT INTO documents (
                doc_id, rel_path, title, corpus_kind, doc_type, status, trust_tier, pinned,
                privacy, tags_json, repo, source_url, valid_from_epoch, valid_until_epoch,
                supersedes_json, content_hash, token_count, l0_abstract, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                bundle.doc.doc_id,
                bundle.doc.rel_path,
                bundle.doc.title,
                bundle.doc.corpus_kind.as_str(),
                bundle.doc.doc_type,
                bundle.doc.status.as_str(),
                bundle.doc.trust_tier.as_str(),
                if bundle.doc.pinned { 1i64 } else { 0i64 },
                bundle.doc.privacy.as_str(),
                tags_json,
                bundle.doc.repo,
                bundle.doc.source_url,
                bundle.doc.valid_from_epoch,
                bundle.doc.valid_until_epoch,
                sup_json,
                bundle.doc.content_hash,
                bundle.doc.token_count as i64,
                bundle.doc.l0_abstract,
                bundle.doc.updated_at.to_rfc3339(),
            ],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

        for ch in &bundle.chunks {
            tx.execute(
                "INSERT INTO chunks (
                    chunk_id, doc_id, rel_path, corpus_kind, section_path, line_start, line_end,
                    symbols, code_tokens, prose, content_hash, token_count, status, trust_tier,
                    privacy, valid_from_epoch, valid_until_epoch, is_pinned_callout
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
                params![
                    ch.chunk_id,
                    ch.doc_id,
                    ch.rel_path,
                    ch.corpus_kind.as_str(),
                    ch.section_path,
                    ch.line_start as i64,
                    ch.line_end as i64,
                    ch.symbols,
                    ch.code_tokens,
                    ch.prose,
                    ch.content_hash,
                    ch.token_count as i64,
                    ch.status.as_str(),
                    ch.trust_tier.as_str(),
                    ch.privacy.as_str(),
                    ch.valid_from_epoch,
                    ch.valid_until_epoch,
                    if ch.is_pinned_callout { 1i64 } else { 0i64 },
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;

            tx.execute(
                "INSERT INTO chunks_fts (chunk_id, symbols, code_tokens, prose) VALUES (?1, ?2, ?3, ?4)",
                params![ch.chunk_id, ch.symbols, ch.code_tokens, ch.prose],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        for h in &bundle.headings {
            tx.execute(
                "INSERT INTO headings (doc_id, rel_path, level, title, disambiguated_path, line_start, line_end, token_estimate)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    bundle.doc.doc_id,
                    bundle.doc.rel_path,
                    h.level as i64,
                    h.title,
                    h.disambiguated_path,
                    h.line_start as i64,
                    h.line_end as i64,
                    h.token_estimate as i64,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        for s in &bundle.symbols {
            let calls_json = serde_json::to_string(&s.calls).unwrap_or_else(|_| "[]".into());
            let imports_json = serde_json::to_string(&s.imports).unwrap_or_else(|_| "[]".into());
            tx.execute(
                "INSERT INTO symbols (symbol_id, doc_id, rel_path, name, kind, language, line_start, line_end, calls_json, imports_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    s.symbol_id,
                    s.doc_id,
                    s.rel_path,
                    s.name,
                    s.kind,
                    s.language,
                    s.line_start as i64,
                    s.line_end as i64,
                    calls_json,
                    imports_json,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        for cl in &bundle.claims {
            tx.execute(
                "INSERT OR REPLACE INTO triples (
                    claim_key, source_path, chunk_id, subject, predicate, object, confidence,
                    canonical, evidence_span, valid_from_epoch, valid_until_epoch
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    cl.claim_key,
                    cl.source_path,
                    cl.chunk_id,
                    cl.subject,
                    cl.predicate.as_str(),
                    cl.object,
                    cl.confidence as f64,
                    if cl.canonical { 1i64 } else { 0i64 },
                    cl.evidence_span,
                    cl.valid_from_epoch,
                    cl.valid_until_epoch,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        for e in &bundle.edges {
            tx.execute(
                "INSERT INTO graph_edges (
                    source_doc_path, src_key, src_kind, src_label, src_path,
                    dst_key, dst_kind, dst_label, dst_path, edge_kind, weight,
                    valid_from_epoch, valid_until_epoch
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    bundle.doc.rel_path,
                    e.src_key,
                    e.src_kind.as_str(),
                    e.src_label,
                    e.src_path,
                    e.dst_key,
                    e.dst_kind.as_str(),
                    e.dst_label,
                    e.dst_path,
                    e.kind.as_str(),
                    e.weight as f64,
                    e.valid_from_epoch,
                    e.valid_until_epoch,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }

        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn delete_document(&self, rel_path: &str) -> KbResult<bool> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let old_ids: Vec<String> = {
            let mut stmt = tx
                .prepare("SELECT chunk_id FROM chunks WHERE rel_path = ?1")
                .map_err(|e| KbError::Storage(e.to_string()))?;
            stmt.query_map(params![rel_path], |r| r.get(0))
                .map_err(|e| KbError::Storage(e.to_string()))?
                .filter_map(Result::ok)
                .collect()
        };
        let affected = tx
            .execute(
                "DELETE FROM documents WHERE rel_path = ?1",
                params![rel_path],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        if affected > 0 {
            for cid in old_ids {
                tx.execute("DELETE FROM chunks_fts WHERE chunk_id = ?1", params![cid])
                    .map_err(|e| KbError::Storage(e.to_string()))?;
            }
            tx.execute(
                "DELETE FROM graph_edges WHERE source_doc_path = ?1",
                params![rel_path],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
            tx.execute(
                "DELETE FROM triples WHERE source_path = ?1",
                params![rel_path],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(affected > 0)
    }

    fn upsert_chunk_vectors(&self, vectors: &[(String, CorpusKind, Vec<f32>)]) -> KbResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        for (chunk_id, corpus_kind, vec_f32) in vectors {
            type ChunkMetaRow = (String, String, String, Option<i64>, Option<i64>);
            let meta: Option<ChunkMetaRow> = tx
                .query_row(
                    "SELECT status, trust_tier, privacy, valid_from_epoch, valid_until_epoch FROM chunks WHERE chunk_id = ?1",
                    params![chunk_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let Some((status, trust_tier, privacy, vfrom, vuntil)) = meta else {
                continue;
            };
            let q8 = quantize_i8(vec_f32);
            tx.execute(
                "INSERT OR REPLACE INTO vec_chunks (
                    chunk_id, corpus_kind, status, trust_tier, privacy,
                    valid_from_epoch, valid_until_epoch, dim, vec_i8, vec_f32
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    chunk_id,
                    corpus_kind.as_str(),
                    status,
                    trust_tier,
                    privacy,
                    vfrom,
                    vuntil,
                    vec_f32.len() as i64,
                    encode_i8_blob(&q8),
                    encode_f32_blob(vec_f32),
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn upsert_triple_vectors(&self, vectors: &[(String, Vec<f32>)]) -> KbResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        for (claim_key, vec_f32) in vectors {
            let meta: Option<(Option<i64>, Option<i64>)> = tx
                .query_row(
                    "SELECT valid_from_epoch, valid_until_epoch FROM triples WHERE claim_key = ?1",
                    params![claim_key],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()
                .map_err(|e| KbError::Storage(e.to_string()))?;
            let Some((vfrom, vuntil)) = meta else {
                continue;
            };
            let q8 = quantize_i8(vec_f32);
            tx.execute(
                "INSERT OR REPLACE INTO vec_triples (
                    claim_key, valid_from_epoch, valid_until_epoch, dim, vec_i8, vec_f32
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    claim_key,
                    vfrom,
                    vuntil,
                    vec_f32.len() as i64,
                    encode_i8_blob(&q8),
                    encode_f32_blob(vec_f32),
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn search_fts(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredChunk>> {
        let fts_query = build_safe_fts5_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();

        // Push metadata filters directly into SQL WHERE with bound parameters so post-filtering
        // can NEVER starve active results behind proposed/other-repo/expired matches.
        let mut sql = String::from(
            "SELECT c.chunk_id, c.doc_id, c.rel_path, c.corpus_kind, c.section_path,
                    c.line_start, c.line_end, c.symbols, c.code_tokens, c.prose,
                    c.content_hash, c.token_count, c.status, c.trust_tier, c.privacy,
                    c.valid_from_epoch, c.valid_until_epoch, c.is_pinned_callout,
                    d.repo, d.tags_json,
                    bm25(chunks_fts, 0.0, 3.0, 1.5, 1.0) AS rank
             FROM chunks_fts
             JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
             JOIN documents d ON d.doc_id = c.doc_id
             WHERE chunks_fts MATCH ?",
        );
        let mut bound: Vec<SqlVal> = vec![SqlVal::Text(fts_query)];
        push_chunk_sql_filters(&mut sql, &mut bound, "c", "d", filter);
        sql.push_str(" ORDER BY rank ASC");
        if filter.tags.is_empty() {
            sql.push_str(" LIMIT ?");
            bound.push(SqlVal::Integer(limit as i64));
        }

        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let rows = stmt
            .query_map(params_from_iter(bound.iter()), |r| {
                let chunk = row_to_chunk(r)?;
                let repo: Option<String> = r.get(18)?;
                let tags_json: String = r.get(19)?;
                let rank: f64 = r.get(20)?;
                Ok((chunk, repo, tags_json, rank))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let mut results = Vec::new();
        for row in rows {
            let (chunk, repo, tags_json, rank) =
                row.map_err(|e| KbError::Storage(e.to_string()))?;
            if !matches_filter(&chunk, repo.as_deref(), &tags_json, filter) {
                continue;
            }
            // Convert negative BM25 rank into positive bounded relevance score in (0, 1]
            let pos = (-rank).max(0.0) as f32;
            let score = pos / (pos + 2.0);
            results.push(ScoredChunk { chunk, score });
            if results.len() >= limit {
                break;
            }
        }
        Ok(results)
    }

    fn search_chunks_vector(
        &self,
        query_vec: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredChunk>> {
        if query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let q_i8 = quantize_i8(query_vec);
        let conn = self.conn.lock();

        // Partition & metadata pre-filter in SQLite (parameterized), then int8 shortlist -> top-100 exact f32 rescore
        let mut sql = String::from(
            "SELECT v.chunk_id, v.vec_i8, v.vec_f32, d.tags_json
             FROM vec_chunks v
             JOIN chunks c ON c.chunk_id = v.chunk_id
             JOIN documents d ON d.doc_id = c.doc_id
             WHERE 1=1",
        );
        let mut bound: Vec<SqlVal> = Vec::new();
        push_chunk_sql_filters(&mut sql, &mut bound, "v", "d", filter);

        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut shortlist: Vec<(String, i32, Vec<u8>)> = Vec::new();
        let rows = stmt
            .query_map(params_from_iter(bound.iter()), |r| {
                let cid: String = r.get(0)?;
                let i8_blob: Vec<u8> = r.get(1)?;
                let f32_blob: Vec<u8> = r.get(2)?;
                let tags_json: String = r.get(3)?;
                Ok((cid, i8_blob, f32_blob, tags_json))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;

        for row in rows {
            let (cid, i8_blob, f32_blob, tags_json) =
                row.map_err(|e| KbError::Storage(e.to_string()))?;
            if !filter.tags.is_empty() && !tags_match(&tags_json, &filter.tags) {
                continue;
            }
            let cand_i8 = decode_i8_blob(&i8_blob);
            let approx = dot_i8(&q_i8, &cand_i8);
            shortlist.push((cid, approx, f32_blob));
        }

        // Top-100 int8 shortlist
        shortlist.sort_by(|a, b| b.1.cmp(&a.1));
        shortlist.truncate(100.max(limit * 2));

        // Exact f32 cosine rescore on top-100 (<0.2 ms)
        let mut rescored: Vec<(String, f32)> = shortlist
            .into_iter()
            .map(|(cid, _, f32_blob)| {
                let v = decode_f32_blob(&f32_blob);
                let sim = cosine_f32(query_vec, &v);
                (cid, sim)
            })
            .collect();
        rescored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        rescored.truncate(limit);

        let mut out = Vec::with_capacity(rescored.len());
        for (cid, sim) in rescored {
            if let Some(chunk) = load_chunk_by_id(&conn, &cid)? {
                out.push(ScoredChunk {
                    chunk,
                    score: ((sim + 1.0) * 0.5).clamp(0.0, 1.0),
                });
            }
        }
        Ok(out)
    }

    fn search_triples_vector(
        &self,
        query_vec: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<ScoredTriple>> {
        if query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let q_i8 = quantize_i8(query_vec);
        let conn = self.conn.lock();
        let mut sql = String::from(
            "SELECT t.claim_key, t.source_path, t.chunk_id, t.subject, t.predicate, t.object,
                    t.confidence, t.canonical, t.evidence_span, t.valid_from_epoch, t.valid_until_epoch,
                    v.vec_i8, v.vec_f32, d.privacy, d.tags_json
             FROM vec_triples v
             JOIN triples t ON t.claim_key = v.claim_key
             INNER JOIN documents d ON d.rel_path = t.source_path
             WHERE 1=1",
        );
        let mut bound: Vec<SqlVal> = Vec::new();
        if let Some(ck) = filter.corpus_kind {
            sql.push_str(" AND d.corpus_kind = ?");
            bound.push(SqlVal::Text(ck.as_str().to_string()));
        }
        if let Some(tt) = filter.trust_tier {
            sql.push_str(" AND d.trust_tier = ?");
            bound.push(SqlVal::Text(tt.as_str().to_string()));
        }
        if let Some(pr) = filter.privacy_only {
            sql.push_str(" AND d.privacy = ?");
            bound.push(SqlVal::Text(pr.as_str().to_string()));
        }
        if !filter.include_proposed {
            sql.push_str(" AND d.status != 'proposed'");
        }
        if !filter.include_deprecated {
            sql.push_str(" AND d.status NOT IN ('deprecated', 'superseded')");
        }
        if let Some(as_of) = filter.as_of_epoch {
            sql.push_str(
                " AND (v.valid_until_epoch IS NULL OR v.valid_until_epoch >= ?) AND (v.valid_from_epoch IS NULL OR v.valid_from_epoch <= ?)",
            );
            bound.push(SqlVal::Integer(as_of));
            bound.push(SqlVal::Integer(as_of));
        }
        if let Some(ref repo) = filter.repo {
            sql.push_str(" AND d.repo = ?");
            bound.push(SqlVal::Text(repo.clone()));
        }

        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut shortlist: Vec<(ClaimTriple, PrivacyLevel, i32, Vec<u8>)> = Vec::new();
        let rows = stmt
            .query_map(params_from_iter(bound.iter()), |r| {
                let triple = row_to_triple(r)?;
                let i8_blob: Vec<u8> = r.get(11)?;
                let f32_blob: Vec<u8> = r.get(12)?;
                let privacy_str: String = r.get(13)?;
                let tags_json: String = r.get(14)?;
                Ok((
                    triple,
                    i8_blob,
                    f32_blob,
                    PrivacyLevel::parse(&privacy_str),
                    tags_json,
                ))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;

        for row in rows {
            let (triple, i8_blob, f32_blob, source_privacy, tags_json) =
                row.map_err(|e| KbError::Storage(e.to_string()))?;
            if !filter.tags.is_empty() && !tags_match(&tags_json, &filter.tags) {
                continue;
            }
            let approx = dot_i8(&q_i8, &decode_i8_blob(&i8_blob));
            shortlist.push((triple, source_privacy, approx, f32_blob));
        }

        shortlist.sort_by(|a, b| b.2.cmp(&a.2));
        shortlist.truncate(100.max(limit * 2));

        let mut rescored: Vec<ScoredTriple> = shortlist
            .into_iter()
            .map(|(triple, source_privacy, _, f32_blob)| {
                let sim = cosine_f32(query_vec, &decode_f32_blob(&f32_blob));
                ScoredTriple {
                    triple,
                    score: ((sim + 1.0) * 0.5).clamp(0.0, 1.0),
                    source_privacy,
                }
            })
            .collect();
        rescored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rescored.truncate(limit);
        Ok(rescored)
    }

    fn replace_source_graph_edges(
        &self,
        source_doc_path: &str,
        edges: &[GraphEdgeInput],
    ) -> KbResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| KbError::Storage(e.to_string()))?;
        tx.execute(
            "DELETE FROM graph_edges WHERE source_doc_path = ?1",
            params![source_doc_path],
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        for e in edges {
            tx.execute(
                "INSERT INTO graph_edges (
                    source_doc_path, src_key, src_kind, src_label, src_path,
                    dst_key, dst_kind, dst_label, dst_path, edge_kind, weight,
                    valid_from_epoch, valid_until_epoch
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    source_doc_path,
                    e.src_key,
                    e.src_kind.as_str(),
                    e.src_label,
                    e.src_path,
                    e.dst_key,
                    e.dst_kind.as_str(),
                    e.dst_label,
                    e.dst_path,
                    e.kind.as_str(),
                    e.weight as f64,
                    e.valid_from_epoch,
                    e.valid_until_epoch,
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        }
        tx.commit().map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn get_document(&self, rel_path: &str) -> KbResult<Option<DocumentRecord>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT doc_id, rel_path, title, corpus_kind, doc_type, status, trust_tier, pinned,
                    privacy, tags_json, repo, source_url, valid_from_epoch, valid_until_epoch,
                    supersedes_json, content_hash, token_count, l0_abstract, updated_at
             FROM documents WHERE rel_path = ?1",
            params![rel_path],
            row_to_document,
        )
        .optional()
        .map_err(|e| KbError::Storage(e.to_string()))
    }

    fn get_chunk(&self, chunk_id: &str) -> KbResult<Option<ChunkRecord>> {
        let conn = self.conn.lock();
        load_chunk_by_id(&conn, chunk_id)
    }

    fn list_doc_chunks(&self, doc_id: &str) -> KbResult<Vec<ChunkRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT chunk_id, doc_id, rel_path, corpus_kind, section_path, line_start, line_end,
                        symbols, code_tokens, prose, content_hash, token_count, status, trust_tier,
                        privacy, valid_from_epoch, valid_until_epoch, is_pinned_callout
                 FROM chunks WHERE doc_id = ?1 ORDER BY line_start ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![doc_id], row_to_chunk)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn list_doc_headings(&self, rel_path: &str) -> KbResult<Vec<HeadingNode>> {
        let conn = self.conn.lock();
        query_doc_headings(&conn, rel_path)
    }

    fn list_doc_claims(&self, rel_path: &str) -> KbResult<Vec<ClaimTriple>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT claim_key, source_path, chunk_id, subject, predicate, object, confidence,
                        canonical, evidence_span, valid_from_epoch, valid_until_epoch
                 FROM triples WHERE source_path = ?1 ORDER BY confidence DESC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![rel_path], row_to_triple)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn list_doc_symbols(&self, rel_path: &str) -> KbResult<Vec<SymbolRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT symbol_id, doc_id, rel_path, name, kind, language, line_start, line_end, calls_json, imports_json
                 FROM symbols WHERE rel_path = ?1 ORDER BY line_start ASC",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![rel_path], row_to_symbol)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn find_exact_symbol(&self, symbol_name: &str, limit: usize) -> KbResult<Vec<SymbolRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT symbol_id, doc_id, rel_path, name, kind, language, line_start, line_end, calls_json, imports_json
                 FROM symbols WHERE name = ?1 COLLATE NOCASE LIMIT ?2",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![symbol_name, limit as i64], row_to_symbol)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn list_long_docs_toc(
        &self,
        min_tokens: usize,
        filter: &SearchFilter,
        limit: usize,
    ) -> KbResult<Vec<(DocumentRecord, Vec<HeadingNode>)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();
        let mut sql = String::from(
            "SELECT d.doc_id, d.rel_path, d.title, d.corpus_kind, d.doc_type, d.status, d.trust_tier, d.pinned,
                    d.privacy, d.tags_json, d.repo, d.source_url, d.valid_from_epoch, d.valid_until_epoch,
                    d.supersedes_json, d.content_hash, d.token_count, d.l0_abstract, d.updated_at
             FROM documents d
             WHERE d.token_count >= ?
               AND EXISTS (SELECT 1 FROM headings h WHERE h.rel_path = d.rel_path)",
        );
        let mut bound: Vec<SqlVal> = vec![SqlVal::Integer(min_tokens as i64)];
        push_chunk_sql_filters(&mut sql, &mut bound, "d", "d", filter);
        sql.push_str(" ORDER BY d.token_count DESC, d.rel_path ASC");
        if filter.tags.is_empty() {
            sql.push_str(" LIMIT ?");
            bound.push(SqlVal::Integer(limit as i64));
        }
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params_from_iter(bound.iter()), row_to_document)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut docs = Vec::new();
        for r in rows {
            let doc = r.map_err(|e| KbError::Storage(e.to_string()))?;
            if !filter.tags.is_empty()
                && !filter
                    .tags
                    .iter()
                    .all(|req| doc.tags.iter().any(|t| t.eq_ignore_ascii_case(req)))
            {
                continue;
            }
            docs.push(doc);
            if docs.len() >= limit {
                break;
            }
        }
        drop(stmt);
        let mut out = Vec::with_capacity(docs.len());
        for d in docs {
            let h = query_doc_headings(&conn, &d.rel_path)?;
            out.push((d, h));
        }
        Ok(out)
    }

    fn list_pending_embedding_chunks(&self, limit: usize) -> KbResult<Vec<ChunkRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT c.chunk_id, c.doc_id, c.rel_path, c.corpus_kind, c.section_path,
                        c.line_start, c.line_end, c.symbols, c.code_tokens, c.prose,
                        c.content_hash, c.token_count, c.status, c.trust_tier, c.privacy,
                        c.valid_from_epoch, c.valid_until_epoch, c.is_pinned_callout
                 FROM chunks c
                 LEFT JOIN vec_chunks v ON v.chunk_id = c.chunk_id
                 WHERE v.chunk_id IS NULL
                 LIMIT ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], row_to_chunk)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn list_pending_embedding_triples(&self, limit: usize) -> KbResult<Vec<ClaimTriple>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT t.claim_key, t.source_path, t.chunk_id, t.subject, t.predicate, t.object,
                        t.confidence, t.canonical, t.evidence_span, t.valid_from_epoch, t.valid_until_epoch
                 FROM triples t
                 LEFT JOIN vec_triples v ON v.claim_key = t.claim_key
                 WHERE v.claim_key IS NULL
                 LIMIT ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], row_to_triple)
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn load_all_graph_edges(&self) -> KbResult<Vec<GraphEdgeInput>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT source_doc_path, src_key, src_kind, src_label, src_path,
                        dst_key, dst_kind, dst_label, dst_path, edge_kind, weight,
                        valid_from_epoch, valid_until_epoch
                 FROM graph_edges",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(GraphEdgeInput {
                    source_doc_path: Some(r.get(0)?),
                    src_key: r.get(1)?,
                    src_kind: NodeKind::parse(&r.get::<_, String>(2)?),
                    src_label: r.get(3)?,
                    src_path: r.get(4)?,
                    dst_key: r.get(5)?,
                    dst_kind: NodeKind::parse(&r.get::<_, String>(6)?),
                    dst_label: r.get(7)?,
                    dst_path: r.get(8)?,
                    kind: EdgeKind::parse(&r.get::<_, String>(9)?),
                    weight: r.get::<_, f64>(10)? as f32,
                    valid_from_epoch: r.get(11)?,
                    valid_until_epoch: r.get(12)?,
                })
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    fn list_temporal_conflicts(&self, as_of_epoch: Option<i64>) -> KbResult<Vec<TemporalConflict>> {
        let now_ts = as_of_epoch.unwrap_or_else(|| Utc::now().timestamp());
        let docs = self.list_all_documents()?;
        let mut superseded_map: HashMap<String, String> = HashMap::new();
        for d in &docs {
            for sup in &d.supersedes {
                let norm = sup
                    .trim()
                    .trim_start_matches("[[")
                    .trim_end_matches("]]")
                    .to_ascii_lowercase();
                superseded_map.insert(norm, d.rel_path.clone());
            }
        }

        let mut conflicts = Vec::new();
        for d in &docs {
            let stem = d
                .rel_path
                .rsplit('/')
                .next()
                .unwrap_or(&d.rel_path)
                .trim_end_matches(".md")
                .to_ascii_lowercase();
            let sup_by = superseded_map
                .get(&d.rel_path.to_ascii_lowercase())
                .or_else(|| superseded_map.get(&stem))
                .or_else(|| superseded_map.get(&d.title.to_ascii_lowercase()))
                .cloned();

            let expired = d.valid_until_epoch.is_some_and(|u| u < now_ts);
            if matches!(d.status, DocStatus::Deprecated | DocStatus::Superseded)
                || sup_by.is_some()
                || expired
            {
                let mut reasons = Vec::new();
                if matches!(d.status, DocStatus::Deprecated | DocStatus::Superseded) {
                    reasons.push(format!("status={}", d.status.as_str()));
                }
                if let Some(ref newer) = sup_by {
                    reasons.push(format!("superseded_by={newer}"));
                }
                if expired {
                    reasons.push("valid_until_expired".to_string());
                }
                conflicts.push(TemporalConflict {
                    path: d.rel_path.clone(),
                    status: d.status.as_str().to_string(),
                    superseded_by: sup_by,
                    valid_until: d.valid_until_epoch.and_then(|ts| {
                        DateTime::from_timestamp(ts, 0).map(|dt| dt.format("%Y-%m-%d").to_string())
                    }),
                    reason: reasons.join("; "),
                });
            }
        }
        Ok(conflicts)
    }

    fn compact_and_checkpoint(&self) -> KbResult<()> {
        let conn = self.conn.lock();
        conn.execute_batch(
            "INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');
             PRAGMA wal_checkpoint(TRUNCATE);
             PRAGMA optimize;",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    fn stats(&self) -> KbResult<StoreStats> {
        let conn = self.conn.lock();
        let sqlite_version: String = conn
            .query_row("SELECT sqlite_version()", [], |r| r.get(0))
            .unwrap_or_else(|_| "unknown".into());
        let count = |sql: &str| -> usize {
            conn.query_row(sql, [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                .max(0) as usize
        };
        let vec_pending_docs = count(
            "SELECT COUNT(DISTINCT c.doc_id) FROM chunks c LEFT JOIN vec_chunks v ON v.chunk_id = c.chunk_id WHERE v.chunk_id IS NULL",
        );
        Ok(StoreStats {
            sqlite_version,
            sqlite_vec_loaded: self.sqlite_vec_loaded,
            doc_count: count("SELECT COUNT(*) FROM documents"),
            chunk_count: count("SELECT COUNT(*) FROM chunks"),
            vec_chunk_count: count("SELECT COUNT(*) FROM vec_chunks"),
            vec_pending_docs,
            triple_count: count("SELECT COUNT(*) FROM triples"),
            vec_triple_count: count("SELECT COUNT(*) FROM vec_triples"),
            symbol_count: count("SELECT COUNT(*) FROM symbols"),
            edge_count: count("SELECT COUNT(*) FROM graph_edges"),
        })
    }
}

fn load_chunk_by_id(conn: &Connection, chunk_id: &str) -> KbResult<Option<ChunkRecord>> {
    conn.query_row(
        "SELECT chunk_id, doc_id, rel_path, corpus_kind, section_path, line_start, line_end,
                symbols, code_tokens, prose, content_hash, token_count, status, trust_tier,
                privacy, valid_from_epoch, valid_until_epoch, is_pinned_callout
         FROM chunks WHERE chunk_id = ?1",
        params![chunk_id],
        row_to_chunk,
    )
    .optional()
    .map_err(|e| KbError::Storage(e.to_string()))
}

fn row_to_document(r: &rusqlite::Row<'_>) -> rusqlite::Result<DocumentRecord> {
    let tags_json: String = r.get(9)?;
    let sup_json: String = r.get(14)?;
    let updated_raw: String = r.get(18)?;
    let updated_at = DateTime::parse_from_rfc3339(&updated_raw)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    Ok(DocumentRecord {
        doc_id: r.get(0)?,
        rel_path: r.get(1)?,
        title: r.get(2)?,
        corpus_kind: CorpusKind::parse(&r.get::<_, String>(3)?),
        doc_type: r.get(4)?,
        status: DocStatus::parse(&r.get::<_, String>(5)?),
        trust_tier: TrustTier::parse(&r.get::<_, String>(6)?),
        pinned: r.get::<_, i64>(7)? != 0,
        privacy: PrivacyLevel::parse(&r.get::<_, String>(8)?),
        tags: serde_json::from_str(&tags_json).unwrap_or_default(),
        repo: r.get(10)?,
        source_url: r.get(11)?,
        valid_from_epoch: r.get(12)?,
        valid_until_epoch: r.get(13)?,
        supersedes: serde_json::from_str(&sup_json).unwrap_or_default(),
        content_hash: r.get(15)?,
        token_count: r.get::<_, i64>(16)?.max(0) as usize,
        l0_abstract: r.get(17)?,
        updated_at,
    })
}

fn row_to_chunk(r: &rusqlite::Row<'_>) -> rusqlite::Result<ChunkRecord> {
    Ok(ChunkRecord {
        chunk_id: r.get(0)?,
        doc_id: r.get(1)?,
        rel_path: r.get(2)?,
        corpus_kind: CorpusKind::parse(&r.get::<_, String>(3)?),
        section_path: r.get(4)?,
        line_start: r.get::<_, i64>(5)?.max(1) as usize,
        line_end: r.get::<_, i64>(6)?.max(1) as usize,
        symbols: r.get(7)?,
        code_tokens: r.get(8)?,
        prose: r.get(9)?,
        content_hash: r.get(10)?,
        token_count: r.get::<_, i64>(11)?.max(0) as usize,
        status: DocStatus::parse(&r.get::<_, String>(12)?),
        trust_tier: TrustTier::parse(&r.get::<_, String>(13)?),
        privacy: PrivacyLevel::parse(&r.get::<_, String>(14)?),
        valid_from_epoch: r.get(15)?,
        valid_until_epoch: r.get(16)?,
        is_pinned_callout: r.get::<_, i64>(17)? != 0,
    })
}

fn query_doc_headings(conn: &Connection, rel_path: &str) -> KbResult<Vec<HeadingNode>> {
    let mut stmt = conn
        .prepare(
            "SELECT level, title, disambiguated_path, line_start, line_end, token_estimate
             FROM headings WHERE rel_path = ?1 ORDER BY line_start ASC",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
    let rows = stmt
        .query_map(params![rel_path], |r| {
            Ok(HeadingNode {
                level: r.get::<_, i64>(0)? as u8,
                title: r.get(1)?,
                disambiguated_path: r.get(2)?,
                line_start: r.get::<_, i64>(3)? as usize,
                line_end: r.get::<_, i64>(4)? as usize,
                token_estimate: r.get::<_, i64>(5)? as usize,
            })
        })
        .map_err(|e| KbError::Storage(e.to_string()))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
    }
    Ok(out)
}

fn row_to_triple(r: &rusqlite::Row<'_>) -> rusqlite::Result<ClaimTriple> {
    let pred_str: String = r.get(4)?;
    Ok(ClaimTriple {
        claim_key: r.get(0)?,
        source_path: r.get(1)?,
        chunk_id: r.get(2)?,
        subject: r.get(3)?,
        predicate: RelationPredicate::parse(&pred_str).unwrap_or(RelationPredicate::Uses),
        object: r.get(5)?,
        confidence: r.get::<_, f64>(6)? as f32,
        canonical: r.get::<_, i64>(7)? != 0,
        evidence_span: r.get(8)?,
        valid_from_epoch: r.get(9)?,
        valid_until_epoch: r.get(10)?,
    })
}

fn row_to_symbol(r: &rusqlite::Row<'_>) -> rusqlite::Result<SymbolRecord> {
    let calls_json: String = r.get(8)?;
    let imports_json: String = r.get(9)?;
    Ok(SymbolRecord {
        symbol_id: r.get(0)?,
        doc_id: r.get(1)?,
        rel_path: r.get(2)?,
        name: r.get(3)?,
        kind: r.get(4)?,
        language: r.get(5)?,
        line_start: r.get::<_, i64>(6)?.max(1) as usize,
        line_end: r.get::<_, i64>(7)?.max(1) as usize,
        calls: serde_json::from_str(&calls_json).unwrap_or_default(),
        imports: serde_json::from_str(&imports_json).unwrap_or_default(),
    })
}

fn push_chunk_sql_filters(
    sql: &mut String,
    bound: &mut Vec<SqlVal>,
    chunk_alias: &str,
    doc_alias: &str,
    filter: &SearchFilter,
) {
    if let Some(ck) = filter.corpus_kind {
        sql.push_str(&format!(" AND {chunk_alias}.corpus_kind = ?"));
        bound.push(SqlVal::Text(ck.as_str().to_string()));
    }
    if let Some(tt) = filter.trust_tier {
        sql.push_str(&format!(" AND {chunk_alias}.trust_tier = ?"));
        bound.push(SqlVal::Text(tt.as_str().to_string()));
    }
    if let Some(pr) = filter.privacy_only {
        sql.push_str(&format!(" AND {chunk_alias}.privacy = ?"));
        bound.push(SqlVal::Text(pr.as_str().to_string()));
    }
    if !filter.include_proposed {
        sql.push_str(&format!(" AND {chunk_alias}.status != 'proposed'"));
    }
    if !filter.include_deprecated {
        sql.push_str(&format!(
            " AND {chunk_alias}.status NOT IN ('deprecated', 'superseded')"
        ));
    }
    if let Some(as_of) = filter.as_of_epoch {
        sql.push_str(&format!(
            " AND ({chunk_alias}.valid_until_epoch IS NULL OR {chunk_alias}.valid_until_epoch >= ?) AND ({chunk_alias}.valid_from_epoch IS NULL OR {chunk_alias}.valid_from_epoch <= ?)"
        ));
        bound.push(SqlVal::Integer(as_of));
        bound.push(SqlVal::Integer(as_of));
    }
    if let Some(ref repo) = filter.repo {
        sql.push_str(&format!(" AND {doc_alias}.repo = ?"));
        bound.push(SqlVal::Text(repo.clone()));
    }
}

fn matches_filter(
    chunk: &ChunkRecord,
    repo: Option<&str>,
    tags_json: &str,
    filter: &SearchFilter,
) -> bool {
    if let Some(ck) = filter.corpus_kind
        && chunk.corpus_kind != ck
    {
        return false;
    }
    if let Some(tt) = filter.trust_tier
        && chunk.trust_tier != tt
    {
        return false;
    }
    if let Some(pr) = filter.privacy_only
        && chunk.privacy != pr
    {
        return false;
    }
    if !filter.include_proposed && chunk.status == DocStatus::Proposed {
        return false;
    }
    if !filter.include_deprecated
        && matches!(chunk.status, DocStatus::Deprecated | DocStatus::Superseded)
    {
        return false;
    }
    if let Some(as_of) = filter.as_of_epoch {
        if let Some(until) = chunk.valid_until_epoch
            && until < as_of
        {
            return false;
        }
        if let Some(from) = chunk.valid_from_epoch
            && from > as_of
        {
            return false;
        }
    }
    if let Some(want_repo) = &filter.repo
        && repo != Some(want_repo.as_str())
    {
        return false;
    }
    if !filter.tags.is_empty() && !tags_match(tags_json, &filter.tags) {
        return false;
    }
    true
}

fn tags_match(tags_json: &str, required_tags: &[String]) -> bool {
    let doc_tags: Vec<String> = serde_json::from_str(tags_json).unwrap_or_default();
    required_tags
        .iter()
        .all(|req| doc_tags.iter().any(|t| t.eq_ignore_ascii_case(req)))
}

struct TripleEntityCorpus {
    entities: BTreeMap<String, String>,
    excluded_pairs: HashSet<(String, String)>,
}

fn ordered_entity_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn canonical_alnum_form(norm: &str) -> String {
    norm.replace("::", "")
        .chars()
        .filter(|c| !matches!(c, '_' | '-' | '.' | '/') && !c.is_whitespace())
        .collect()
}

fn extract_digit_sequences(s: &str) -> Vec<String> {
    let mut seqs = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            seqs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        seqs.push(cur);
    }
    seqs
}

fn has_conflicting_digit_sequences(a: &str, b: &str) -> bool {
    let da = extract_digit_sequences(a);
    let db = extract_digit_sequences(b);
    if !da.is_empty() && !db.is_empty() && da != db {
        return true;
    }
    // Also reject unversioned vs versioned pairs sharing the exact same non-digit stem
    // (e.g. `EmbeddingGemma` vs `EmbeddingGemma2`).
    if da != db {
        let stem_a: String = canonical_alnum_form(a)
            .chars()
            .filter(|c| !c.is_ascii_digit())
            .collect();
        let stem_b: String = canonical_alnum_form(b)
            .chars()
            .filter(|c| !c.is_ascii_digit())
            .collect();
        if !stem_a.is_empty() && stem_a == stem_b {
            return true;
        }
    }
    false
}

fn entity_surface_features(raw: &str, norm: &str) -> HashMap<String, f32> {
    let mut feats: HashMap<String, f32> = HashMap::new();
    for tok in kb_core::pretokenize_code(raw).split_whitespace() {
        *feats.entry(format!("t:{tok}")).or_insert(0.0) += 1.0;
    }
    let chars: Vec<char> = norm.chars().collect();
    if chars.len() >= 3 {
        for window in chars.windows(3) {
            let gram: String = window.iter().collect();
            *feats.entry(format!("g:{gram}")).or_insert(0.0) += 1.0;
        }
    }
    feats
}

fn sparse_cosine(a: &HashMap<String, f32>, b: &HashMap<String, f32>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    for (k, &va) in smaller {
        if let Some(&vb) = larger.get(k) {
            dot += va * vb;
        }
    }
    let norm_a: f32 = a.values().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b: f32 = b.values().map(|v| v * v).sum::<f32>().sqrt();
    if norm_a <= 1e-12 || norm_b <= 1e-12 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(0.0, 1.0)
    }
}

fn build_synonymy_edge(norm_a: &str, norm_b: &str) -> GraphEdgeInput {
    GraphEdgeInput {
        src_key: format!("ent:{norm_a}"),
        src_kind: NodeKind::Entity,
        src_label: norm_a.to_string(),
        src_path: None,
        dst_key: format!("ent:{norm_b}"),
        dst_kind: NodeKind::Entity,
        dst_label: norm_b.to_string(),
        dst_path: None,
        kind: EdgeKind::Synonymy,
        weight: 0.70,
        valid_from_epoch: None,
        valid_until_epoch: None,
        source_doc_path: Some("_synonymy".to_string()),
    }
}

/// Safely quote user query tokens for FTS5 MATCH without syntax crashes on punctuation.
pub fn build_safe_fts5_query(query: &str) -> String {
    let mut terms: Vec<String> = Vec::new();
    for raw in kb_core::pretokenize_code(query).split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if cleaned.len() >= 2 && !terms.contains(&cleaned) {
            terms.push(cleaned);
        }
        if terms.len() >= 12 {
            break;
        }
    }
    if terms.is_empty() {
        return String::new();
    }
    terms
        .into_iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use kb_core::{blake3_hex, claim_deterministic_key, pretokenize_code};

    fn sample_bundle(
        rel_path: &str,
        status: DocStatus,
        privacy: PrivacyLevel,
        valid_until: Option<i64>,
        text: &str,
    ) -> DocumentBundle {
        let doc_id = blake3_hex(rel_path.as_bytes());
        let chunk_id = format!("{doc_id}#c0");
        DocumentBundle {
            doc: DocumentRecord {
                doc_id: doc_id.clone(),
                rel_path: rel_path.into(),
                title: rel_path.into(),
                corpus_kind: CorpusKind::Note,
                doc_type: "note".into(),
                status,
                trust_tier: TrustTier::TrustedLocal,
                pinned: false,
                privacy,
                tags: vec!["rag".into()],
                repo: Some("kb".into()),
                source_url: None,
                valid_from_epoch: None,
                valid_until_epoch: valid_until,
                supersedes: vec![],
                content_hash: blake3_hex(text.as_bytes()),
                token_count: 100,
                l0_abstract: text.into(),
                updated_at: Utc::now(),
            },
            chunks: vec![ChunkRecord {
                chunk_id: chunk_id.clone(),
                doc_id,
                rel_path: rel_path.into(),
                corpus_kind: CorpusKind::Note,
                section_path: "# Root".into(),
                line_start: 1,
                line_end: 5,
                symbols: "GraphSnapshot".into(),
                code_tokens: pretokenize_code(text),
                prose: text.into(),
                content_hash: blake3_hex(text.as_bytes()),
                token_count: 100,
                status,
                trust_tier: TrustTier::TrustedLocal,
                privacy,
                valid_from_epoch: None,
                valid_until_epoch: valid_until,
                is_pinned_callout: false,
            }],
            headings: vec![],
            symbols: vec![],
            edges: vec![],
            claims: vec![ClaimTriple {
                claim_key: claim_deterministic_key(
                    rel_path,
                    "HippoRAG",
                    RelationPredicate::Uses,
                    "PersonalizedPageRank",
                ),
                source_path: rel_path.into(),
                chunk_id: Some(chunk_id),
                subject: "HippoRAG".into(),
                predicate: RelationPredicate::Uses,
                object: "PersonalizedPageRank".into(),
                confidence: 0.9,
                canonical: false,
                evidence_span: Some(text.into()),
                valid_from_epoch: None,
                valid_until_epoch: valid_until,
            }],
        }
    }

    #[test]
    fn regression_delete_update_and_metadata_filtered_vector_search() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();
        let b1 = sample_bundle(
            "wiki/a.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            Some(2000),
            "GraphSnapshot executes PersonalizedPageRank cleanly.",
        );
        let b2 = sample_bundle(
            "proposed/b.md",
            DocStatus::Proposed,
            PrivacyLevel::LocalOnly,
            None,
            "Proposed secret note on PersonalizedPageRank.",
        );
        store.upsert_document_bundle(&b1).unwrap();
        store.upsert_document_bundle(&b2).unwrap();

        let v1 = vec![1.0f32, 0.0, 0.0, 0.0];
        let v2 = vec![0.99f32, 0.141, 0.0, 0.0];
        store
            .upsert_chunk_vectors(&[
                (b1.chunks[0].chunk_id.clone(), CorpusKind::Note, v1.clone()),
                (b2.chunks[0].chunk_id.clone(), CorpusKind::Note, v2.clone()),
            ])
            .unwrap();
        store
            .upsert_triple_vectors(&[(b1.claims[0].claim_key.clone(), v1.clone())])
            .unwrap();

        // Filter excludes proposed by default
        let hits = store
            .search_chunks_vector(&v1, &SearchFilter::default(), 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].chunk.rel_path, "wiki/a.md");

        // Bi-temporal as_of filter excludes expired doc (valid_until=2000 < as_of=3000)
        let f_future = SearchFilter {
            as_of_epoch: Some(3000),
            include_proposed: true,
            ..Default::default()
        };
        let hits_future = store.search_chunks_vector(&v1, &f_future, 5).unwrap();
        assert_eq!(hits_future.len(), 1);
        assert_eq!(hits_future[0].chunk.rel_path, "proposed/b.md");

        // vec_triples search works and respects as_of + SearchFilter (proposed/privacy/trust)
        let f_valid_t = SearchFilter {
            as_of_epoch: Some(1500),
            ..Default::default()
        };
        let f_expired_t = SearchFilter {
            as_of_epoch: Some(3000),
            ..Default::default()
        };
        assert_eq!(
            store
                .search_triples_vector(&v1, &f_valid_t, 5)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .search_triples_vector(&v1, &f_expired_t, 5)
                .unwrap()
                .len(),
            0
        );

        // UPDATE replaces chunks & cascades cleanly
        let b1_updated = sample_bundle(
            "wiki/a.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Updated camelCaseSymbol content.",
        );
        store.upsert_document_bundle(&b1_updated).unwrap();
        let fts_hits = store
            .search_fts("camel case", &SearchFilter::default(), 5)
            .unwrap();
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].chunk.rel_path, "wiki/a.md");

        // Regression: FTS SQL-pushed filters must NEVER starve active hits behind 50 proposed hits
        for i in 0..50 {
            let prop = sample_bundle(
                &format!("proposed/flood-{i}.md"),
                DocStatus::Proposed,
                PrivacyLevel::Standard,
                None,
                "starvationtoken starvationtoken starvationtoken",
            );
            store.upsert_document_bundle(&prop).unwrap();
        }
        let active_needle = sample_bundle(
            "wiki/needle.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "one mention of starvationtoken in active note",
        );
        store.upsert_document_bundle(&active_needle).unwrap();
        let needle_hits = store
            .search_fts("starvationtoken", &SearchFilter::default(), 5)
            .unwrap();
        assert_eq!(needle_hits.len(), 1);
        assert_eq!(needle_hits[0].chunk.rel_path, "wiki/needle.md");

        // DELETE cascades chunks, fts, vec_chunks, triples
        assert!(store.delete_document("wiki/a.md").unwrap());
        assert!(store.get_document("wiki/a.md").unwrap().is_none());
        assert!(
            store
                .search_fts("camel case", &SearchFilter::default(), 5)
                .unwrap()
                .is_empty()
        );
        store.compact_and_checkpoint().unwrap();
    }

    #[test]
    fn list_long_docs_toc_skips_headingless_docs_before_sql_limit() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();

        // Insert 20 large heading-less code files (exceeding the LIMIT 15 window)
        for i in 0..20 {
            let mut b = sample_bundle(
                &format!("repos/big_{i}.rs"),
                DocStatus::Active,
                PrivacyLevel::Standard,
                None,
                "pub fn large_code_file() {}",
            );
            b.doc.corpus_kind = CorpusKind::Code;
            b.doc.token_count = 6000 + i;
            b.headings.clear();
            store.upsert_document_bundle(&b).unwrap();
        }

        // Also insert 20 large `status: proposed` Markdown docs with headings (exceeding LIMIT 15)
        // to ensure SQL-level SearchFilter prevents proposed/wrong-tag docs from starving active docs.
        for i in 0..20 {
            let mut p = sample_bundle(
                &format!("proposed/draft_{i}.md"),
                DocStatus::Proposed,
                PrivacyLevel::Standard,
                None,
                "# Draft\nLarge proposed draft.",
            );
            p.doc.token_count = 7000 + i;
            p.doc.tags = vec!["draft".into()];
            p.headings = vec![HeadingNode {
                level: 1,
                title: "Draft".into(),
                disambiguated_path: "# Draft".into(),
                line_start: 1,
                line_end: 50,
                token_estimate: 7000 + i,
            }];
            store.upsert_document_bundle(&p).unwrap();
        }

        // Insert a smaller active Markdown doc with headings (>= 4000 tokens)
        let mut md = sample_bundle(
            "wiki/spec.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "# Architecture\nDetailed specification.",
        );
        md.doc.token_count = 4200;
        md.doc.tags = vec!["rag".into(), "architecture".into()];
        md.headings = vec![HeadingNode {
            level: 1,
            title: "Architecture".into(),
            disambiguated_path: "# Architecture".into(),
            line_start: 1,
            line_end: 50,
            token_estimate: 4200,
        }];
        store.upsert_document_bundle(&md).unwrap();

        let default_filter = SearchFilter::default();
        let long_4k = store.list_long_docs_toc(4000, &default_filter, 15).unwrap();
        assert_eq!(long_4k.len(), 1);
        assert_eq!(long_4k[0].0.rel_path, "wiki/spec.md");
        assert_eq!(long_4k[0].1.len(), 1);

        let long_1 = store.list_long_docs_toc(1, &default_filter, 15).unwrap();
        assert_eq!(long_1.len(), 1);
        assert_eq!(long_1[0].0.rel_path, "wiki/spec.md");

        // Tag filter must also not starve behind 20 larger docs when include_proposed=true
        let tag_filter = SearchFilter {
            include_proposed: true,
            tags: vec!["ARCHITECTURE".into()],
            ..Default::default()
        };
        let tagged = store.list_long_docs_toc(4000, &tag_filter, 2).unwrap();
        assert_eq!(tagged.len(), 1);
        assert_eq!(tagged[0].0.rel_path, "wiki/spec.md");

        // limit == 0 returns empty even with tag filters active
        assert!(
            store
                .list_long_docs_toc(4000, &tag_filter, 0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn delete_document_does_not_wipe_sentinel_graph_edges_when_doc_absent() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();

        let mk_edge = |src: &str, dst: &str, kind: EdgeKind, source_doc: &str| GraphEdgeInput {
            src_key: src.into(),
            src_kind: NodeKind::Document,
            src_label: src.into(),
            src_path: None,
            dst_key: dst.into(),
            dst_kind: NodeKind::Document,
            dst_label: dst.into(),
            dst_path: None,
            kind,
            weight: 0.7,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_doc_path: Some(source_doc.into()),
        };

        store
            .replace_source_graph_edges(
                "_git_cochange",
                &[mk_edge(
                    "doc:wiki/a.md",
                    "doc:wiki/b.md",
                    EdgeKind::GitCochange,
                    "_git_cochange",
                )],
            )
            .unwrap();
        store
            .replace_source_graph_edges(
                "_synonymy",
                &[mk_edge(
                    "ent:alpha",
                    "ent:beta",
                    EdgeKind::Synonymy,
                    "_synonymy",
                )],
            )
            .unwrap();
        store
            .replace_source_graph_edges(
                "_scip_import",
                &[mk_edge(
                    "sym:Foo",
                    "sym:Bar",
                    EdgeKind::Calls,
                    "_scip_import",
                )],
            )
            .unwrap();

        let mut real_doc = sample_bundle(
            "wiki/real.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Real indexed note with edge.",
        );
        real_doc.edges = vec![mk_edge(
            "doc:wiki/real.md",
            "doc:wiki/target.md",
            EdgeKind::Wikilink,
            "wiki/real.md",
        )];
        store.upsert_document_bundle(&real_doc).unwrap();

        // Deleting unindexed vault-root files matching sentinel keys must return false and preserve edges.
        for sentinel in ["_git_cochange", "_synonymy", "_scip_import"] {
            assert!(!store.delete_document(sentinel).unwrap());
        }
        let edges_after_sentinel_del = store.load_all_graph_edges().unwrap();
        assert_eq!(edges_after_sentinel_del.len(), 4);
        for sentinel in ["_git_cochange", "_synonymy", "_scip_import"] {
            assert!(
                edges_after_sentinel_del
                    .iter()
                    .any(|e| e.source_doc_path.as_deref() == Some(sentinel)),
                "sentinel {sentinel} edges should survive absent-document delete"
            );
        }

        // Deleting a real indexed document still removes its chunks, FTS, triples, and edges.
        assert!(store.delete_document("wiki/real.md").unwrap());
        assert!(store.list_doc_claims("wiki/real.md").unwrap().is_empty());
        assert!(
            store
                .search_fts("Real indexed note", &SearchFilter::default(), 5)
                .unwrap()
                .is_empty()
        );
        let remaining_edges = store.load_all_graph_edges().unwrap();
        assert_eq!(remaining_edges.len(), 3);
        assert!(
            remaining_edges
                .iter()
                .all(|e| e.source_doc_path.as_deref() != Some("wiki/real.md"))
        );
    }

    #[test]
    fn compute_entity_synonymy_edges_avoids_triple_averaging_and_contradictions() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();
        let mut bundle = sample_bundle(
            "wiki/graph.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Graph architecture claims.",
        );
        let mk_claim = |subj: &str, pred: RelationPredicate, obj: &str| ClaimTriple {
            claim_key: claim_deterministic_key("wiki/graph.md", subj, pred, obj),
            source_path: "wiki/graph.md".into(),
            chunk_id: None,
            subject: subj.into(),
            predicate: pred,
            object: obj.into(),
            confidence: 0.9,
            canonical: false,
            evidence_span: None,
            valid_from_epoch: None,
            valid_until_epoch: None,
        };
        bundle.claims = vec![
            mk_claim("FrozenCsr", RelationPredicate::Uses, "ArcSwap"),
            mk_claim("frozen_csr", RelationPredicate::Implements, "GraphIndex"),
            mk_claim("CacheV1", RelationPredicate::Contradicts, "CacheV2"),
            mk_claim("PolicyAlpha", RelationPredicate::Contradicts, "PolicyAlpha"),
            mk_claim("AuthModel", RelationPredicate::Contradicts, "Auth_Model"),
            mk_claim("CacheEngine", RelationPredicate::ComparesTo, "cache_engine"),
            mk_claim("PolicyV1", RelationPredicate::Uses, "RateLimiter"),
            mk_claim("PolicyV2", RelationPredicate::Uses, "CircuitBreaker"),
            mk_claim("ADR-001", RelationPredicate::Cites, "SQLite WAL"),
            mk_claim("ADR-002", RelationPredicate::Cites, "sqlite_wal"),
        ];
        store.upsert_document_bundle(&bundle).unwrap();

        // Populate vec_triples to make sure the old triple-vector-averaging bug would trigger
        let triple_vecs: Vec<(String, Vec<f32>)> = bundle
            .claims
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut v = vec![0.0f32; 12];
                v[i % 12] = 1.0;
                (c.claim_key.clone(), v)
            })
            .collect();
        store.upsert_triple_vectors(&triple_vecs).unwrap();

        let edges = store.compute_entity_synonymy_edges(0.85).unwrap();
        let has_pair = |a: &str, b: &str| {
            edges
                .iter()
                .any(|e| (e.src_key == a && e.dst_key == b) || (e.src_key == b && e.dst_key == a))
        };

        // Must NOT create false synonyms from shared triple, contradictions, compares_to, or versions
        assert!(
            !has_pair("ent:frozencsr", "ent:arcswap"),
            "FrozenCsr and ArcSwap sharing a triple must NOT be synonyms"
        );
        assert!(!has_pair("ent:cachev1", "ent:cachev2"));
        assert!(!has_pair("ent:policyalpha", "ent:policyalpha"));
        assert!(
            !has_pair("ent:authmodel", "ent:auth_model"),
            "contradicting entities must NOT be linked as synonyms"
        );
        assert!(
            !has_pair("ent:cacheengine", "ent:cache_engine"),
            "compared entities must NOT be linked as synonyms"
        );
        assert!(
            !has_pair("ent:policyv1", "ent:policyv2"),
            "distinct versioned entities PolicyV1 vs PolicyV2 must NOT be synonyms"
        );
        assert!(
            !has_pair("ent:adr-001", "ent:adr-002"),
            "distinct numbered entities ADR-001 vs ADR-002 must NOT be synonyms"
        );

        // Genuine entity surface-form synonyms MUST be linked
        assert!(
            has_pair("ent:frozencsr", "ent:frozen_csr"),
            "FrozenCsr and frozen_csr must produce a synonymy edge"
        );
        assert!(
            has_pair("ent:sqlite wal", "ent:sqlite_wal"),
            "SQLite WAL and sqlite_wal must produce a synonymy edge"
        );
        for edge in &edges {
            assert_eq!(edge.kind, EdgeKind::Synonymy);
            assert!((edge.weight - 0.70).abs() < 1e-6);
            assert_eq!(edge.source_doc_path.as_deref(), Some("_synonymy"));
        }
    }

    #[test]
    fn search_triples_vector_excludes_orphaned_triples_without_document() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();
        let valid_doc = sample_bundle(
            "wiki/valid.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Valid note claim.",
        );
        store.upsert_document_bundle(&valid_doc).unwrap();
        let q = vec![1.0f32, 0.0, 0.0, 0.0];
        store
            .upsert_triple_vectors(&[(valid_doc.claims[0].claim_key.clone(), q.clone())])
            .unwrap();

        // Directly insert an orphaned triple + vector whose source_path has NO documents row
        let orphan_key = claim_deterministic_key(
            "wiki/orphan_deleted.md",
            "SecretEntity",
            RelationPredicate::Uses,
            "InternalKey",
        );
        {
            let conn = store.conn.lock();
            conn.execute(
                "INSERT INTO triples (
                    claim_key, source_path, chunk_id, subject, predicate, object, confidence,
                    canonical, evidence_span, valid_from_epoch, valid_until_epoch
                 ) VALUES (?1, ?2, NULL, 'SecretEntity', 'uses', 'InternalKey', 0.95, 0, NULL, NULL, NULL)",
                params![orphan_key, "wiki/orphan_deleted.md"],
            )
            .unwrap();
        }
        store
            .upsert_triple_vectors(&[(orphan_key.clone(), q.clone())])
            .unwrap();

        // Default filter must exclude orphan
        let hits = store
            .search_triples_vector(&q, &SearchFilter::default(), 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].triple.source_path, "wiki/valid.md");

        // Explicit filters (corpus_kind, trust_tier, privacy_only) must also exclude orphan
        let strict_filter = SearchFilter {
            corpus_kind: Some(CorpusKind::Note),
            trust_tier: Some(TrustTier::TrustedLocal),
            privacy_only: Some(PrivacyLevel::Standard),
            ..Default::default()
        };
        let strict_hits = store.search_triples_vector(&q, &strict_filter, 10).unwrap();
        assert_eq!(strict_hits.len(), 1);
        assert_eq!(strict_hits[0].triple.source_path, "wiki/valid.md");
    }

    #[test]
    fn compute_entity_synonymy_edges_with_embeddings_respects_exclusions_and_digits() {
        let store = SqliteRetrievalStore::open_in_memory().unwrap();
        let mut bundle = sample_bundle(
            "wiki/emb.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Entity embedding synonymy tests.",
        );
        bundle.claims = vec![
            ClaimTriple {
                claim_key: claim_deterministic_key(
                    "wiki/emb.md",
                    "AuthModel",
                    RelationPredicate::Contradicts,
                    "OAuthModel",
                ),
                source_path: "wiki/emb.md".into(),
                chunk_id: None,
                subject: "AuthModel".into(),
                predicate: RelationPredicate::Contradicts,
                object: "OAuthModel".into(),
                confidence: 0.9,
                canonical: false,
                evidence_span: None,
                valid_from_epoch: None,
                valid_until_epoch: None,
            },
            ClaimTriple {
                claim_key: claim_deterministic_key(
                    "wiki/emb.md",
                    "RedisCache",
                    RelationPredicate::ComparesTo,
                    "ValkeyCache",
                ),
                source_path: "wiki/emb.md".into(),
                chunk_id: None,
                subject: "RedisCache".into(),
                predicate: RelationPredicate::ComparesTo,
                object: "ValkeyCache".into(),
                confidence: 0.9,
                canonical: false,
                evidence_span: None,
                valid_from_epoch: None,
                valid_until_epoch: None,
            },
        ];
        store.upsert_document_bundle(&bundle).unwrap();

        let mut embeddings = HashMap::new();
        // Contradicting pair with identical vectors -> MUST still be excluded
        embeddings.insert("AuthModel".into(), vec![1.0, 0.0, 0.0, 0.0]);
        embeddings.insert("OAuthModel".into(), vec![1.0, 0.0, 0.0, 0.0]);
        // ComparesTo pair with identical vectors -> MUST still be excluded
        embeddings.insert("RedisCache".into(), vec![0.0, 1.0, 0.0, 0.0]);
        embeddings.insert("ValkeyCache".into(), vec![0.0, 1.0, 0.0, 0.0]);
        // Distinct version numbers with identical vectors -> MUST still be excluded
        embeddings.insert("PolicyV1".into(), vec![0.0, 0.0, 1.0, 0.0]);
        embeddings.insert("PolicyV2".into(), vec![0.0, 0.0, 1.0, 0.0]);
        // Genuine semantic synonyms with high cosine -> MUST be linked
        embeddings.insert("VectorIndex".into(), vec![0.0, 0.0, 0.0, 1.0]);
        embeddings.insert("EmbeddingStore".into(), vec![0.0, 0.0, 0.1, 0.995]);

        let edges = store
            .compute_entity_synonymy_edges_with_embeddings(0.90, &embeddings)
            .unwrap();
        assert_eq!(edges.len(), 1);
        let e = &edges[0];
        assert!(
            (e.src_key == "ent:embeddingstore" && e.dst_key == "ent:vectorindex")
                || (e.src_key == "ent:vectorindex" && e.dst_key == "ent:embeddingstore")
        );
        assert_eq!(e.kind, EdgeKind::Synonymy);
        assert!((e.weight - 0.70).abs() < 1e-6);
    }

    #[test]
    fn sqlite_retrieval_store_sets_busy_timeout_5000_and_synonymy_excludes_private_proposed_untrusted()
     {
        let dir = tempfile::TempDir::new().unwrap();
        let store = SqliteRetrievalStore::open(&dir.path().join("index.db"), None).unwrap();
        let timeout: i64 = store
            .conn
            .lock()
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(timeout, 5000);

        // Public doc defines unversioned & versioned pair (`EmbeddingGemma` vs `EmbeddingGemma2`)
        // plus one half of a synonym pair whose twin lives ONLY in private/proposed/untrusted docs.
        let mut pub_doc = sample_bundle(
            "wiki/pub.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Public doc.",
        );
        let mk_c = |path: &str, s: &str, p: RelationPredicate, o: &str| ClaimTriple {
            claim_key: claim_deterministic_key(path, s, p, o),
            source_path: path.into(),
            chunk_id: None,
            subject: s.into(),
            predicate: p,
            object: o.into(),
            confidence: 0.9,
            canonical: false,
            evidence_span: None,
            valid_from_epoch: None,
            valid_until_epoch: None,
        };
        pub_doc.claims = vec![
            mk_c(
                "wiki/pub.md",
                "EmbeddingGemma",
                RelationPredicate::Uses,
                "MRL",
            ),
            mk_c(
                "wiki/pub.md",
                "EmbeddingGemma2",
                RelationPredicate::Uses,
                "Ollama",
            ),
            mk_c(
                "wiki/pub.md",
                "SharedAnchor",
                RelationPredicate::Uses,
                "SQLite",
            ),
        ];
        store.upsert_document_bundle(&pub_doc).unwrap();

        // Private doc with matching surface-form twin + internal secret synonym pair
        let mut priv_doc = sample_bundle(
            "secrets/keys.md",
            DocStatus::Active,
            PrivacyLevel::LocalOnly,
            None,
            "Private secrets.",
        );
        priv_doc.claims = vec![
            mk_c(
                "secrets/keys.md",
                "shared_anchor",
                RelationPredicate::Uses,
                "VaultMasterKey",
            ),
            mk_c(
                "secrets/keys.md",
                "vault_master_key",
                RelationPredicate::Implements,
                "KMS",
            ),
        ];
        store.upsert_document_bundle(&priv_doc).unwrap();

        // Proposed doc with synonym pair
        let mut prop_doc = sample_bundle(
            "proposed/draft.md",
            DocStatus::Proposed,
            PrivacyLevel::Standard,
            None,
            "Proposed draft.",
        );
        prop_doc.claims = vec![
            mk_c(
                "proposed/draft.md",
                "DraftEntity",
                RelationPredicate::Uses,
                "DraftTarget",
            ),
            mk_c(
                "proposed/draft.md",
                "draft_entity",
                RelationPredicate::Uses,
                "OtherTarget",
            ),
        ];
        store.upsert_document_bundle(&prop_doc).unwrap();

        // Untrusted external doc with synonym pair
        let mut untrusted_doc = sample_bundle(
            "raw/clip.md",
            DocStatus::Active,
            PrivacyLevel::Standard,
            None,
            "Untrusted web clip.",
        );
        untrusted_doc.doc.trust_tier = TrustTier::UntrustedExternal;
        for ch in &mut untrusted_doc.chunks {
            ch.trust_tier = TrustTier::UntrustedExternal;
        }
        untrusted_doc.claims = vec![
            mk_c(
                "raw/clip.md",
                "ExternalTopic",
                RelationPredicate::Uses,
                "ExternalRef",
            ),
            mk_c(
                "raw/clip.md",
                "external_topic",
                RelationPredicate::Uses,
                "AnotherRef",
            ),
        ];
        store.upsert_document_bundle(&untrusted_doc).unwrap();

        let syn_edges = store.compute_entity_synonymy_edges(0.85).unwrap();
        assert!(
            syn_edges.is_empty(),
            "expected zero synonymy edges from private/proposed/untrusted docs or versioned EmbeddingGemma2, got: {syn_edges:?}"
        );
    }
}
