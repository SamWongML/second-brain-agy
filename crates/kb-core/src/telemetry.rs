use std::path::Path;

use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::error::{KbError, KbResult};

/// Passive utility & query telemetry stored in gitignored `.kb/telemetry.sqlite`
/// (replaces Git-tracked MemRL trajectory dumps).
pub struct TelemetryStore {
    conn: Connection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryTelemetryEvent {
    pub query_hash: String,
    pub mode: String,
    pub tier: String,
    pub reranker: String,
    pub cloud_rtts: u8,
    pub degraded: Option<String>,
    pub hit_count: usize,
    pub latency_ms: u64,
    pub top_paths: Vec<String>,
}

impl TelemetryStore {
    pub fn open(path: &Path) -> KbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(|e| KbError::Storage(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS query_events (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts_epoch INTEGER NOT NULL,
                 query_hash TEXT NOT NULL,
                 mode TEXT NOT NULL,
                 tier TEXT NOT NULL,
                 reranker TEXT NOT NULL,
                 cloud_rtts INTEGER NOT NULL,
                 degraded TEXT,
                 hit_count INTEGER NOT NULL,
                 latency_ms INTEGER NOT NULL,
                 top_paths_json TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS calibration_samples (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts_epoch INTEGER NOT NULL,
                 local_raw REAL NOT NULL,
                 cloud_score REAL NOT NULL
             );",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(Self { conn })
    }

    pub fn log_query(&self, ev: &QueryTelemetryEvent) -> KbResult<()> {
        let now = Utc::now().timestamp();
        let top_json = serde_json::to_string(&ev.top_paths).unwrap_or_else(|_| "[]".to_string());
        self.conn
            .execute(
                "INSERT INTO query_events (ts_epoch, query_hash, mode, tier, reranker, cloud_rtts, degraded, hit_count, latency_ms, top_paths_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    now,
                    ev.query_hash,
                    ev.mode,
                    ev.tier,
                    ev.reranker,
                    ev.cloud_rtts as i64,
                    ev.degraded,
                    ev.hit_count as i64,
                    ev.latency_ms as i64,
                    top_json
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn record_calibration_sample(&self, local_raw: f32, cloud_score: f32) -> KbResult<()> {
        let now = Utc::now().timestamp();
        self.conn
            .execute(
                "INSERT INTO calibration_samples (ts_epoch, local_raw, cloud_score) VALUES (?1, ?2, ?3)",
                params![now, local_raw as f64, cloud_score as f64],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn load_calibration_samples(&self, limit: usize) -> KbResult<Vec<(f32, f32)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT local_raw, cloud_score FROM calibration_samples ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], |row| {
                Ok((row.get::<_, f64>(0)? as f32, row.get::<_, f64>(1)? as f32))
            })
            .map_err(|e| KbError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| KbError::Storage(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn total_queries(&self) -> KbResult<u64> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM query_events", [], |r| r.get(0))
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(n.max(0) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn telemetry_store_sets_sqlite_busy_timeout_to_5000ms() {
        let dir = TempDir::new().unwrap();
        let store = TelemetryStore::open(&dir.path().join("telemetry.sqlite")).unwrap();
        let busy_timeout: i64 = store
            .conn
            .query_row("PRAGMA busy_timeout;", [], |row| row.get(0))
            .unwrap();
        assert_eq!(busy_timeout, 5000);
    }
}
