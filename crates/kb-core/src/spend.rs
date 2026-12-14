use std::path::Path;

use chrono::{Datelike, Duration, Utc};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::error::{KbError, KbResult};

/// Verified pricing constants (late-2026 Google Gemini Paid Tier 1).
pub const DECISION_INPUT_USD_PER_1M: f64 = 0.10;
pub const FLASH_LITE_INPUT_USD_PER_1M: f64 = 0.25;
pub const FLASH_LITE_OUTPUT_USD_PER_1M: f64 = 1.50;
pub const FLASH_LITE_BATCH_DISCOUNT: f64 = 0.50;

/// Current spend circuit breaker status evaluated before any cloud request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpendStatus {
    pub month_key: String,
    pub month_usd: f64,
    pub burst_10m_usd: f64,
    pub month_input_tokens: u64,
    pub month_output_tokens: u64,
    pub soft_cap_usd: f64,
    pub hard_cap_usd: f64,
    pub burst_10m_cap_usd: f64,
    pub soft_brake_active: bool,
    pub hard_cutoff_active: bool,
    pub burst_guard_active: bool,
    pub billing_paused: bool,
    pub billing_paused_reason: Option<String>,
}

impl SpendStatus {
    /// True if cloud reranking calls must failover locally immediately.
    pub fn cloud_rerank_blocked(&self) -> bool {
        self.hard_cutoff_active || self.burst_guard_active || self.billing_paused
    }

    /// True if optional Phase 2b cloud gate & cloud prose extraction should be disabled.
    pub fn soft_brake_or_blocked(&self) -> bool {
        self.soft_brake_active || self.cloud_rerank_blocked()
    }
}

/// ACID SQLite spend ledger stored at `.kb/spend.sqlite`.
pub struct SpendLedger {
    conn: Connection,
    soft_cap_usd: f64,
    hard_cap_usd: f64,
    burst_10m_cap_usd: f64,
}

impl SpendLedger {
    pub fn open(
        path: &Path,
        soft_cap_usd: f64,
        hard_cap_usd: f64,
        burst_10m_cap_usd: f64,
    ) -> KbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(|e| KbError::Storage(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS spend_events (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts_epoch INTEGER NOT NULL,
                 month_key TEXT NOT NULL,
                 model TEXT NOT NULL,
                 operation TEXT NOT NULL,
                 input_tokens INTEGER NOT NULL,
                 output_tokens INTEGER NOT NULL,
                 cost_usd REAL NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_spend_month ON spend_events(month_key);
             CREATE INDEX IF NOT EXISTS idx_spend_ts ON spend_events(ts_epoch);
             CREATE TABLE IF NOT EXISTS breaker_state (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;

        Ok(Self {
            conn,
            soft_cap_usd,
            hard_cap_usd,
            burst_10m_cap_usd,
        })
    }

    pub fn record_decision_usage(
        &self,
        model: &str,
        operation: &str,
        input_tokens: u64,
    ) -> KbResult<f64> {
        let cost = (input_tokens as f64 / 1_000_000.0) * DECISION_INPUT_USD_PER_1M;
        self.record_raw(model, operation, input_tokens, 0, cost)?;
        Ok(cost)
    }

    pub fn record_extraction_usage(
        &self,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
        is_batch: bool,
    ) -> KbResult<f64> {
        let mult = if is_batch {
            FLASH_LITE_BATCH_DISCOUNT
        } else {
            1.0
        };
        let cost = mult
            * ((input_tokens as f64 / 1_000_000.0) * FLASH_LITE_INPUT_USD_PER_1M
                + (output_tokens as f64 / 1_000_000.0) * FLASH_LITE_OUTPUT_USD_PER_1M);
        let op = if is_batch {
            "extract_batch"
        } else {
            "extract_standard"
        };
        self.record_raw(model, op, input_tokens, output_tokens, cost)?;
        Ok(cost)
    }

    pub fn record_raw(
        &self,
        model: &str,
        operation: &str,
        input_tokens: u64,
        output_tokens: u64,
        cost_usd: f64,
    ) -> KbResult<()> {
        let now = Utc::now();
        let month_key = format!("{:04}-{:02}", now.year(), now.month());
        self.conn
            .execute(
                "INSERT INTO spend_events (ts_epoch, month_key, model, operation, input_tokens, output_tokens, cost_usd)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    now.timestamp(),
                    month_key,
                    model,
                    operation,
                    input_tokens as i64,
                    output_tokens as i64,
                    cost_usd
                ],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    /// Trip the `billing_paused` breaker when Google returns HTTP 402 Payment Required.
    pub fn trip_billing_paused(&self, reason: &str) -> KbResult<()> {
        let now = Utc::now().timestamp();
        self.conn
            .execute(
                "INSERT INTO breaker_state (key, value, updated_at) VALUES ('billing_paused', ?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                params![reason, now],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn clear_billing_paused(&self) -> KbResult<()> {
        self.conn
            .execute("DELETE FROM breaker_state WHERE key = 'billing_paused'", [])
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn status(&self) -> KbResult<SpendStatus> {
        let now = Utc::now();
        let month_key = format!("{:04}-{:02}", now.year(), now.month());
        let ten_min_ago = (now - Duration::minutes(10)).timestamp();

        let (month_usd, month_in, month_out): (f64, i64, i64) = self
            .conn
            .query_row(
                "SELECT COALESCE(SUM(cost_usd), 0.0), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0)
                 FROM spend_events WHERE month_key = ?1",
                params![month_key],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let burst_10m_usd: f64 = self
            .conn
            .query_row(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM spend_events WHERE ts_epoch >= ?1",
                params![ten_min_ago],
                |row| row.get(0),
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;

        let billing_paused_reason: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM breaker_state WHERE key = 'billing_paused'",
                [],
                |row| row.get(0),
            )
            .ok();

        Ok(SpendStatus {
            month_key,
            month_usd,
            burst_10m_usd,
            month_input_tokens: month_in.max(0) as u64,
            month_output_tokens: month_out.max(0) as u64,
            soft_cap_usd: self.soft_cap_usd,
            hard_cap_usd: self.hard_cap_usd,
            burst_10m_cap_usd: self.burst_10m_cap_usd,
            soft_brake_active: month_usd >= self.soft_cap_usd,
            hard_cutoff_active: month_usd >= self.hard_cap_usd,
            burst_guard_active: burst_10m_usd >= self.burst_10m_cap_usd,
            billing_paused: billing_paused_reason.is_some(),
            billing_paused_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn enforces_soft_brake_hard_cap_burst_and_402_breaker() {
        let dir = TempDir::new().unwrap();
        let ledger = SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap();

        let s0 = ledger.status().unwrap();
        assert!(!s0.soft_brake_or_blocked());

        // Spend $2.10 in <10 minutes -> trips burst guard immediately
        ledger
            .record_raw("gemini-decision-1", "rerank", 21_000_000, 0, 2.10)
            .unwrap();
        let s1 = ledger.status().unwrap();
        assert!(s1.burst_guard_active);
        assert!(s1.cloud_rerank_blocked());

        // Spend more to exceed $8.00 soft cap and $9.50 hard cap
        ledger
            .record_raw("gemini-decision-1", "rerank", 60_000_000, 0, 6.00)
            .unwrap();
        let s2 = ledger.status().unwrap();
        assert!(s2.soft_brake_active);
        assert!(!s2.hard_cutoff_active);

        ledger
            .record_raw("gemini-decision-1", "rerank", 15_000_000, 0, 1.50)
            .unwrap();
        let s3 = ledger.status().unwrap();
        assert!(s3.hard_cutoff_active);

        // Trip and clear 402 breaker
        ledger
            .trip_billing_paused("HTTP 402 Prepay balance zero")
            .unwrap();
        assert!(ledger.status().unwrap().billing_paused);
        ledger.clear_billing_paused().unwrap();
        assert!(!ledger.status().unwrap().billing_paused);
    }

    #[test]
    fn spend_ledger_sets_sqlite_busy_timeout_to_5000ms() {
        let dir = TempDir::new().unwrap();
        let ledger = SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap();
        let busy_timeout: i64 = ledger
            .conn
            .query_row("PRAGMA busy_timeout;", [], |row| row.get(0))
            .unwrap();
        assert_eq!(busy_timeout, 5000);
    }
}
