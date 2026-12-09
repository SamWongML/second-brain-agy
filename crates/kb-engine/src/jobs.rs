//! Universal `job_id` registry for bulk `reindex` / `compact` operations.
//!
//! Pollable via `kb_admin(action="status", job_id=...)` and optionally exposed via the
//! MCP `2026-07-28` `io.modelcontextprotocol/tasks` (`SEP-2663`) extension (`tasks/get`, `tasks/cancel`).

use chrono::{DateTime, Utc};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Working,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub kind: String,
    pub state: JobState,
    pub message: String,
    pub progress_pct: u8,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
}

struct JobEntry {
    record: JobRecord,
    cancel: CancellationToken,
}

pub struct JobManager {
    jobs: DashMap<String, JobEntry>,
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl JobManager {
    pub fn new() -> Self {
        Self {
            jobs: DashMap::new(),
        }
    }

    pub fn create(&self, kind: &str, initial_message: &str) -> (String, CancellationToken) {
        let id = format!("job_{}", Uuid::new_v4().simple());
        let now = Utc::now();
        let cancel = CancellationToken::new();
        let rec = JobRecord {
            job_id: id.clone(),
            kind: kind.to_string(),
            state: JobState::Working,
            message: initial_message.to_string(),
            progress_pct: 0,
            created_at: now,
            updated_at: now,
            result: None,
        };
        self.jobs.insert(
            id.clone(),
            JobEntry {
                record: rec,
                cancel: cancel.clone(),
            },
        );
        (id, cancel)
    }

    pub fn update_progress(&self, job_id: &str, pct: u8, message: &str) {
        if let Some(mut entry) = self.jobs.get_mut(job_id) {
            if entry.record.state == JobState::Cancelled {
                return;
            }
            entry.record.progress_pct = pct.min(100);
            entry.record.message = message.to_string();
            entry.record.updated_at = Utc::now();
        }
    }

    pub fn complete(&self, job_id: &str, message: &str, result: serde_json::Value) {
        if let Some(mut entry) = self.jobs.get_mut(job_id) {
            if entry.record.state == JobState::Cancelled {
                return;
            }
            entry.record.state = JobState::Completed;
            entry.record.progress_pct = 100;
            entry.record.message = message.to_string();
            entry.record.result = Some(result);
            entry.record.updated_at = Utc::now();
        }
    }

    pub fn fail(&self, job_id: &str, error: &str) {
        if let Some(mut entry) = self.jobs.get_mut(job_id) {
            if entry.record.state == JobState::Cancelled {
                return;
            }
            entry.record.state = JobState::Failed;
            entry.record.message = error.to_string();
            entry.record.updated_at = Utc::now();
        }
    }

    pub fn cancel(&self, job_id: &str) -> Option<JobRecord> {
        if let Some(mut entry) = self.jobs.get_mut(job_id) {
            entry.cancel.cancel();
            if entry.record.state == JobState::Working {
                entry.record.state = JobState::Cancelled;
                entry.record.message = "cancelled by caller".to_string();
                entry.record.updated_at = Utc::now();
            }
            return Some(entry.record.clone());
        }
        None
    }

    pub fn get(&self, job_id: &str) -> Option<JobRecord> {
        self.jobs.get(job_id).map(|e| e.record.clone())
    }

    pub fn list_recent(&self, limit: usize) -> Vec<JobRecord> {
        let mut all: Vec<JobRecord> = self.jobs.iter().map(|e| e.record.clone()).collect();
        all.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        all.truncate(limit);
        all
    }
}
