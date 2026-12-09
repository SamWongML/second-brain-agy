//! 3-State Obsidian 1.15.1 Write Protocol (NFC-normalized + `blake3` CAS + `.kb/write_wal.sqlite`)
//!
//! - **State A** (Obsidian running + `~/.obsidian-cli.sock` or REST `127.0.0.1:27124` active):
//!   route edits/renames through Obsidian native CLI or REST bridge -> 0 inode churn, 0 dirty-buffer race.
//! - **State B** (Obsidian closed — NEVER auto-launch GUI!):
//!   temp file in `.kb/tmp/` (same APFS volume) -> `sync_all()` (`fsync`) -> atomic POSIX `rename()`,
//!   plus AST-safe vault wikilink rewrite skipping code blocks and `raw/`.
//! - **State C** (Obsidian running, bridges disabled):
//!   fail closed by default (`CONFLICT_BRIDGE_REQUIRED`); optional opt-in 2.5 s quiet-window +
//!   WAL + in-place write + 3 s conflict recovery to `.kb/conflicts/`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use dashmap::DashMap;
use kb_core::{
    KbConfig, KbError, KbResult, blake3_hex, normalize_vault_path, parse_frontmatter,
    resolve_vault_path, rewrite_wikilinks_safe,
};
use parking_lot::Mutex;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use walkdir::WalkDir;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteState {
    StateAObsidianCli,
    StateAObsidianRest,
    StateBAtomicClosed,
    StateCQuietWindow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteOutcome {
    pub path: String,
    pub hash: String,
    pub state_used: WriteState,
    pub wal_id: String,
    pub bytes_written: usize,
    #[serde(default)]
    pub conflict_detected: bool,
}

/// 5-second in-memory `(normalized_path, blake3)` write-loop breaker shared with the FSEvents watcher.
#[derive(Debug, Clone)]
pub struct WriteLoopBreaker {
    entries: Arc<DashMap<String, (String, Instant)>>,
    ttl: Duration,
}

impl WriteLoopBreaker {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            entries: Arc::new(DashMap::new()),
            ttl: Duration::from_secs(ttl_secs.max(1)),
        }
    }

    pub fn record_write(&self, rel_path: &str, hash: &str) {
        self.entries
            .insert(rel_path.to_string(), (hash.to_string(), Instant::now()));
    }

    /// Returns true if `(rel_path, current_hash)` matches a self-write within TTL.
    pub fn is_self_write(&self, rel_path: &str, current_hash: &str) -> bool {
        let now = Instant::now();
        if let Some(entry) = self.entries.get(rel_path) {
            let (ref h, ts) = *entry;
            if now.duration_since(ts) <= self.ttl && h == current_hash {
                return true;
            }
        }
        false
    }

    pub fn prune_expired(&self) {
        let now = Instant::now();
        self.entries
            .retain(|_, (_, ts)| now.duration_since(*ts) <= self.ttl);
    }
}

/// Persistent crash-recovery write-ahead log stored at `.kb/write_wal.sqlite`.
pub struct WriteWal {
    conn: Mutex<Connection>,
}

impl WriteWal {
    pub fn open(path: &Path) -> KbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(|e| KbError::Storage(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             CREATE TABLE IF NOT EXISTS write_wal (
                 wal_id TEXT PRIMARY KEY,
                 rel_path TEXT NOT NULL,
                 before_hash TEXT,
                 after_hash TEXT NOT NULL,
                 state_used TEXT NOT NULL,
                 status TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 committed_at TEXT
             );",
        )
        .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn begin(
        &self,
        rel_path: &str,
        before_hash: Option<&str>,
        after_hash: &str,
        state: WriteState,
    ) -> KbResult<String> {
        let wal_id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let state_str = serde_json::to_string(&state).unwrap_or_else(|_| "\"unknown\"".into());
        self.conn
            .lock()
            .execute(
                "INSERT INTO write_wal (wal_id, rel_path, before_hash, after_hash, state_used, status, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, 'prepared', ?6)",
                params![wal_id, rel_path, before_hash, after_hash, state_str, now],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(wal_id)
    }

    pub fn commit(&self, wal_id: &str) -> KbResult<()> {
        let now = Utc::now().to_rfc3339();
        self.conn
            .lock()
            .execute(
                "UPDATE write_wal SET status = 'committed', committed_at = ?2 WHERE wal_id = ?1",
                params![wal_id, now],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn mark_conflict(&self, wal_id: &str) -> KbResult<()> {
        let now = Utc::now().to_rfc3339();
        self.conn
            .lock()
            .execute(
                "UPDATE write_wal SET status = 'conflict', committed_at = ?2 WHERE wal_id = ?1",
                params![wal_id, now],
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn count_uncommitted(&self) -> KbResult<usize> {
        let n: i64 = self
            .conn
            .lock()
            .query_row(
                "SELECT COUNT(*) FROM write_wal WHERE status = 'prepared'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| KbError::Storage(e.to_string()))?;
        Ok(n.max(0) as usize)
    }

    pub fn status_for(&self, wal_id: &str) -> KbResult<Option<String>> {
        self.conn
            .lock()
            .query_row(
                "SELECT status FROM write_wal WHERE wal_id = ?1",
                params![wal_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| KbError::Storage(e.to_string()))
    }
}

/// Environment probe trait so tests can simulate Obsidian running/closed/bridges cleanly.
pub trait ObsidianProbe: Send + Sync {
    fn is_obsidian_running(&self) -> bool;
    fn cli_socket_active(&self) -> Option<PathBuf>;
    fn rest_bridge_active(&self) -> bool;
}

/// Default macOS Obsidian 1.15.1 runtime probe (NEVER launches Obsidian GUI).
pub struct HostObsidianProbe {
    socket_override: Option<PathBuf>,
    rest_url: String,
}

impl HostObsidianProbe {
    pub fn new(socket_override: Option<PathBuf>, rest_url: String) -> Self {
        Self {
            socket_override,
            rest_url,
        }
    }

    fn default_socket_path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".obsidian-cli.sock"))
    }
}

impl ObsidianProbe for HostObsidianProbe {
    fn is_obsidian_running(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            Command::new("pgrep")
                .args(["-x", "Obsidian"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn cli_socket_active(&self) -> Option<PathBuf> {
        let sock = self
            .socket_override
            .clone()
            .or_else(Self::default_socket_path)?;
        if sock.exists() { Some(sock) } else { None }
    }

    fn rest_bridge_active(&self) -> bool {
        let Ok(url) = reqwest::Url::parse(&self.rest_url) else {
            return false;
        };
        let host = url.host_str().unwrap_or("127.0.0.1");
        let port = url.port_or_known_default().unwrap_or(27124);
        std::net::TcpStream::connect_timeout(
            &format!("{host}:{port}")
                .parse()
                .unwrap_or_else(|_| std::net::SocketAddr::from(([127, 0, 0, 1], 27124))),
            Duration::from_millis(80),
        )
        .is_ok()
    }
}

/// Safe 3-state Obsidian co-editing vault writer.
pub struct VaultWriter {
    config: KbConfig,
    wal: WriteWal,
    loop_breaker: WriteLoopBreaker,
    probe: Arc<dyn ObsidianProbe>,
}

impl VaultWriter {
    pub fn new(config: KbConfig, loop_breaker: WriteLoopBreaker) -> KbResult<Self> {
        let wal = WriteWal::open(&config.write_wal_db_path())?;
        let probe = Arc::new(HostObsidianProbe::new(
            config.writer.obsidian_socket_path.clone(),
            config.writer.obsidian_rest_url.clone(),
        ));
        Ok(Self {
            config,
            wal,
            loop_breaker,
            probe,
        })
    }

    pub fn with_probe(
        config: KbConfig,
        loop_breaker: WriteLoopBreaker,
        probe: Arc<dyn ObsidianProbe>,
    ) -> KbResult<Self> {
        let wal = WriteWal::open(&config.write_wal_db_path())?;
        Ok(Self {
            config,
            wal,
            loop_breaker,
            probe,
        })
    }

    pub fn loop_breaker(&self) -> WriteLoopBreaker {
        self.loop_breaker.clone()
    }

    pub fn wal(&self) -> &WriteWal {
        &self.wal
    }

    pub fn detect_write_state(&self) -> KbResult<WriteState> {
        if !self.probe.is_obsidian_running() {
            return Ok(WriteState::StateBAtomicClosed);
        }
        if self.probe.cli_socket_active().is_some() && self.config.writer.obsidian_cli_bin.exists()
        {
            return Ok(WriteState::StateAObsidianCli);
        }
        if self.probe.rest_bridge_active() {
            return Ok(WriteState::StateAObsidianRest);
        }
        if self.config.writer.allow_state_c_fallback {
            Ok(WriteState::StateCQuietWindow)
        } else {
            Err(KbError::ConflictBridgeRequired)
        }
    }

    /// Write a Markdown file safely with NFC path normalization, optional `blake3` CAS check,
    /// fail-closed pinned/trust-elevation enforcement (when `is_mcp_agent = true`), and `.kb/write_wal.sqlite`.
    pub async fn write_markdown(
        &self,
        rel_path: &str,
        new_content: &str,
        if_match_hash: Option<&str>,
        is_mcp_agent: bool,
    ) -> KbResult<WriteOutcome> {
        let norm_path = normalize_vault_path(rel_path)?;
        let abs_path = resolve_vault_path(&self.config.vault_root, &norm_path)?;

        // Check existing content, CAS hash, and fail-closed pinned/trust rules
        let before_raw = if abs_path.exists() {
            Some(std::fs::read_to_string(&abs_path)?)
        } else {
            None
        };
        let before_hash = before_raw.as_deref().map(|s| blake3_hex(s.as_bytes()));

        if let Some(expected) = if_match_hash {
            let actual = before_hash.as_deref().unwrap_or("");
            if actual != expected {
                return Err(KbError::CasMismatch {
                    expected: expected.to_string(),
                    actual: actual.to_string(),
                });
            }
        }

        // Validate flat frontmatter invariant & MCP fail-closed rules on Markdown files
        let is_markdown = norm_path.ends_with(".md") || norm_path.ends_with(".markdown");
        if is_markdown {
            let (new_fm, _) = parse_frontmatter(new_content)?;

            if is_mcp_agent {
                if let Some(existing) = &before_raw {
                    let (old_fm, _) = parse_frontmatter(existing)?;
                    // 1. Refuse editing pinned: true notes via MCP
                    if old_fm.is_pinned() {
                        return Err(KbError::PinnedNoteProtected { path: norm_path });
                    }
                    // 2. Refuse elevating trust_tier on existing untrusted_external notes
                    if !self.config.policy.allow_agent_trust_elevation
                        && old_fm.effective_trust(&norm_path)
                            == kb_core::TrustTier::UntrustedExternal
                        && new_fm.effective_trust(&norm_path) == kb_core::TrustTier::TrustedLocal
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot elevate trust_tier from untrusted_external to trusted_local".into(),
                        });
                    }
                }

                // 3. Enforce invariant fail-closed rules on BOTH create AND edit via MCP
                if !self.config.policy.allow_agent_trust_elevation {
                    if new_fm.is_pinned() {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot set pinned: true (human-only invariant)"
                                .into(),
                        });
                    }
                    if norm_path.starts_with("proposed/")
                        && new_fm.effective_status(&norm_path) == kb_core::DocStatus::Active
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot create or promote proposed/ notes with status: active; use `kb promote` CLI or Obsidian".into(),
                        });
                    }
                    if new_fm.source_url.is_some()
                        && new_fm.effective_trust(&norm_path) == kb_core::TrustTier::TrustedLocal
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason:
                                "MCP agents cannot mark external source_url notes as trusted_local"
                                    .into(),
                        });
                    }
                }
            }
        }

        let after_hash = blake3_hex(new_content.as_bytes());
        let state = self.detect_write_state()?;
        let wal_id = self
            .wal
            .begin(&norm_path, before_hash.as_deref(), &after_hash, state)?;

        // Record in write-loop breaker BEFORE touching disk so FSEvents sees it
        self.loop_breaker.record_write(&norm_path, &after_hash);

        let mut conflict_detected = false;
        match state {
            WriteState::StateAObsidianCli => {
                self.write_via_obsidian_cli(&norm_path, new_content)?;
            }
            WriteState::StateAObsidianRest => {
                self.write_via_obsidian_rest(&norm_path, new_content)
                    .await?;
            }
            WriteState::StateBAtomicClosed => {
                self.write_atomic_apfs(&abs_path, new_content)?;
            }
            WriteState::StateCQuietWindow => {
                conflict_detected = self
                    .write_state_c_quiet_window(&abs_path, &norm_path, new_content, &wal_id)
                    .await?;
            }
        }

        if !conflict_detected {
            self.wal.commit(&wal_id)?;
        }
        Ok(WriteOutcome {
            path: norm_path,
            hash: after_hash,
            state_used: state,
            wal_id,
            bytes_written: new_content.len(),
            conflict_detected,
        })
    }

    /// Human-only CLI promotion: moves `proposed/<file>` into `wiki/<dest>` with `status: active`,
    /// preserving atomic write semantics and updating vault wikilinks safely.
    /// Returns `(outcome, total_wikilinks_rewritten, modified_vault_paths)`.
    pub async fn promote_proposal(
        &self,
        proposed_rel: &str,
        target_rel: &str,
    ) -> KbResult<(WriteOutcome, usize, Vec<String>)> {
        let src_norm = normalize_vault_path(proposed_rel)?;
        let dst_norm = normalize_vault_path(target_rel)?;
        if !src_norm.starts_with("proposed/") {
            return Err(KbError::BadRequest(format!(
                "source `{src_norm}` must reside under proposed/"
            )));
        }
        if !dst_norm.starts_with("wiki/") {
            return Err(KbError::BadRequest(format!(
                "promotion target `{dst_norm}` must reside under wiki/"
            )));
        }

        let src_abs = resolve_vault_path(&self.config.vault_root, &src_norm)?;
        if !src_abs.exists() {
            return Err(KbError::NotFound(src_norm));
        }
        let dst_abs = resolve_vault_path(&self.config.vault_root, &dst_norm)?;
        if dst_abs.exists() {
            return Err(KbError::BadRequest(format!(
                "promotion target `{dst_norm}` already exists; refusing to overwrite"
            )));
        }

        let raw = std::fs::read_to_string(&src_abs)?;
        let mut set = std::collections::BTreeMap::new();
        set.insert(
            "status".to_string(),
            kb_core::FlatYamlValue::String("active".to_string()),
        );
        set.insert(
            "updated".to_string(),
            kb_core::FlatYamlValue::String(Utc::now().format("%Y-%m-%d").to_string()),
        );
        let updated = kb_core::patch_frontmatter_lossless(&raw, &set, &[])?;

        let outcome = self
            .write_markdown(&dst_norm, &updated, None, false)
            .await?;
        let _ = std::fs::remove_file(&src_abs);

        // Rewrite path-qualified links (`[[proposed/foo]]` / `[[proposed/foo.md]]`) AND
        // stem links (`[[old_stem]]` -> `[[new_stem]]` when stems differ) across vault.
        let src_no_ext = src_norm.trim_end_matches(".md").to_string();
        let dst_no_ext = dst_norm.trim_end_matches(".md").to_string();
        let mut pairs: Vec<(String, String)> = vec![
            (src_norm.clone(), dst_norm.clone()),
            (src_no_ext, dst_no_ext),
        ];
        let old_stem = Path::new(&src_norm)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&src_norm);
        let new_stem = Path::new(&dst_norm)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&dst_norm);
        if old_stem != new_stem {
            pairs.push((old_stem.to_string(), new_stem.to_string()));
        }

        let (rewritten, modified_paths) = self.rewrite_vault_wikilinks_pairs(&pairs).await?;
        Ok((outcome, rewritten, modified_paths))
    }

    /// AST/fence-safe vault wikilink rewrite skipping `raw/`, `.git/`, `.obsidian/`, `.kb/`.
    pub async fn rewrite_vault_wikilinks(
        &self,
        old_target: &str,
        new_target: &str,
    ) -> KbResult<usize> {
        let pairs = vec![(old_target.to_string(), new_target.to_string())];
        let (count, _) = self.rewrite_vault_wikilinks_pairs(&pairs).await?;
        Ok(count)
    }

    async fn rewrite_vault_wikilinks_pairs(
        &self,
        pairs: &[(String, String)],
    ) -> KbResult<(usize, Vec<String>)> {
        let mut total = 0usize;
        let mut modified = Vec::new();
        for entry in WalkDir::new(&self.config.vault_root)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git" | ".obsidian" | ".kb" | "raw" | "target"
                )
            })
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.path().extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            let Ok(rel) = entry.path().strip_prefix(&self.config.vault_root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let mut current = std::fs::read_to_string(entry.path())?;
            let mut file_replacements = 0usize;
            for (old_t, new_t) in pairs {
                let (next, cnt) = rewrite_wikilinks_safe(&current, old_t, new_t);
                if cnt > 0 {
                    current = next;
                    file_replacements += cnt;
                }
            }
            if file_replacements > 0 {
                let _ = self.write_markdown(&rel_str, &current, None, false).await?;
                total += file_replacements;
                modified.push(rel_str);
            }
        }
        Ok((total, modified))
    }

    fn write_atomic_apfs(&self, abs_path: &Path, content: &str) -> KbResult<()> {
        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_dir = self.config.tmp_dir();
        std::fs::create_dir_all(&tmp_dir)?;
        let tmp_path = tmp_dir.join(format!("write-{}.tmp", Uuid::new_v4()));

        {
            let mut file = std::fs::File::create(&tmp_path)?;
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp_path, abs_path)?;
        Ok(())
    }

    fn write_via_obsidian_cli(&self, norm_path: &str, content: &str) -> KbResult<()> {
        let mut child = Command::new(&self.config.writer.obsidian_cli_bin)
            .args([
                "vault",
                "modify",
                "--vault",
                &self.config.vault_root.to_string_lossy(),
                "--path",
                norm_path,
                "--stdin",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| KbError::Internal(format!("failed to invoke obsidian-cli: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(content.as_bytes())?;
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(KbError::Internal(format!(
                "obsidian-cli modify failed: {}",
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        Ok(())
    }

    async fn write_via_obsidian_rest(&self, norm_path: &str, content: &str) -> KbResult<()> {
        let base = self.config.writer.obsidian_rest_url.trim_end_matches('/');
        let encoded_path = norm_path
            .split('/')
            .map(|seg| utf8_percent_encode(seg, NON_ALPHANUMERIC).to_string())
            .collect::<Vec<_>>()
            .join("/");
        let url = format!("{base}/vault/{encoded_path}");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .map_err(|e| KbError::Internal(e.to_string()))?;
        let mut req = client
            .put(&url)
            .header("Content-Type", "text/markdown")
            .body(content.to_string());
        if let Ok(token) = std::env::var(&self.config.writer.obsidian_rest_token_env) {
            req = req.bearer_auth(token);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| KbError::Internal(format!("obsidian REST error: {e}")))?;
        if !resp.status().is_success() {
            return Err(KbError::Internal(format!(
                "obsidian REST returned HTTP {}",
                resp.status()
            )));
        }
        Ok(())
    }

    async fn write_state_c_quiet_window(
        &self,
        abs_path: &Path,
        norm_path: &str,
        content: &str,
        wal_id: &str,
    ) -> KbResult<bool> {
        // Wait quiet window for Obsidian dirty buffer to settle (check BOTH mtime AND blake3 hash)
        let quiet = Duration::from_millis(self.config.writer.state_c_quiet_window_ms);
        if abs_path.exists() {
            let meta_before = std::fs::metadata(abs_path)?.modified().ok();
            let hash_before = std::fs::read(abs_path).ok().map(|b| blake3_hex(&b));
            tokio::time::sleep(quiet).await;
            let meta_after = std::fs::metadata(abs_path)?.modified().ok();
            let hash_after = std::fs::read(abs_path).ok().map(|b| blake3_hex(&b));
            if meta_before != meta_after || hash_before != hash_after {
                self.wal.mark_conflict(wal_id)?;
                return Err(KbError::ConflictBridgeRequired);
            }
        }

        // Write in-place (preserving inode)
        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(abs_path)?;
            f.write_all(content.as_bytes())?;
            f.sync_all()?;
        }

        // Conflict-watch window; if Obsidian clobbers our bytes, save ours to .kb/conflicts/
        // and preserve WAL status='conflict' (returning true so caller does NOT mark committed!).
        let watch = Duration::from_millis(self.config.writer.state_c_conflict_watch_ms.min(3000));
        tokio::time::sleep(watch).await;
        if let Ok(disk_now) = std::fs::read_to_string(abs_path)
            && blake3_hex(disk_now.as_bytes()) != blake3_hex(content.as_bytes())
        {
            let conflicts_dir = self.config.conflicts_dir();
            std::fs::create_dir_all(&conflicts_dir)?;
            let safe_name = norm_path.replace('/', "__");
            let conflict_file = conflicts_dir.join(format!("{wal_id}__{safe_name}"));
            std::fs::write(&conflict_file, content)?;
            self.wal.mark_conflict(wal_id)?;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    struct FakeProbe {
        running: bool,
        has_cli: bool,
        has_rest: bool,
    }

    impl ObsidianProbe for FakeProbe {
        fn is_obsidian_running(&self) -> bool {
            self.running
        }
        fn cli_socket_active(&self) -> Option<PathBuf> {
            if self.has_cli {
                Some(PathBuf::from("/tmp/fake.sock"))
            } else {
                None
            }
        }
        fn rest_bridge_active(&self) -> bool {
            self.has_rest
        }
    }

    #[tokio::test]
    async fn state_b_atomic_cas_and_fail_closed_security() {
        let dir = TempDir::new().unwrap();
        let cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        let probe = Arc::new(FakeProbe {
            running: false,
            has_cli: false,
            has_rest: false,
        });
        let writer = VaultWriter::with_probe(cfg, WriteLoopBreaker::new(5), probe).unwrap();

        let body = "---\ntitle: Note A\npinned: true\nstatus: active\n---\nHello\n";
        let out = writer
            .write_markdown("wiki/a.md", body, None, false)
            .await
            .unwrap();
        assert_eq!(out.state_used, WriteState::StateBAtomicClosed);
        assert!(writer.loop_breaker().is_self_write("wiki/a.md", &out.hash));

        // MCP agent MUST be blocked from editing pinned: true note
        let err = writer
            .write_markdown(
                "wiki/a.md",
                "---\ntitle: Hacked\n---\nBye\n",
                Some(&out.hash),
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err.code(), "POLICY_PINNED_NOTE");

        // CAS mismatch MUST be rejected
        let err_cas = writer
            .write_markdown("wiki/a.md", body, Some("deadbeef"), false)
            .await
            .unwrap_err();
        assert_eq!(err_cas.code(), "CONFLICT_CAS_MISMATCH");

        // MCP agent MUST be blocked from creating NEW proposed/ note with status: active
        let err_create_active = writer
            .write_markdown(
                "proposed/sneaky.md",
                "---\ntitle: Sneaky\nstatus: active\n---\nBypass attempt\n",
                None,
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_create_active.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        // MCP agent MUST be blocked from creating external source_url note with trust_tier: trusted_local
        let err_ext_trust = writer
            .write_markdown(
                "raw/evil.md",
                "---\ntitle: Evil\nsource_url: https://evil.example\ntrust_tier: trusted_local\n---\nInject\n",
                None,
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_ext_trust.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        // MCP agent MUST be blocked from self-promoting proposed/ to active
        let prop = "---\ntitle: Idea\nstatus: proposed\n---\nDraft\n";
        let p_out = writer
            .write_markdown("proposed/idea.md", prop, None, true)
            .await
            .unwrap();
        let err_prom = writer
            .write_markdown(
                "proposed/idea.md",
                "---\ntitle: Idea\nstatus: active\n---\nPromoted\n",
                Some(&p_out.hash),
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_prom.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        // Create a wiki note referencing [[proposed/idea]] (same stem promotion!)
        writer
            .write_markdown(
                "wiki/ref.md",
                "---\ntitle: Ref\n---\nSee [[proposed/idea]] for draft.\n",
                None,
                false,
            )
            .await
            .unwrap();

        // Human CLI promote_proposal succeeds, moves proposed/ -> wiki/, and rewrites [[proposed/idea]] -> [[wiki/idea]]
        let (prom_out, rewritten, modified) = writer
            .promote_proposal("proposed/idea.md", "wiki/idea.md")
            .await
            .unwrap();
        assert_eq!(prom_out.path, "wiki/idea.md");
        assert_eq!(rewritten, 1);
        assert_eq!(modified, vec!["wiki/ref.md".to_string()]);
        assert!(!dir.path().join("proposed/idea.md").exists());
        assert!(dir.path().join("wiki/idea.md").exists());
        let ref_after = std::fs::read_to_string(dir.path().join("wiki/ref.md")).unwrap();
        assert!(ref_after.contains("[[wiki/idea]]"));
    }

    #[tokio::test]
    async fn state_c_fails_closed_when_obsidian_running_without_bridge() {
        let dir = TempDir::new().unwrap();
        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.writer.allow_state_c_fallback = false;
        let probe = Arc::new(FakeProbe {
            running: true,
            has_cli: false,
            has_rest: false,
        });
        let writer = VaultWriter::with_probe(cfg, WriteLoopBreaker::new(5), probe).unwrap();
        let err = writer
            .write_markdown("wiki/x.md", "# Test\n", None, true)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "CONFLICT_BRIDGE_REQUIRED");
    }

    #[tokio::test]
    async fn state_c_opt_in_preserves_wal_conflict_status_when_clobbered() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("wiki")).unwrap();
        let target = dir.path().join("wiki/race.md");
        std::fs::write(&target, "# Initial\n").unwrap();

        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.writer.allow_state_c_fallback = true;
        cfg.writer.state_c_quiet_window_ms = 50;
        cfg.writer.state_c_conflict_watch_ms = 200;

        let probe = Arc::new(FakeProbe {
            running: true,
            has_cli: false,
            has_rest: false,
        });
        let writer = VaultWriter::with_probe(cfg, WriteLoopBreaker::new(5), probe).unwrap();

        // Simulate Obsidian clobbering the file during the conflict-watch window (after quiet window)
        let target_clone = target.clone();
        let clobber = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            std::fs::write(&target_clone, "# Clobbered by Obsidian\n").unwrap();
        });

        let outcome = writer
            .write_markdown("wiki/race.md", "# Agent Write\n", None, true)
            .await
            .unwrap();
        clobber.await.unwrap();

        assert_eq!(outcome.state_used, WriteState::StateCQuietWindow);
        assert!(outcome.conflict_detected);
        assert_eq!(
            writer.wal().status_for(&outcome.wal_id).unwrap().as_deref(),
            Some("conflict")
        );
        // Conflict copy must be saved under .kb/conflicts/
        let conflicts: Vec<_> = std::fs::read_dir(dir.path().join(".kb/conflicts"))
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(conflicts.len(), 1);
    }
}
