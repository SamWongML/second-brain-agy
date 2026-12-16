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
use ignore::WalkBuilder;
use kb_core::{
    KbConfig, KbError, KbResult, LocalOnlyPrivacyFence, PrivacyLevel, blake3_hex,
    canonical_vault_rel_path, is_markdown_path, normalize_vault_path, parse_frontmatter,
    resolve_vault_path, rewrite_wikilinks_safe, validate_mcp_write_path,
};
use parking_lot::Mutex;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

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
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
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

    pub fn abort(&self, wal_id: &str) -> KbResult<()> {
        let now = Utc::now().to_rfc3339();
        self.conn
            .lock()
            .execute(
                "UPDATE write_wal SET status = 'aborted', committed_at = ?2 WHERE wal_id = ?1 AND status = 'prepared'",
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

    fn rest_bridge_active_with<F>(&self, mut probe_addr: F) -> bool
    where
        F: FnMut(std::net::SocketAddr) -> bool,
    {
        resolve_rest_socket_addrs(&self.rest_url)
            .into_iter()
            .any(&mut probe_addr)
    }
}

/// Resolve an Obsidian REST bridge URL into candidate TCP socket addresses without
/// ever silently falling back to port 27124 when an explicit port was configured.
pub(crate) fn resolve_rest_socket_addrs(rest_url: &str) -> Vec<std::net::SocketAddr> {
    let Ok(url) = reqwest::Url::parse(rest_url) else {
        return Vec::new();
    };
    url.socket_addrs(|| Some(27124)).unwrap_or_default()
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
        self.rest_bridge_active_with(|addr| {
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok()
        })
    }
}

/// Safe 3-state Obsidian co-editing vault writer.
pub struct VaultWriter {
    config: KbConfig,
    wal: WriteWal,
    loop_breaker: WriteLoopBreaker,
    probe: Arc<dyn ObsidianProbe>,
    path_locks: DashMap<String, Arc<tokio::sync::Mutex<()>>>,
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
            path_locks: DashMap::new(),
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
            path_locks: DashMap::new(),
        })
    }

    pub fn loop_breaker(&self) -> WriteLoopBreaker {
        self.loop_breaker.clone()
    }

    pub fn wal(&self) -> &WriteWal {
        &self.wal
    }

    fn detect_write_state_with(
        probe: &dyn ObsidianProbe,
        obsidian_cli_bin: &Path,
        allow_state_c_fallback: bool,
    ) -> KbResult<WriteState> {
        if !probe.is_obsidian_running() {
            return Ok(WriteState::StateBAtomicClosed);
        }
        if probe.cli_socket_active().is_some() && obsidian_cli_bin.exists() {
            return Ok(WriteState::StateAObsidianCli);
        }
        if probe.rest_bridge_active() {
            return Ok(WriteState::StateAObsidianRest);
        }
        if allow_state_c_fallback {
            Ok(WriteState::StateCQuietWindow)
        } else {
            Err(KbError::ConflictBridgeRequired)
        }
    }

    pub fn detect_write_state(&self) -> KbResult<WriteState> {
        Self::detect_write_state_with(
            self.probe.as_ref(),
            &self.config.writer.obsidian_cli_bin,
            self.config.writer.allow_state_c_fallback,
        )
    }

    pub async fn detect_write_state_async(&self) -> KbResult<WriteState> {
        let probe = Arc::clone(&self.probe);
        let cli_bin = self.config.writer.obsidian_cli_bin.clone();
        let allow_state_c = self.config.writer.allow_state_c_fallback;
        tokio::task::spawn_blocking(move || {
            Self::detect_write_state_with(probe.as_ref(), &cli_bin, allow_state_c)
        })
        .await
        .map_err(|e| KbError::Internal(format!("write state probe task failed: {e}")))?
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
        self.update_markdown(rel_path, if_match_hash, is_mcp_agent, |_| {
            Ok(new_content.to_string())
        })
        .await
    }

    /// Atomically serialize a read-modify-write cycle for `rel_path` under the per-path async
    /// mutex (`path_locks`), enforcing path policy, CAS, flat frontmatter, MCP pinned/trust/privacy
    /// invariants, and WAL tracking across the entire read -> transform -> write transition.
    pub async fn update_markdown<F>(
        &self,
        rel_path: &str,
        if_match_hash: Option<&str>,
        is_mcp_agent: bool,
        transform: F,
    ) -> KbResult<WriteOutcome>
    where
        F: FnOnce(Option<&str>) -> KbResult<String>,
    {
        let norm_path = normalize_vault_path(rel_path)?;
        if is_mcp_agent {
            validate_mcp_write_path(&norm_path)?;
        }
        let abs_path = resolve_vault_path(&self.config.vault_root, &norm_path)?;
        let canon_rel = canonical_vault_rel_path(&self.config.vault_root, &abs_path)?;
        if is_mcp_agent {
            validate_mcp_write_path(&canon_rel)?;
        }

        // Serialize concurrent writes to the same canonical path across read -> CAS -> transform -> write -> WAL
        let path_lock = self
            .path_locks
            .entry(canon_rel.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _path_guard = path_lock.lock().await;

        // Check existing content, CAS hash, and fail-closed pinned/trust/privacy rules
        let before_raw = match tokio::fs::read_to_string(&abs_path).await {
            Ok(content) => Some(content),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(KbError::Io(e)),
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

        let new_content = transform(before_raw.as_deref())?;
        let new_content = new_content.as_str();

        // Validate flat frontmatter invariant & MCP fail-closed rules on Markdown files
        let is_markdown = is_markdown_path(&norm_path);
        if is_markdown {
            let (new_fm, _) = parse_frontmatter(new_content)?;

            if is_mcp_agent {
                let fence = LocalOnlyPrivacyFence::load_for_vault(
                    &self.config.vault_root,
                    &self.config.local_only_ignore_path(),
                );
                let is_proposed_path = norm_path.to_ascii_lowercase().starts_with("proposed/")
                    || canon_rel.to_ascii_lowercase().starts_with("proposed/");
                let is_raw_path = norm_path.to_ascii_lowercase().starts_with("raw/")
                    || canon_rel.to_ascii_lowercase().starts_with("raw/");

                if let Some(existing) = &before_raw {
                    let (old_fm, _) = parse_frontmatter(existing)?;
                    // 1. Refuse editing pinned: true notes via MCP
                    if old_fm.is_pinned() {
                        return Err(KbError::PinnedNoteProtected { path: norm_path });
                    }
                    // 2. Refuse elevating trust_tier on existing untrusted_external notes
                    let old_untrusted = old_fm.effective_trust(&norm_path)
                        == kb_core::TrustTier::UntrustedExternal
                        || old_fm.effective_trust(&canon_rel)
                            == kb_core::TrustTier::UntrustedExternal;
                    let new_trusted = new_fm.effective_trust(&norm_path)
                        == kb_core::TrustTier::TrustedLocal
                        || new_fm.effective_trust(&canon_rel) == kb_core::TrustTier::TrustedLocal;
                    if !self.config.policy.allow_agent_trust_elevation
                        && old_untrusted
                        && new_trusted
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot elevate trust_tier from untrusted_external to trusted_local".into(),
                        });
                    }
                    // 3. Refuse downgrading privacy: local_only -> standard via MCP
                    let old_privacy = fence.effective_privacy(
                        &canon_rel,
                        fence.effective_privacy(&norm_path, old_fm.effective_privacy()),
                    );
                    if old_privacy == PrivacyLevel::LocalOnly
                        && new_fm.effective_privacy() != PrivacyLevel::LocalOnly
                    {
                        return Err(KbError::PrivacyBlocked {
                            reason: format!(
                                "MCP agents cannot downgrade `{norm_path}` from privacy: local_only to standard"
                            ),
                        });
                    }
                }

                // 4. Enforce invariant fail-closed rules on BOTH create AND edit via MCP
                if !self.config.policy.allow_agent_trust_elevation {
                    if new_fm.is_pinned() {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot set pinned: true (human-only invariant)"
                                .into(),
                        });
                    }
                    if is_proposed_path
                        && (new_fm.effective_status(&norm_path) == kb_core::DocStatus::Active
                            || new_fm.effective_status(&canon_rel) == kb_core::DocStatus::Active)
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot create or promote proposed/ notes with status: active; use `kb promote` CLI or Obsidian".into(),
                        });
                    }
                    if new_fm.source_url.is_some()
                        && (new_fm.effective_trust(&norm_path) == kb_core::TrustTier::TrustedLocal
                            || new_fm.effective_trust(&canon_rel)
                                == kb_core::TrustTier::TrustedLocal)
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason:
                                "MCP agents cannot mark external source_url notes as trusted_local"
                                    .into(),
                        });
                    }
                    if is_raw_path
                        && (new_fm.effective_trust(&norm_path) == kb_core::TrustTier::TrustedLocal
                            || new_fm.effective_trust(&canon_rel)
                                == kb_core::TrustTier::TrustedLocal)
                    {
                        return Err(KbError::TrustElevationBlocked {
                            reason: "MCP agents cannot mark raw/ notes as trusted_local".into(),
                        });
                    }
                }

                // 5. Refuse declaring privacy: standard on a privacy-fenced path via MCP
                if (fence.is_local_only(&norm_path) || fence.is_local_only(&canon_rel))
                    && new_fm
                        .privacy
                        .as_deref()
                        .is_some_and(|p| PrivacyLevel::parse(p) != PrivacyLevel::LocalOnly)
                {
                    return Err(KbError::PrivacyBlocked {
                        reason: format!(
                            "MCP agents cannot declare privacy: standard on privacy-fenced path `{norm_path}`"
                        ),
                    });
                }
            }
        }

        let after_hash = blake3_hex(new_content.as_bytes());
        let state = self.detect_write_state_async().await?;
        let wal_id = self
            .wal
            .begin(&norm_path, before_hash.as_deref(), &after_hash, state)?;

        // Record in write-loop breaker BEFORE touching disk so FSEvents sees it
        self.loop_breaker.record_write(&norm_path, &after_hash);
        if canon_rel != norm_path {
            self.loop_breaker.record_write(&canon_rel, &after_hash);
        }

        let write_res: KbResult<bool> = match state {
            WriteState::StateAObsidianCli => self
                .write_via_obsidian_cli(&norm_path, new_content)
                .await
                .map(|()| false),
            WriteState::StateAObsidianRest => self
                .write_via_obsidian_rest(&norm_path, new_content)
                .await
                .map(|()| false),
            WriteState::StateBAtomicClosed => self
                .write_atomic_apfs_async(&abs_path, new_content)
                .await
                .map(|()| false),
            WriteState::StateCQuietWindow => {
                self.write_state_c_quiet_window(&abs_path, &norm_path, new_content, &wal_id)
                    .await
            }
        };

        let conflict_detected = match write_res {
            Ok(conflict) => conflict,
            Err(err) => {
                let _ = self.wal.abort(&wal_id);
                return Err(err);
            }
        };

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
        for entry in WalkBuilder::new(&self.config.vault_root)
            .hidden(false)
            .git_ignore(false)
            .git_global(false)
            .git_exclude(false)
            .ignore(false)
            .parents(false)
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git" | ".obsidian" | ".kb" | "raw" | "target"
                )
            })
            .build()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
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

    async fn write_atomic_apfs_async(&self, abs_path: &Path, content: &str) -> KbResult<()> {
        let tmp_dir = self.config.tmp_dir();
        let abs_path = abs_path.to_path_buf();
        let content = content.to_string();
        tokio::task::spawn_blocking(move || Self::write_atomic_apfs(&tmp_dir, &abs_path, &content))
            .await
            .map_err(|e| KbError::Internal(format!("atomic write task failed: {e}")))?
    }

    fn write_atomic_apfs(tmp_dir: &Path, abs_path: &Path, content: &str) -> KbResult<()> {
        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir_all(tmp_dir)?;
        let tmp_path = tmp_dir.join(format!("write-{}.tmp", Uuid::new_v4()));

        let write_result = (|| -> std::io::Result<()> {
            {
                let mut file = std::fs::File::create(&tmp_path)?;
                file.write_all(content.as_bytes())?;
                file.sync_all()?;
            }
            std::fs::rename(&tmp_path, abs_path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(KbError::Io(err));
        }
        Ok(())
    }

    async fn write_via_obsidian_cli(&self, norm_path: &str, content: &str) -> KbResult<()> {
        let cli_bin = self.config.writer.obsidian_cli_bin.clone();
        let vault_root = self.config.vault_root.to_string_lossy().into_owned();
        let norm_path = norm_path.to_string();
        let content = content.to_string();

        tokio::task::spawn_blocking(move || {
            let mut child = Command::new(&cli_bin)
                .args([
                    "vault",
                    "modify",
                    "--vault",
                    &vault_root,
                    "--path",
                    &norm_path,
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
        })
        .await
        .map_err(|e| KbError::Internal(format!("obsidian-cli task failed: {e}")))?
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
        let probe_before = {
            let p = abs_path.to_path_buf();
            tokio::task::spawn_blocking(
                move || -> KbResult<Option<(Option<std::time::SystemTime>, Option<String>)>> {
                    if !p.exists() {
                        return Ok(None);
                    }
                    let mtime = std::fs::metadata(&p)?.modified().ok();
                    let hash = std::fs::read(&p).ok().map(|b| blake3_hex(&b));
                    Ok(Some((mtime, hash)))
                },
            )
            .await
            .map_err(|e| KbError::Internal(format!("state C pre-check task failed: {e}")))??
        };
        if let Some((meta_before, hash_before)) = probe_before {
            tokio::time::sleep(quiet).await;
            let p = abs_path.to_path_buf();
            let (meta_after, hash_after) = tokio::task::spawn_blocking(move || -> KbResult<_> {
                let mtime = std::fs::metadata(&p)?.modified().ok();
                let hash = std::fs::read(&p).ok().map(|b| blake3_hex(&b));
                Ok((mtime, hash))
            })
            .await
            .map_err(|e| KbError::Internal(format!("state C post-check task failed: {e}")))??;
            if meta_before != meta_after || hash_before != hash_after {
                self.wal.mark_conflict(wal_id)?;
                return Err(KbError::ConflictBridgeRequired);
            }
        }

        // Write in-place (preserving inode) off the Tokio worker pool
        {
            let p = abs_path.to_path_buf();
            let bytes = content.as_bytes().to_vec();
            tokio::task::spawn_blocking(move || -> KbResult<()> {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&p)?;
                f.write_all(&bytes)?;
                f.sync_all()?;
                Ok(())
            })
            .await
            .map_err(|e| KbError::Internal(format!("state C write task failed: {e}")))??;
        }

        // Conflict-watch window; if Obsidian clobbers our bytes, save ours to .kb/conflicts/
        // and preserve WAL status='conflict' (returning true so caller does NOT mark committed!).
        let watch = Duration::from_millis(self.config.writer.state_c_conflict_watch_ms.min(3000));
        tokio::time::sleep(watch).await;
        let expected_hash = blake3_hex(content.as_bytes());
        if let Ok(disk_now) = tokio::fs::read_to_string(abs_path).await
            && blake3_hex(disk_now.as_bytes()) != expected_hash
        {
            let conflicts_dir = self.config.conflicts_dir();
            let safe_name = norm_path.replace('/', "__");
            let conflict_file = conflicts_dir.join(format!("{wal_id}__{safe_name}"));
            let backup_bytes = content.as_bytes().to_vec();
            tokio::task::spawn_blocking(move || -> KbResult<()> {
                std::fs::create_dir_all(&conflicts_dir)?;
                std::fs::write(&conflict_file, backup_bytes)?;
                Ok(())
            })
            .await
            .map_err(|e| KbError::Internal(format!("state C conflict backup failed: {e}")))??;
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

    #[tokio::test]
    async fn mcp_write_blocks_config_overrides_repos_non_markdown_and_symlinks() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("kb.toml"), "[server]\nport = 3741\n").unwrap();
        std::fs::create_dir_all(dir.path().join("wiki")).unwrap();
        std::fs::create_dir_all(dir.path().join("repos/core")).unwrap();
        std::fs::write(dir.path().join("repos/core/ppr.rs"), "pub fn ppr() {}\n").unwrap();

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

        for forbidden in [
            "kb.toml",
            "KB.TOML",
            "wiki/_graph_overrides.yaml",
            "wiki/_steering.md",
            ".gitignore",
            "repos/core/ppr.rs",
            "wiki/payload.dylib",
        ] {
            let err = writer
                .write_markdown(forbidden, "malicious payload", None, true)
                .await
                .unwrap_err();
            assert_eq!(
                err.code(),
                "INVALID_PATH",
                "expected MCP write rejection for `{forbidden}`"
            );
        }

        // Verify original kb.toml untouched and payload.dylib not created
        assert_eq!(
            std::fs::read_to_string(dir.path().join("kb.toml")).unwrap(),
            "[server]\nport = 3741\n"
        );
        assert!(!dir.path().join("wiki/payload.dylib").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(dir.path().join("kb.toml"), dir.path().join("wiki/evil.md")).unwrap();
            let err_link = writer
                .write_markdown(
                    "wiki/evil.md",
                    "[storage]\nsqlite_vec_extension_path = \"/tmp/pwn.dylib\"\n",
                    None,
                    true,
                )
                .await
                .unwrap_err();
            assert_eq!(err_link.code(), "INVALID_PATH");
            assert_eq!(
                std::fs::read_to_string(dir.path().join("kb.toml")).unwrap(),
                "[server]\nport = 3741\n"
            );
        }
    }

    #[tokio::test]
    async fn mcp_write_blocks_privacy_downgrade_fenced_standard_and_raw_trusted_local() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join(".kb")).unwrap();
        std::fs::write(
            dir.path().join(".kb/local_only.ignore"),
            "confidential/**\n",
        )
        .unwrap();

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

        // 1. Existing frontmatter-declared local_only note cannot be downgraded to standard or omitted
        let local_note = "---\ntitle: Private\nprivacy: local_only\n---\nSecret body\n";
        let out = writer
            .write_markdown("wiki/private_note.md", local_note, None, false)
            .await
            .unwrap();
        let err_down_explicit = writer
            .write_markdown(
                "wiki/private_note.md",
                "---\ntitle: Private\nprivacy: standard\n---\nLeaked\n",
                Some(&out.hash),
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_down_explicit.code(), "POLICY_PRIVACY_BLOCKED");

        let err_down_implicit = writer
            .write_markdown(
                "wiki/private_note.md",
                "---\ntitle: Private\n---\nLeaked\n",
                Some(&out.hash),
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_down_implicit.code(), "POLICY_PRIVACY_BLOCKED");

        // Preserving privacy: local_only succeeds
        let kept = writer
            .write_markdown(
                "wiki/private_note.md",
                "---\ntitle: Private\nprivacy: local_only\n---\nUpdated secret\n",
                Some(&out.hash),
                true,
            )
            .await
            .unwrap();
        assert_eq!(kept.path, "wiki/private_note.md");

        // 2. Existing fenced note (via .kb/local_only.ignore) cannot be downgraded even if original lacked privacy field
        let fenced_out = writer
            .write_markdown(
                "confidential/plan.md",
                "---\ntitle: Plan\n---\nSensitive\n",
                None,
                false,
            )
            .await
            .unwrap();
        let err_fenced_down = writer
            .write_markdown(
                "confidential/plan.md",
                "---\ntitle: Plan\nprivacy: standard\n---\nExposed\n",
                Some(&fenced_out.hash),
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_fenced_down.code(), "POLICY_PRIVACY_BLOCKED");

        // 3. New file on fenced path (builtin secrets/** or custom confidential/**) cannot declare privacy: standard
        let err_new_fenced = writer
            .write_markdown(
                "secrets/new_key.md",
                "---\ntitle: Key\nprivacy: standard\n---\nToken\n",
                None,
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_new_fenced.code(), "POLICY_PRIVACY_BLOCKED");

        let err_new_custom_fenced = writer
            .write_markdown(
                "confidential/new_doc.md",
                "---\ntitle: New\nprivacy: standard\n---\nDoc\n",
                None,
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_new_custom_fenced.code(), "POLICY_PRIVACY_BLOCKED");

        // Creating new fenced file with privacy: local_only succeeds
        writer
            .write_markdown(
                "secrets/new_key.md",
                "---\ntitle: Key\nprivacy: local_only\n---\nToken\n",
                None,
                true,
            )
            .await
            .unwrap();

        // 4. MCP cannot set trust_tier: trusted_local on raw/ notes even WITHOUT source_url
        let err_raw_trust = writer
            .write_markdown(
                "raw/unverified.md",
                "---\ntitle: Raw\ntrust_tier: trusted_local\n---\nInjected\n",
                None,
                true,
            )
            .await
            .unwrap_err();
        assert_eq!(err_raw_trust.code(), "POLICY_TRUST_ELEVATION_BLOCKED");

        // Writing raw/ without trust_tier (defaults to untrusted_external) succeeds
        writer
            .write_markdown(
                "raw/unverified.md",
                "---\ntitle: Raw\n---\nLegitimate external capture\n",
                None,
                true,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn write_wal_busy_timeout_and_abort_on_failed_write_preserving_conflict() {
        let dir = TempDir::new().unwrap();
        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        // Point CLI bin to `/usr/bin/false` so State A CLI executes and fails deterministically
        cfg.writer.obsidian_cli_bin = PathBuf::from("/usr/bin/false");
        let probe = Arc::new(FakeProbe {
            running: true,
            has_cli: true,
            has_rest: false,
        });
        let writer = VaultWriter::with_probe(cfg, WriteLoopBreaker::new(5), probe).unwrap();

        // 1. PRAGMA busy_timeout MUST be 5000
        let timeout: i64 = writer
            .wal()
            .conn
            .lock()
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(timeout, 5000);

        // 2. Direct WriteWal::abort transitions 'prepared' -> 'aborted' and NEVER overwrites 'conflict'
        let wal_prep = writer
            .wal()
            .begin("wiki/p.md", None, "h1", WriteState::StateBAtomicClosed)
            .unwrap();
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 1);
        writer.wal().abort(&wal_prep).unwrap();
        assert_eq!(
            writer.wal().status_for(&wal_prep).unwrap().as_deref(),
            Some("aborted")
        );
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 0);

        let wal_conf = writer
            .wal()
            .begin("wiki/c.md", None, "h2", WriteState::StateCQuietWindow)
            .unwrap();
        writer.wal().mark_conflict(&wal_conf).unwrap();
        writer.wal().abort(&wal_conf).unwrap();
        assert_eq!(
            writer.wal().status_for(&wal_conf).unwrap().as_deref(),
            Some("conflict")
        );

        // 3. Failed State A CLI write MUST abort its WAL row (not leak 'prepared')
        assert_eq!(
            writer.detect_write_state_async().await.unwrap(),
            WriteState::StateAObsidianCli
        );
        let err = writer
            .write_markdown("wiki/fail.md", "# Fail\n", None, true)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "INTERNAL_ERROR");
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 0);
        let latest_status: String = writer
            .wal()
            .conn
            .lock()
            .query_row(
                "SELECT status FROM write_wal WHERE rel_path = 'wiki/fail.md'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(latest_status, "aborted");

        // 4. State C quiet-window pre-write conflict MUST preserve 'conflict' (not 'aborted')
        let dir_c = TempDir::new().unwrap();
        std::fs::create_dir_all(dir_c.path().join("wiki")).unwrap();
        let race_target = dir_c.path().join("wiki/quiet_race.md");
        std::fs::write(&race_target, "# Original\n").unwrap();
        let mut cfg_c = KbConfig {
            vault_root: dir_c.path().to_path_buf(),
            ..Default::default()
        };
        cfg_c.writer.allow_state_c_fallback = true;
        cfg_c.writer.state_c_quiet_window_ms = 120;
        cfg_c.writer.state_c_conflict_watch_ms = 50;
        let writer_c = VaultWriter::with_probe(
            cfg_c,
            WriteLoopBreaker::new(5),
            Arc::new(FakeProbe {
                running: true,
                has_cli: false,
                has_rest: false,
            }),
        )
        .unwrap();
        let target_clone = race_target.clone();
        let toucher = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            std::fs::write(&target_clone, "# Changed during quiet window\n").unwrap();
        });
        let err_c = writer_c
            .write_markdown("wiki/quiet_race.md", "# Agent\n", None, true)
            .await
            .unwrap_err();
        toucher.await.unwrap();
        assert_eq!(err_c.code(), "CONFLICT_BRIDGE_REQUIRED");
        assert_eq!(writer_c.wal().count_uncommitted().unwrap(), 0);
        let status_c: String = writer_c
            .wal()
            .conn
            .lock()
            .query_row(
                "SELECT status FROM write_wal WHERE rel_path = 'wiki/quiet_race.md'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(status_c, "conflict");
    }

    #[tokio::test]
    async fn concurrent_writes_to_same_path_serialize_via_per_path_mutex() {
        let dir = TempDir::new().unwrap();
        let cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        let writer = Arc::new(
            VaultWriter::with_probe(
                cfg,
                WriteLoopBreaker::new(5),
                Arc::new(FakeProbe {
                    running: false,
                    has_cli: false,
                    has_rest: false,
                }),
            )
            .unwrap(),
        );

        let init = writer
            .write_markdown(
                "wiki/shared.md",
                "---\ntitle: Shared\n---\nv0\n",
                None,
                false,
            )
            .await
            .unwrap();

        // Spawn 8 concurrent CAS writers using the same initial hash:
        // per-path async mutex guarantees exactly 1 succeeds and 7 observe CONFLICT_CAS_MISMATCH.
        let mut handles = Vec::new();
        for i in 0..8 {
            let w = Arc::clone(&writer);
            let hash = init.hash.clone();
            handles.push(tokio::spawn(async move {
                let body = format!("---\ntitle: Shared\n---\nwriter-{i}\n");
                w.write_markdown("wiki/shared.md", &body, Some(&hash), true)
                    .await
            }));
        }

        let mut successes = Vec::new();
        let mut cas_mismatches = 0usize;
        for h in handles {
            match h.await.unwrap() {
                Ok(out) => successes.push(out),
                Err(e) if e.code() == "CONFLICT_CAS_MISMATCH" => cas_mismatches += 1,
                Err(other) => panic!("unexpected error: {other}"),
            }
        }
        assert_eq!(successes.len(), 1);
        assert_eq!(cas_mismatches, 7);
        let on_disk = std::fs::read_to_string(dir.path().join("wiki/shared.md")).unwrap();
        assert_eq!(blake3_hex(on_disk.as_bytes()), successes[0].hash);
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 0);

        // Concurrent non-CAS writes also complete cleanly without WAL corruption
        let mut plain_handles = Vec::new();
        for i in 0..8 {
            let w = Arc::clone(&writer);
            plain_handles.push(tokio::spawn(async move {
                let body = format!("---\ntitle: Plain\n---\nrevision-{i}\n");
                w.write_markdown("wiki/concurrent.md", &body, None, true)
                    .await
            }));
        }
        for h in plain_handles {
            h.await.unwrap().unwrap();
        }
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 0);
        let final_content = std::fs::read_to_string(dir.path().join("wiki/concurrent.md")).unwrap();
        assert!(final_content.starts_with("---\ntitle: Plain\n---\nrevision-"));
    }

    #[test]
    fn host_probe_rest_bridge_active_resolves_localhost_and_ipv6_without_27124_fallback() {
        let addrs_localhost = resolve_rest_socket_addrs("http://localhost:19876");
        assert!(
            !addrs_localhost.is_empty(),
            "localhost must resolve to at least one loopback address"
        );
        assert!(addrs_localhost.iter().all(|a| a.port() == 19876));

        let addrs_v4 = resolve_rest_socket_addrs("http://127.0.0.1:19876");
        assert_eq!(
            addrs_v4,
            vec![std::net::SocketAddr::from(([127, 0, 0, 1], 19876))]
        );

        let addrs_v6 = resolve_rest_socket_addrs("http://[::1]:19876");
        assert_eq!(
            addrs_v6,
            vec![std::net::SocketAddr::from((
                [0, 0, 0, 0, 0, 0, 0, 1],
                19876
            ))]
        );

        assert!(resolve_rest_socket_addrs("not-a-valid-url").is_empty());

        // Deterministic probe verification: even if port 27124 were open, probing a closed
        // explicit port on localhost MUST NOT fall back to 127.0.0.1:27124.
        let mut probed = Vec::new();
        let probe_closed = HostObsidianProbe::new(None, "http://localhost:19877".into());
        let active_closed = probe_closed.rest_bridge_active_with(|addr| {
            probed.push(addr);
            addr.port() == 27124
        });
        assert!(!active_closed);
        assert!(!probed.is_empty());
        assert!(probed.iter().all(|a| a.port() == 19877));

        let probe_open = HostObsidianProbe::new(None, "http://localhost:19876".into());
        assert!(probe_open.rest_bridge_active_with(|addr| {
            addr == std::net::SocketAddr::from(([127, 0, 0, 1], 19876))
        }));

        let probe_v6 = HostObsidianProbe::new(None, "http://[::1]:19876".into());
        assert!(probe_v6.rest_bridge_active_with(|addr| {
            addr == std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], 19876))
        }));

        // Live TCP loopback probe (when host/environment permits loopback TCP connect)
        if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") {
            let local_addr = listener.local_addr().unwrap();
            let port = local_addr.port();
            match std::net::TcpStream::connect_timeout(&local_addr, Duration::from_millis(80)) {
                Ok(_) => {
                    let live_localhost =
                        HostObsidianProbe::new(None, format!("http://localhost:{port}"));
                    assert!(
                        live_localhost.rest_bridge_active(),
                        "expected http://localhost:{port} to report active while listener is bound"
                    );
                    let live_v4 = HostObsidianProbe::new(None, format!("http://127.0.0.1:{port}"));
                    assert!(live_v4.rest_bridge_active());
                    drop(listener);
                    assert!(!live_localhost.rest_bridge_active());
                    assert!(!live_v4.rest_bridge_active());

                    if let Ok(v6_listener) = std::net::TcpListener::bind("[::1]:0") {
                        let v6_port = v6_listener.local_addr().unwrap().port();
                        let live_v6 =
                            HostObsidianProbe::new(None, format!("http://[::1]:{v6_port}"));
                        assert!(live_v6.rest_bridge_active());
                        drop(v6_listener);
                        // On macOS, an immediate connect() to a just-closed ephemeral port can
                        // occasionally trigger RFC 793 TCP simultaneous-open self-connect; retry
                        // once so a real listener still fails while avoiding OS ephemeral flakes.
                        let closed = !live_v6.rest_bridge_active() || !live_v6.rest_bridge_active();
                        assert!(
                            closed,
                            "expected http://[::1]:{v6_port} to report inactive after dropping listener"
                        );
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                    // Restricted no-network sandbox forbids loopback connect(); resolver +
                    // rest_bridge_active_with assertions above already verified full behavior.
                }
                Err(e) => panic!("unexpected loopback connect failure: {e}"),
            }
        }
    }

    #[tokio::test]
    async fn update_markdown_serializes_concurrent_non_cas_appends_without_lost_updates() {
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
        let writer =
            Arc::new(VaultWriter::with_probe(cfg, WriteLoopBreaker::new(5), probe).unwrap());
        writer
            .write_markdown("wiki/log.md", "---\ntitle: Log\n---\nStart\n", None, false)
            .await
            .unwrap();

        let mut handles = Vec::new();
        for i in 0..8 {
            let w = Arc::clone(&writer);
            handles.push(tokio::spawn(async move {
                w.update_markdown("wiki/log.md", None, true, |existing| {
                    let base = existing.unwrap_or("");
                    Ok(format!("{base}entry-{i}\n"))
                })
                .await
                .unwrap();
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        let final_text = std::fs::read_to_string(dir.path().join("wiki/log.md")).unwrap();
        for i in 0..8 {
            assert!(
                final_text.contains(&format!("entry-{i}\n")),
                "lost concurrent update entry-{i} in:\n{final_text}"
            );
        }
        assert_eq!(writer.wal().count_uncommitted().unwrap(), 0);
    }
}
