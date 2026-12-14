//! Two-tier FSEvents file watcher with burst coalescing (`75 ms` up to `2000 ms` across
//! worktree-safe `gitdir` lock detection), `.git/**`/`.obsidian/**`/`.kb/**` filtering,
//! and 5 s `(path, blake3)` write-loop suppression.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use kb_core::{KbError, KbResult, blake3_hex, normalize_vault_path, resolve_vault_path};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc;

use crate::git::is_git_operation_locked;
use crate::writer::WriteLoopBreaker;

#[derive(Debug, Clone)]
pub struct WatchBatch {
    pub changed: Vec<String>,
    pub removed: Vec<String>,
}

/// Returns true if a vault-relative path should be ignored by the watcher & indexer.
pub fn should_ignore_path(vault_root: &Path, abs_path: &Path) -> bool {
    let Ok(rel) = abs_path.strip_prefix(vault_root) else {
        return true;
    };
    for comp in rel.components() {
        let s = comp.as_os_str().to_string_lossy();
        if matches!(
            s.as_ref(),
            ".git" | ".obsidian" | ".kb" | "target" | "node_modules" | ".DS_Store"
        ) {
            return true;
        }
    }
    false
}

/// Start an asynchronous FSEvents watcher returning debounced `WatchBatch` messages.
pub fn spawn_vault_watcher(
    vault_root: PathBuf,
    loop_breaker: WriteLoopBreaker,
) -> KbResult<(RecommendedWatcher, mpsc::Receiver<WatchBatch>)> {
    let vault_root = std::fs::canonicalize(&vault_root).unwrap_or(vault_root);
    let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<PathBuf>();
    let root_for_cb = vault_root.clone();

    let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
        if let Ok(ev) = res {
            for p in ev.paths {
                if !should_ignore_path(&root_for_cb, &p) {
                    let _ = raw_tx.send(p);
                }
            }
        }
    })
    .map_err(|e| KbError::Internal(format!("failed to initialize watcher: {e}")))?;

    watcher
        .watch(&vault_root, RecursiveMode::Recursive)
        .map_err(|e| KbError::Internal(format!("failed to watch vault: {e}")))?;

    let (batch_tx, batch_rx) = mpsc::channel::<WatchBatch>(64);

    tokio::spawn(async move {
        let debounce = Duration::from_millis(75);
        let max_cap = Duration::from_millis(2000);

        while let Some(first_path) = raw_rx.recv().await {
            let mut pending = BTreeSet::new();
            pending.insert(first_path);
            let burst_start = Instant::now();

            loop {
                let elapsed = burst_start.elapsed();
                if elapsed >= max_cap {
                    break;
                }
                let wait_for = debounce.min(max_cap.saturating_sub(elapsed));
                match tokio::time::timeout(wait_for, raw_rx.recv()).await {
                    Ok(Some(p)) => {
                        pending.insert(p);
                    }
                    Ok(None) => return,
                    Err(_) => {
                        // If a git operation lock is active, keep coalescing up to max_cap
                        if is_git_operation_locked(&vault_root) && burst_start.elapsed() < max_cap {
                            continue;
                        }
                        break;
                    }
                }
            }

            loop_breaker.prune_expired();
            let mut changed = Vec::new();
            let mut removed = Vec::new();

            for abs in pending {
                let Ok(rel_os) = abs.strip_prefix(&vault_root) else {
                    continue;
                };
                let Ok(rel) = normalize_vault_path(&rel_os.to_string_lossy()) else {
                    continue;
                };
                if abs.exists() {
                    let Ok(resolved_abs) = resolve_vault_path(&vault_root, &rel) else {
                        continue;
                    };
                    if resolved_abs.is_file() {
                        // Filter out self-writes via 5 s (path, blake3) write-loop breaker
                        if let Ok(bytes) = std::fs::read(&resolved_abs) {
                            let h = blake3_hex(&bytes);
                            if loop_breaker.is_self_write(&rel, &h) {
                                continue;
                            }
                        }
                        changed.push(rel);
                    }
                } else {
                    removed.push(rel);
                }
            }

            if (!changed.is_empty() || !removed.is_empty())
                && batch_tx
                    .send(WatchBatch { changed, removed })
                    .await
                    .is_err()
            {
                break;
            }
        }
    });

    Ok((watcher, batch_rx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn ignores_git_obsidian_and_kb_paths() {
        let root = Path::new("/tmp/vault");
        assert!(should_ignore_path(
            root,
            Path::new("/tmp/vault/.git/index.lock")
        ));
        assert!(should_ignore_path(
            root,
            Path::new("/tmp/vault/.obsidian/workspace.json")
        ));
        assert!(should_ignore_path(
            root,
            Path::new("/tmp/vault/.kb/index.db-wal")
        ));
        assert!(!should_ignore_path(
            root,
            Path::new("/tmp/vault/wiki/note.md")
        ));
    }

    #[tokio::test]
    async fn watcher_coalesces_events_and_suppresses_self_write_loop() {
        let dir = TempDir::new().unwrap();
        let wiki = dir.path().join("wiki");
        std::fs::create_dir_all(&wiki).unwrap();
        let breaker = WriteLoopBreaker::new(5);

        let (_watcher, mut rx) =
            spawn_vault_watcher(dir.path().to_path_buf(), breaker.clone()).unwrap();

        // Give FSEvents a brief moment to attach
        tokio::time::sleep(Duration::from_millis(120)).await;

        // 1. Self-write recorded in loop breaker should NOT fire
        let self_content = "# Self Written\n";
        breaker.record_write("wiki/self.md", &blake3_hex(self_content.as_bytes()));
        std::fs::write(wiki.join("self.md"), self_content).unwrap();

        // 2. External human edit SHOULD fire cleanly
        std::fs::write(wiki.join("human.md"), "# Human Edit\n").unwrap();

        let batch = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("watcher should deliver batch")
            .expect("channel open");
        assert!(batch.changed.iter().any(|p| p == "wiki/human.md"));
        assert!(!batch.changed.iter().any(|p| p == "wiki/self.md"));
    }
}
