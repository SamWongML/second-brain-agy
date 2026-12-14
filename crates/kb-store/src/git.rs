//! Git co-change mining & worktree-safe `gitdir` lock detection.
//!
//! All git invocations explicitly set `GIT_OPTIONAL_LOCKS=0` so background daemon reads
//! never contend with user/IDE `.git/index.lock`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use kb_core::{LocalOnlyPrivacyFence, is_forbidden_config_or_override_path, normalize_vault_path};

/// Resolve the actual `.git` metadata directory for a repository or linked Git worktree.
pub fn resolve_git_dir(repo_root: &Path) -> Option<PathBuf> {
    let dot_git = repo_root.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git);
    }
    if dot_git.is_file()
        && let Ok(content) = std::fs::read_to_string(&dot_git)
        && let Some(rest) = content.trim().strip_prefix("gitdir:")
    {
        let target = PathBuf::from(rest.trim());
        let resolved = if target.is_absolute() {
            target
        } else {
            repo_root.join(target)
        };
        if resolved.is_dir() {
            return Some(resolved);
        }
    }
    None
}

/// Detect active Git lock files (`index.lock`, `HEAD.lock`, `MERGE_HEAD`, `rebase-merge`)
/// across both standard repos and Git worktrees.
pub fn is_git_operation_locked(repo_root: &Path) -> bool {
    let Some(git_dir) = resolve_git_dir(repo_root) else {
        return false;
    };
    git_dir.join("index.lock").exists()
        || git_dir.join("HEAD.lock").exists()
        || git_dir.join("rebase-merge").exists()
        || git_dir.join("rebase-apply").exists()
}

/// Weighted co-change pair discovered from recent Git commit history.
#[derive(Debug, Clone)]
pub struct CochangeEdge {
    pub path_a: String,
    pub path_b: String,
    pub weight: f32,
    pub shared_commits: u32,
}

fn is_proposed_path(norm_path: &str) -> bool {
    let lower = norm_path.trim().to_ascii_lowercase();
    lower == "proposed" || lower.starts_with("proposed/")
}

/// Mine deterministic file co-change edges from recent Git commits with `GIT_OPTIONAL_LOCKS=0`.
///
/// Always excludes:
/// - `local_only` paths matched by `fence` (`.kb/local_only.ignore` + built-in secret defaults)
/// - `proposed/**` staging drafts (case-insensitive)
/// - protected config/override paths (`kb.toml`, `wiki/_graph_overrides.yaml`, etc.)
/// - any path rejected by `allow_path` (e.g. frontmatter-`local_only` or untrusted docs)
/// - huge merge/vendor commits (`> max_files_per_commit`) to avoid hub pollution
pub fn mine_git_cochange_edges<F>(
    repo_root: &Path,
    max_commits: usize,
    max_files_per_commit: usize,
    fence: &LocalOnlyPrivacyFence,
    allow_path: F,
) -> Vec<CochangeEdge>
where
    F: Fn(&str) -> bool,
{
    if resolve_git_dir(repo_root).is_none() {
        return Vec::new();
    }
    let output = Command::new("git")
        .current_dir(repo_root)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args([
            "log",
            "--no-merges",
            "--name-only",
            "--pretty=format:---COMMIT---",
            &format!("-n{max_commits}"),
        ])
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut pair_counts: HashMap<(String, String), u32> = HashMap::new();
    let mut file_counts: HashMap<String, u32> = HashMap::new();

    for block in stdout.split("---COMMIT---") {
        let mut raw_files: Vec<String> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .filter_map(|p| normalize_vault_path(p).ok())
            .collect();
        raw_files.sort();
        raw_files.dedup();
        if raw_files.len() < 2 || raw_files.len() > max_files_per_commit {
            continue;
        }
        // Filter private/proposed/config paths BEFORE accumulating any co-change counts
        let files: Vec<String> = raw_files
            .into_iter()
            .filter(|p| {
                !is_proposed_path(p)
                    && !is_forbidden_config_or_override_path(p)
                    && !fence.is_local_only(p)
                    && allow_path(p)
            })
            .collect();
        if files.len() < 2 {
            continue;
        }
        for f in &files {
            *file_counts.entry(f.clone()).or_insert(0) += 1;
        }
        for i in 0..files.len() {
            for j in (i + 1)..files.len() {
                *pair_counts
                    .entry((files[i].clone(), files[j].clone()))
                    .or_insert(0) += 1;
            }
        }
    }

    let mut edges = Vec::new();
    for ((a, b), shared) in pair_counts {
        if shared < 2 {
            continue;
        }
        let ca = file_counts.get(&a).copied().unwrap_or(1) as f32;
        let cb = file_counts.get(&b).copied().unwrap_or(1) as f32;
        // Jaccard-like normalized co-change confidence bounded to [0.25, 1.0]
        let jaccard = (shared as f32) / (ca + cb - shared as f32).max(1.0);
        if jaccard >= 0.20 {
            edges.push(CochangeEdge {
                path_a: a,
                path_b: b,
                weight: jaccard.clamp(0.25, 1.0),
                shared_commits: shared,
            });
        }
    }
    edges.sort_by(|x, y| {
        y.weight
            .partial_cmp(&x.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn detects_worktree_gitdir_index_lock() {
        let dir = TempDir::new().unwrap();
        let fake_gitdir = dir.path().join("actual_gitdir");
        let worktree = dir.path().join("wt");
        std::fs::create_dir_all(&fake_gitdir).unwrap();
        std::fs::create_dir_all(&worktree).unwrap();
        std::fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", fake_gitdir.display()),
        )
        .unwrap();

        assert!(!is_git_operation_locked(&worktree));
        std::fs::write(fake_gitdir.join("index.lock"), b"").unwrap();
        assert!(is_git_operation_locked(&worktree));
    }

    #[test]
    fn mine_git_cochange_excludes_private_fenced_and_proposed_paths() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        let git = |args: &[&str]| {
            let out = Command::new("git")
                .current_dir(root)
                .args(args)
                .output()
                .expect("git must be installed");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        git(&["init", "-q"]);
        git(&["config", "user.email", "test@example.com"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "commit.gpgsign", "false"]);

        for subdir in ["wiki", "secrets", "private", "proposed"] {
            std::fs::create_dir_all(root.join(subdir)).unwrap();
        }

        // Create 3 commits co-editing public docs alongside secret, private, custom-fenced,
        // closure-filtered, and proposed/ files.
        for round in 1..=3 {
            std::fs::write(root.join("wiki/a.md"), format!("# A v{round}\n")).unwrap();
            std::fs::write(root.join("wiki/b.md"), format!("# B v{round}\n")).unwrap();
            std::fs::write(
                root.join("secrets/creds.md"),
                format!("# Secret v{round}\n"),
            )
            .unwrap();
            std::fs::write(root.join("private/diary.md"), format!("# Diary v{round}\n")).unwrap();
            std::fs::write(
                root.join("proposed/draft.md"),
                format!("# Draft v{round}\n"),
            )
            .unwrap();
            std::fs::write(
                root.join("wiki/custom-fenced.md"),
                format!("# Custom v{round}\n"),
            )
            .unwrap();
            std::fs::write(
                root.join("wiki/frontmatter-private.md"),
                format!("# FM Private v{round}\n"),
            )
            .unwrap();

            git(&["add", "-A"]);
            git(&["commit", "-q", "-m", &format!("round {round}")]);
        }

        let fence = LocalOnlyPrivacyFence::from_str_with_defaults("wiki/custom-fenced.md\n")
            .with_vault_root(root);

        let edges =
            mine_git_cochange_edges(root, 50, 15, &fence, |p| p != "wiki/frontmatter-private.md");

        assert_eq!(
            edges.len(),
            1,
            "expected ONLY wiki/a.md <-> wiki/b.md edge, got: {edges:?}"
        );
        assert_eq!(edges[0].path_a, "wiki/a.md");
        assert_eq!(edges[0].path_b, "wiki/b.md");
        assert_eq!(edges[0].shared_commits, 3);
    }
}
