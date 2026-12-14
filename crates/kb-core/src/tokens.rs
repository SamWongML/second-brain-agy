use std::path::{Component, Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

use crate::error::{KbError, KbResult};

/// Normalize a vault-relative path to Unicode NFC with forward slashes, rejecting traversal
/// or writes into internal `.git`, `.obsidian`, or `.kb` directories.
pub fn normalize_vault_path(raw: &str) -> KbResult<String> {
    let trimmed = raw.trim().trim_start_matches("./");
    if trimmed.is_empty() {
        return Err(KbError::InvalidPath {
            path: raw.to_string(),
        });
    }
    let nfc: String = trimmed.replace('\\', "/").nfc().collect();
    let path = Path::new(&nfc);
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.is_empty() {
                    continue;
                }
                parts.push(s.into_owned());
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(KbError::InvalidPath {
                    path: raw.to_string(),
                });
            }
        }
    }
    if parts.is_empty() {
        return Err(KbError::InvalidPath {
            path: raw.to_string(),
        });
    }
    if parts.iter().any(|p| is_internal_vault_segment(p)) {
        return Err(KbError::InvalidPath {
            path: raw.to_string(),
        });
    }
    Ok(parts.join("/"))
}

fn is_internal_vault_segment(seg: &str) -> bool {
    seg.eq_ignore_ascii_case(".git")
        || seg.eq_ignore_ascii_case(".obsidian")
        || seg.eq_ignore_ascii_case(".kb")
}

/// Walk `norm` under a canonicalized `canon_root`, resolving each existing ancestor via
/// `symlink_metadata` + `canonicalize`, rejecting escapes outside `canon_root`, dangling
/// symlinks, symlinks pointing to `canon_root` itself, and targets inside `.git`/`.obsidian`/`.kb`
/// (via `normalize_vault_path`), appending non-existent tail components cleanly.
///
/// Returns `(resolved_abs, resolved_norm_rel)`.
pub(crate) fn resolve_canonical_in_vault(
    canon_root: &Path,
    norm: &str,
) -> Result<(PathBuf, String), ()> {
    let mut segs = Vec::new();
    for comp in Path::new(norm).components() {
        match comp {
            Component::Normal(seg) => segs.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return Err(()),
        }
    }
    if segs.is_empty() {
        return Err(());
    }

    let mut cur = canon_root.to_path_buf();
    for (idx, seg) in segs.iter().enumerate() {
        let next = cur.join(seg);
        match std::fs::symlink_metadata(&next) {
            Ok(_) => {
                cur = std::fs::canonicalize(&next).map_err(|_| ())?;
                let rel_cur = cur.strip_prefix(canon_root).map_err(|_| ())?;
                if !rel_cur.as_os_str().is_empty() {
                    normalize_vault_path(&rel_cur.to_string_lossy()).map_err(|_| ())?;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                for rem in &segs[idx..] {
                    cur.push(rem);
                }
                break;
            }
            Err(_) => {
                return Err(());
            }
        }
    }

    let rel_final = cur.strip_prefix(canon_root).map_err(|_| ())?;
    if rel_final.as_os_str().is_empty() {
        return Err(());
    }
    let resolved_norm_rel = normalize_vault_path(&rel_final.to_string_lossy()).map_err(|_| ())?;

    Ok((cur, resolved_norm_rel))
}

/// Resolve a normalized vault-relative path safely under `vault_root`, enforcing symlink-safe
/// containment inside the canonicalized vault root and rejecting escapes, dangling symlinks,
/// redirects into `.git`/`.obsidian`/`.kb`, and symlinks pointing to `vault_root` itself.
pub fn resolve_vault_path(vault_root: &Path, rel: &str) -> KbResult<PathBuf> {
    let norm = normalize_vault_path(rel)?;
    let canon_root = std::fs::canonicalize(vault_root).map_err(|_| KbError::InvalidPath {
        path: rel.to_string(),
    })?;
    let (resolved_abs, _) =
        resolve_canonical_in_vault(&canon_root, &norm).map_err(|()| KbError::InvalidPath {
            path: rel.to_string(),
        })?;
    Ok(resolved_abs)
}

/// Convert a resolved absolute path back into a normalized canonical vault-relative path.
///
/// Fails closed with `KbError::InvalidPath` if `vault_root` cannot be canonicalized,
/// `resolved_abs` lies outside `vault_root`, or the resulting relative path is empty or
/// targets `.git`/`.obsidian`/`.kb`.
pub fn canonical_vault_rel_path(vault_root: &Path, resolved_abs: &Path) -> KbResult<String> {
    let canon_root = std::fs::canonicalize(vault_root).map_err(|_| KbError::InvalidPath {
        path: resolved_abs.display().to_string(),
    })?;
    let rel = resolved_abs
        .strip_prefix(&canon_root)
        .map_err(|_| KbError::InvalidPath {
            path: resolved_abs.display().to_string(),
        })?;
    normalize_vault_path(&rel.to_string_lossy())
}

/// Returns true if the normalized path ends with `.md` or `.markdown` (case-insensitive).
pub fn is_markdown_path(norm_path: &str) -> bool {
    let lower = norm_path.trim().to_ascii_lowercase();
    lower.ends_with(".md") || lower.ends_with(".markdown")
}

/// Returns true if the normalized path is `repos` or inside `repos/` (case-insensitive).
pub fn is_repo_path(norm_path: &str) -> bool {
    let normalized = norm_path.trim().replace('\\', "/");
    let lower = normalized.trim_start_matches("./").to_ascii_lowercase();
    lower == "repos" || lower.starts_with("repos/")
}

/// Returns true if the path targets protected vault configuration, override,
/// steering, ignore, or internal metadata files (`.git`, `.obsidian`, `.kb`),
/// or fails vault path normalization (empty, traversal, absolute).
pub fn is_forbidden_config_or_override_path(norm_path: &str) -> bool {
    let Ok(norm) = normalize_vault_path(norm_path) else {
        return true;
    };
    let lower = norm.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "kb.toml"
            | "wiki/_graph_overrides.yaml"
            | "wiki/_graph_overrides.yml"
            | "wiki/_steering.md"
            | ".gitignore"
    )
}

/// Enforce MCP write path policy: markdown files only, never inside `repos/**`, and never
/// protected config/override/steering/internal paths.
pub fn validate_mcp_write_path(norm_path: &str) -> KbResult<()> {
    let norm = normalize_vault_path(norm_path)?;
    if is_forbidden_config_or_override_path(&norm)
        || is_repo_path(&norm)
        || !is_markdown_path(&norm)
    {
        return Err(KbError::InvalidPath {
            path: norm_path.to_string(),
        });
    }
    Ok(())
}

/// Enforce MCP read path policy: blocks protected config/override/steering/internal paths
/// while permitting normal vault notes and `repos/**` source files (privacy fencing is
/// enforced separately via `LocalOnlyPrivacyFence`).
pub fn validate_mcp_read_path(norm_path: &str) -> KbResult<()> {
    let norm = normalize_vault_path(norm_path)?;
    if is_forbidden_config_or_override_path(&norm) {
        return Err(KbError::InvalidPath {
            path: norm_path.to_string(),
        });
    }
    Ok(())
}

/// Safe-Rust code-aware pre-tokenizer for SQLite FTS5 `code_tokens` column.
///
/// Splits `camelCase`, `PascalCase`, `snake_case`, `kebab-case`, `::`, `->`, `.`, `/`
/// while preserving the exact original identifier token alongside its split parts.
pub fn pretokenize_code(text: &str) -> String {
    let mut out = Vec::new();
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '`' | '<'
            )
    }) {
        if raw_tok.is_empty() {
            continue;
        }
        // Preserve `->` inside identifiers (e.g. `ptr->next_node`) while stripping stray outer punctuation.
        let cleaned = raw_tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != ':' && c != '/' && c != '-' && c != '.'
        });
        let cleaned = cleaned.trim_matches(|c: char| matches!(c, '-' | '>' | ':' | '.'));
        if cleaned.is_empty() {
            continue;
        }

        // Preserve exact token (lowercased for FTS5 unicode61 matching)
        let cleaned_lower = cleaned.to_ascii_lowercase();
        out.push(cleaned_lower.clone());

        // Split path/namespace/arrow delimiters: ->, ::, /, ., -
        for arrow_seg in cleaned.split("->") {
            for seg in arrow_seg.split([':', '/', '.', '-', '>']) {
                if seg.is_empty() {
                    continue;
                }
                let seg_lower = seg.to_ascii_lowercase();
                if seg_lower != cleaned_lower {
                    out.push(seg_lower.clone());
                }
                // Split snake_case
                for snake_part in seg.split('_') {
                    if snake_part.is_empty() {
                        continue;
                    }
                    let sp_lower = snake_part.to_ascii_lowercase();
                    if sp_lower != seg_lower {
                        out.push(sp_lower);
                    }
                    // Split camelCase / PascalCase / acronyms (e.g. HTTPServer -> http, server)
                    let camel_parts = split_camel_case(snake_part);
                    if camel_parts.len() > 1 {
                        for part in camel_parts {
                            out.push(part.to_ascii_lowercase());
                        }
                    }
                }
            }
        }
    }

    // Deduplicate adjacent identical tokens while preserving term frequency signals
    let mut deduped = Vec::with_capacity(out.len());
    for tok in out {
        if deduped.last().is_none_or(|prev| prev != &tok) {
            deduped.push(tok);
        }
    }
    deduped.join(" ")
}

fn split_camel_case(ident: &str) -> Vec<String> {
    let chars: Vec<char> = ident.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();
        let split_before = (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_uppercase()
                && curr.is_uppercase()
                && next.is_some_and(|n| n.is_lowercase()))
            || (prev.is_alphabetic() && curr.is_numeric())
            || (prev.is_numeric() && curr.is_alphabetic());
        if split_before {
            parts.push(chars[start..i].iter().collect());
            start = i;
        }
    }
    parts.push(chars[start..].iter().collect());
    parts
}

/// Fast deterministic token count approximation (matches BPE within ~10% for English + code).
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let chars_est = text.len().div_ceil(4);
    words.max(chars_est)
}

/// Truncate text cleanly at a character boundary to fit an approximate token budget.
pub fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 {
        return String::new();
    }
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    let max_bytes = max_tokens.saturating_mul(4);
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let slice = &text[..end];
    if let Some(pos) = slice.rfind('\n')
        && pos > end / 2
    {
        return format!("{}\n...", &slice[..pos]);
    }
    format!("{}...", slice.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_pretokenizer_preserves_and_splits() {
        let toks = pretokenize_code("GraphSnapshot::runPprV2(my_node_id) ptr->nextNode HTTPServer");
        assert!(toks.contains("graphsnapshot::runpprv2"));
        assert!(toks.contains("graph"));
        assert!(toks.contains("snapshot"));
        assert!(toks.contains("ppr"));
        assert!(toks.contains("my_node_id"));
        assert!(toks.contains("node"));
        assert!(toks.contains("ptr->nextnode"));
        assert!(toks.contains("ptr"));
        assert!(toks.contains("next"));
        assert!(!toks.split_whitespace().any(|t| t == "ptr-"));
        assert!(toks.contains("http"));
        assert!(toks.contains("server"));
    }

    #[test]
    fn normalize_vault_path_blocks_traversal_and_internal_dirs() {
        assert_eq!(
            normalize_vault_path("./wiki/test.md").unwrap(),
            "wiki/test.md"
        );
        assert!(normalize_vault_path("../secret.md").is_err());
        assert!(normalize_vault_path("/etc/passwd").is_err());
        assert!(normalize_vault_path(".git/config").is_err());
        assert!(normalize_vault_path("repos/myrepo/.git/config").is_err());
        assert!(normalize_vault_path("sub/.obsidian/workspace.json").is_err());
        assert!(normalize_vault_path("nested/.kb/index.db").is_err());
        assert!(normalize_vault_path(".obsidian/app.json").is_err());
        assert!(normalize_vault_path(".kb/index.db").is_err());
        // Case-insensitive rejection prevents APFS case-folding bypasses
        assert!(normalize_vault_path(".GIT/config").is_err());
        assert!(normalize_vault_path(".KB/index.db").is_err());
        assert!(normalize_vault_path(".Obsidian/app.json").is_err());
        assert!(normalize_vault_path("repos/myrepo/.Git/HEAD").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn resolve_vault_path_blocks_symlink_escapes_internal_targets_dangling_and_self_root() {
        use std::os::unix::fs::symlink;

        let vault = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        let canon_vault = std::fs::canonicalize(vault.path()).unwrap();

        std::fs::create_dir_all(vault.path().join("wiki")).unwrap();
        std::fs::create_dir_all(vault.path().join("notes")).unwrap();
        std::fs::create_dir_all(vault.path().join(".git")).unwrap();
        std::fs::create_dir_all(vault.path().join(".obsidian")).unwrap();
        std::fs::create_dir_all(vault.path().join(".kb")).unwrap();
        std::fs::write(vault.path().join(".git/config"), "[core]\n").unwrap();
        std::fs::write(vault.path().join(".obsidian/app.json"), "{}").unwrap();
        std::fs::write(vault.path().join(".kb/index.db"), "sqlite").unwrap();
        std::fs::write(vault.path().join("notes/ok.md"), "ok").unwrap();
        std::fs::write(outside.path().join("host.txt"), "host").unwrap();

        // Symlink escaping vault_root (file & dir)
        symlink(
            outside.path().join("host.txt"),
            vault.path().join("wiki/escape_file.md"),
        )
        .unwrap();
        symlink(outside.path(), vault.path().join("wiki/escape_dir")).unwrap();

        // Symlinks into .git / .obsidian / .kb (file & dir)
        symlink(
            vault.path().join(".git/config"),
            vault.path().join("wiki/git_file.md"),
        )
        .unwrap();
        symlink(vault.path().join(".git"), vault.path().join("wiki/git_dir")).unwrap();
        symlink(
            vault.path().join(".obsidian/app.json"),
            vault.path().join("wiki/obs_file.md"),
        )
        .unwrap();
        symlink(
            vault.path().join(".kb/index.db"),
            vault.path().join("wiki/kb_file.md"),
        )
        .unwrap();

        // Dangling symlink (file & dir)
        symlink(
            vault.path().join("notes/does_not_exist.md"),
            vault.path().join("wiki/dangling.md"),
        )
        .unwrap();
        symlink(
            outside.path().join("missing_dir"),
            vault.path().join("wiki/dangling_dir"),
        )
        .unwrap();

        // Symlink pointing to vault_root itself
        symlink(vault.path(), vault.path().join("wiki/self_root")).unwrap();

        // Valid in-vault symlinked directory
        symlink(
            vault.path().join("notes"),
            vault.path().join("wiki/valid_dir"),
        )
        .unwrap();

        // Escaping symlinks (existing file & non-existent file beneath escaping dir)
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/escape_file.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/escape_dir/host.txt")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/escape_dir/new_file.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );

        // Internal dir symlinks
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/git_file.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/git_dir/new_hook")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/obs_file.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/kb_file.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );

        // Dangling symlinks
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/dangling.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/dangling_dir/new.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );

        // Symlink pointing to vault_root itself
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/self_root")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );

        // Non-existent vault_root fails closed
        let missing_vault = vault.path().join("does_not_exist_vault");
        assert_eq!(
            resolve_vault_path(&missing_vault, "wiki/new.md")
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );

        // Valid existing and non-existent target files under valid symlinked directory
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/valid_dir/ok.md").unwrap(),
            canon_vault.join("notes/ok.md")
        );
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/valid_dir/sub/new.md").unwrap(),
            canon_vault.join("notes/sub/new.md")
        );
        // Normal non-existent file under normal directory
        assert_eq!(
            resolve_vault_path(vault.path(), "wiki/brand_new.md").unwrap(),
            canon_vault.join("wiki/brand_new.md")
        );
    }

    #[cfg(unix)]
    #[test]
    fn canonical_vault_rel_path_resolves_and_fails_closed() {
        use std::os::unix::fs::symlink;

        let vault = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        let canon_vault = std::fs::canonicalize(vault.path()).unwrap();
        std::fs::create_dir_all(vault.path().join("wiki")).unwrap();
        std::fs::create_dir_all(vault.path().join("notes")).unwrap();
        symlink(
            vault.path().join("notes"),
            vault.path().join("wiki/alias_dir"),
        )
        .unwrap();

        let resolved = resolve_vault_path(vault.path(), "wiki/alias_dir/new.md").unwrap();
        assert_eq!(
            crate::canonical_vault_rel_path(vault.path(), &resolved).unwrap(),
            "notes/new.md"
        );
        // Outside path fails closed
        assert_eq!(
            crate::canonical_vault_rel_path(vault.path(), &outside.path().join("x.md"))
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        // Vault root itself (empty relative path) fails closed
        assert_eq!(
            crate::canonical_vault_rel_path(vault.path(), &canon_vault)
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
        // Internal dir fails closed
        assert_eq!(
            crate::canonical_vault_rel_path(vault.path(), &canon_vault.join(".git/config"))
                .unwrap_err()
                .code(),
            "INVALID_PATH"
        );
    }

    #[test]
    fn mcp_path_policy_helpers_enforce_write_and_read_boundaries() {
        assert!(crate::is_markdown_path("wiki/note.md"));
        assert!(crate::is_markdown_path("proposed/DRAFT.MARKDOWN"));
        assert!(!crate::is_markdown_path("wiki/script.sh"));
        assert!(!crate::is_markdown_path("kb.toml"));

        assert!(crate::is_repo_path("repos"));
        assert!(crate::is_repo_path("REPOS/core/ppr.rs"));
        assert!(!crate::is_repo_path("wiki/repos.md"));
        assert!(!crate::is_repo_path("repositories/core/ppr.rs"));

        for forbidden in [
            "kb.toml",
            "KB.TOML",
            "wiki/_graph_overrides.yaml",
            "wiki/_graph_overrides.yml",
            "wiki/_steering.md",
            "WIKI/_STEERING.MD",
            ".gitignore",
            ".GITIGNORE",
            ".git/config",
            ".GIT/config",
            "nested/.KB/index.db",
            "sub/.Obsidian/app.json",
        ] {
            assert!(
                crate::is_forbidden_config_or_override_path(forbidden),
                "expected `{forbidden}` to be forbidden"
            );
            assert_eq!(
                crate::validate_mcp_write_path(forbidden)
                    .unwrap_err()
                    .code(),
                "INVALID_PATH",
                "expected write rejection for `{forbidden}`"
            );
            assert_eq!(
                crate::validate_mcp_read_path(forbidden).unwrap_err().code(),
                "INVALID_PATH",
                "expected read rejection for `{forbidden}`"
            );
        }

        // Write additionally rejects repos/** and non-markdown files
        for write_blocked in [
            "repos/core/ppr.rs",
            "repos/core/README.md",
            "wiki/script.sh",
            "../outside.md",
        ] {
            assert_eq!(
                crate::validate_mcp_write_path(write_blocked)
                    .unwrap_err()
                    .code(),
                "INVALID_PATH",
                "expected write rejection for `{write_blocked}`"
            );
        }

        // Valid write targets
        assert!(crate::validate_mcp_write_path("wiki/note.md").is_ok());
        assert!(crate::validate_mcp_write_path("proposed/draft.markdown").is_ok());
        assert!(crate::validate_mcp_write_path("wiki/NOTES.MD").is_ok());

        // Valid read targets (includes repos/**)
        assert!(crate::validate_mcp_read_path("wiki/note.md").is_ok());
        assert!(crate::validate_mcp_read_path("repos/core/ppr.rs").is_ok());
        assert!(crate::validate_mcp_read_path("repos/core/.gitignore").is_ok());
    }

    #[test]
    fn is_forbidden_config_or_override_path_normalizes_and_fails_closed() {
        for forbidden in [
            "wiki//_steering.md",
            "wiki/./_graph_overrides.yaml",
            "wiki/./_graph_overrides.yml",
            "./KB.TOML",
            "../kb.toml",
            ".GIT/config",
            ".obsidian/workspace.json",
            "nested/.kb/index.db",
            "./.gitignore",
            "wiki\\_steering.md",
            "",
            "   ",
            "/etc/passwd",
        ] {
            assert!(
                crate::is_forbidden_config_or_override_path(forbidden),
                "expected `{forbidden}` to be forbidden"
            );
        }

        for allowed in ["wiki/note.md", "wiki//note.md", "repos/core/.gitignore"] {
            assert!(
                !crate::is_forbidden_config_or_override_path(allowed),
                "expected `{allowed}` not to be forbidden"
            );
        }
    }
}
