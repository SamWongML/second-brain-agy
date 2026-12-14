//! Deterministic `.kb/local_only.ignore` privacy fence built on `globset`.
//!
//! Matching paths (plus built-in secret defaults: `secrets/**`, `private/**`, `.env*`, `*.key`,
//! `*.pem`) are deterministically forced to `PrivacyLevel::LocalOnly` regardless of YAML
//! frontmatter and NEVER egress to Google Cloud during indexing, extraction, or retrieval.

use std::path::{Path, PathBuf};

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use unicode_normalization::UnicodeNormalization;

use crate::types::PrivacyLevel;

/// Built-in secret patterns ALWAYS enforced even if `.kb/local_only.ignore` is missing or edited.
pub const DEFAULT_LOCAL_ONLY_PATTERNS: &[&str] =
    &["secrets/**", "private/**", ".env*", "*.key", "*.pem"];

/// Starter contents written to `.kb/local_only.ignore` during `BrainEngine::init_vault`.
pub const DEFAULT_LOCAL_ONLY_IGNORE_CONTENT: &str = "\
# Deterministic privacy fence: matching paths are ALWAYS forced to `privacy: local_only`
# regardless of YAML frontmatter and NEVER egress to Google Cloud.
# Built-in secret defaults below are also enforced unconditionally in code.
secrets/**
private/**
.env*
*.key
*.pem
";

/// Compiled deterministic privacy fence enforcing `.kb/local_only.ignore` + built-in secret defaults.
#[derive(Debug, Clone)]
pub struct LocalOnlyPrivacyFence {
    matcher: GlobSet,
    invalid_patterns: Vec<String>,
    fail_closed_all: bool,
    canonical_vault_root: Option<PathBuf>,
}

impl Default for LocalOnlyPrivacyFence {
    fn default() -> Self {
        Self::builtin_defaults()
    }
}

impl LocalOnlyPrivacyFence {
    /// Construct a fence with only the built-in secret defaults (`secrets/**`, `private/**`,
    /// `.env*`, `*.key`, `*.pem`).
    pub fn builtin_defaults() -> Self {
        Self::from_str_with_defaults("")
    }

    /// Attach a `vault_root` so in-vault symlinks are resolved to their canonical targets
    /// (preventing symlink bypasses of `.kb/local_only.ignore` and failing closed on
    /// symlinks that escape the vault).
    pub fn with_vault_root(mut self, vault_root: &Path) -> Self {
        self.canonical_vault_root =
            Some(std::fs::canonicalize(vault_root).unwrap_or_else(|_| vault_root.to_path_buf()));
        self
    }

    /// Load `.kb/local_only.ignore` layered on top of built-in secret defaults AND attach
    /// `vault_root` for symlink-safe canonical target verification.
    pub fn load_for_vault(vault_root: &Path, ignore_path: &Path) -> Self {
        Self::load_or_default(ignore_path).with_vault_root(vault_root)
    }

    /// Load `.kb/local_only.ignore` layered on top of built-in secret defaults.
    ///
    /// - If the file does not exist (`NotFound`), enforces built-in secret defaults cleanly.
    /// - If the file exists but cannot be read (e.g. permission error / invalid UTF-8) or
    ///   contains malformed glob patterns, fails closed (`fail_closed_all = true`) so no vault
    ///   content can egress until the file is fixed, and surfaces the error in `invalid_patterns()`.
    pub fn load_or_default(ignore_path: &Path) -> Self {
        match std::fs::read_to_string(ignore_path) {
            Ok(raw) => Self::from_str_with_defaults(&raw),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::builtin_defaults(),
            Err(e) => {
                let mut base = Self::builtin_defaults();
                base.fail_closed_all = true;
                base.invalid_patterns
                    .push(format!("failed to read `{}`: {e}", ignore_path.display()));
                base
            }
        }
    }

    /// Parse ignore-file text layered on top of built-in secret defaults.
    pub fn from_str_with_defaults(content: &str) -> Self {
        let mut builder = GlobSetBuilder::new();
        let mut invalid_patterns = Vec::new();
        let mut fail_closed_all = false;

        // 1. Always enforce built-in secret defaults unconditionally.
        for pat in DEFAULT_LOCAL_ONLY_PATTERNS {
            if let Ok(expanded_list) = expand_pattern(pat) {
                for expanded in expanded_list {
                    if let Ok(glob) = compile_glob(&expanded) {
                        builder.add(glob);
                    }
                }
            }
        }

        // 2. Layer user patterns from `.kb/local_only.ignore`.
        for (line_idx, raw_line) in content.trim_start_matches('\u{feff}').lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with('!') {
                fail_closed_all = true;
                invalid_patterns.push(format!(
                    "line {}: negation pattern `{trimmed}` is not permitted in fail-closed local_only.ignore",
                    line_idx + 1
                ));
                continue;
            }
            let expanded_list = match expand_pattern(trimmed) {
                Ok(list) => list,
                Err(reason) => {
                    fail_closed_all = true;
                    invalid_patterns.push(format!("line {}: {reason}", line_idx + 1));
                    continue;
                }
            };
            for expanded in expanded_list {
                match compile_glob(&expanded) {
                    Ok(glob) => {
                        builder.add(glob);
                    }
                    Err(err) => {
                        fail_closed_all = true;
                        invalid_patterns.push(format!(
                            "line {}: invalid glob `{trimmed}` ({err})",
                            line_idx + 1
                        ));
                    }
                }
            }
        }

        let matcher = match builder.build() {
            Ok(set) => set,
            Err(err) => {
                fail_closed_all = true;
                invalid_patterns.push(format!("failed to compile privacy fence globset: {err}"));
                GlobSet::empty()
            }
        };

        Self {
            matcher,
            invalid_patterns,
            fail_closed_all,
            canonical_vault_root: None,
        }
    }

    /// Any malformed patterns or I/O errors encountered when loading `.kb/local_only.ignore`.
    pub fn invalid_patterns(&self) -> &[String] {
        &self.invalid_patterns
    }

    /// Canonical vault root attached to this fence, if any.
    pub fn vault_root(&self) -> Option<&Path> {
        self.canonical_vault_root.as_deref()
    }

    /// True if a corrupt/unreadable ignore file tripped fail-closed local-only mode for all paths.
    pub fn is_fail_closed_all(&self) -> bool {
        self.fail_closed_all
    }

    /// Returns `true` if `rel_path` MUST be treated as `PrivacyLevel::LocalOnly`.
    ///
    /// Fails closed (`true`) for:
    /// - unreadable/malformed `.kb/local_only.ignore` (`fail_closed_all`)
    /// - empty/unknown paths or `..` traversal paths
    /// - any path matching `.kb/local_only.ignore` or built-in secret defaults
    /// - when `vault_root` is attached, any in-vault symlink whose canonical target is fenced,
    ///   targets internal `.git`/`.obsidian`/`.kb` directories or `vault_root` itself,
    ///   escapes `vault_root`, or is broken/unresolvable.
    pub fn is_local_only(&self, rel_path: &str) -> bool {
        if self.fail_closed_all {
            return true;
        }
        let norm = match normalize_path_for_fence(rel_path) {
            FencePath::Empty | FencePath::Traversal => return true,
            FencePath::Valid(norm) => norm,
        };
        if self.matcher.is_match(&norm) {
            return true;
        }
        if let Some(ref canon_root) = self.canonical_vault_root {
            let Ok((_, target_norm)) = crate::tokens::resolve_canonical_in_vault(canon_root, &norm)
            else {
                // Broken/unresolvable symlink, vault escape, self-root, or internal
                // `.git`/`.obsidian`/`.kb` target -> fail closed!
                return true;
            };
            if self.matcher.is_match(&target_norm) {
                return true;
            }
        }
        false
    }

    /// Evaluate whether an external `kb_ingest` source path (outside or inside the vault,
    /// possibly a symlink) matches the privacy fence.
    ///
    /// Strips ONLY known macOS OS symlink roots (`/private/tmp/`, `/private/var/`, `/private/etc/`)
    /// so `/private/tmp/public.md` and `/private/var/folders/.../public.md` do NOT false-positive,
    /// while `/private/tmp/secrets/api-notes.md`, `/Users/.../secrets/api-notes.md`,
    /// `/tmp/.env.local`, and symlinks targeting fenced locations ARE deterministically fenced.
    pub fn is_external_source_local_only(&self, src_path: &Path) -> bool {
        if self.fail_closed_all {
            return true;
        }
        if self.match_external_candidate(src_path) {
            return true;
        }
        if let Ok(canon) = std::fs::canonicalize(src_path)
            && canon != src_path
            && self.match_external_candidate(&canon)
        {
            return true;
        }
        false
    }

    fn match_external_candidate(&self, path: &Path) -> bool {
        // If inside the configured vault, evaluate relative to vault_root cleanly
        if let Some(ref canon_root) = self.canonical_vault_root
            && let Ok(rel) = path.strip_prefix(canon_root)
        {
            return self.is_local_only(&rel.to_string_lossy());
        }

        let raw = path.to_string_lossy();
        let norm_raw: String = raw.trim().replace('\\', "/").nfc().collect();
        let stripped = strip_macos_private_mount_prefix(&norm_raw);
        let candidate_match = match normalize_path_for_fence(stripped) {
            FencePath::Empty | FencePath::Traversal => true,
            FencePath::Valid(norm) => self.matcher.is_match(&norm),
        };
        if candidate_match {
            return true;
        }

        if let Some(file_name) = path.file_name().and_then(|s| s.to_str())
            && let FencePath::Valid(fn_norm) = normalize_path_for_fence(file_name)
            && self.matcher.is_match(&fn_norm)
        {
            return true;
        }

        false
    }

    /// Combine frontmatter/stored privacy with the deterministic path fence.
    /// Any fenced path is forced to `PrivacyLevel::LocalOnly` regardless of frontmatter.
    pub fn effective_privacy(&self, rel_path: &str, declared: PrivacyLevel) -> PrivacyLevel {
        if declared == PrivacyLevel::LocalOnly || self.is_local_only(rel_path) {
            PrivacyLevel::LocalOnly
        } else {
            PrivacyLevel::Standard
        }
    }
}

/// Strip ONLY macOS OS-level `/private/{tmp,var,etc}/` symlink mount prefixes so temp files
/// like `/private/tmp/public.md` or `/private/var/folders/.../public.md` do not false-positive
/// on `private/**`, while preserving any deeper `private/` or `secrets/` segments.
fn strip_macos_private_mount_prefix(path: &str) -> &str {
    let lower = path.to_ascii_lowercase();
    for prefix in ["/private/tmp/", "/private/var/", "/private/etc/"] {
        if lower.starts_with(prefix) {
            return &path[prefix.len()..];
        }
    }
    path.trim_start_matches('/')
}

enum FencePath {
    Empty,
    Traversal,
    Valid(String),
}

fn normalize_path_for_fence(raw: &str) -> FencePath {
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.is_empty() {
        return FencePath::Empty;
    }
    let nfc: String = trimmed.nfc().collect();
    let mut parts = Vec::new();
    for seg in nfc.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return FencePath::Traversal;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        FencePath::Empty
    } else {
        FencePath::Valid(parts.join("/"))
    }
}

fn compile_glob(pattern: &str) -> Result<globset::Glob, globset::Error> {
    GlobBuilder::new(pattern)
        .literal_separator(true)
        .case_insensitive(true)
        .build()
}

fn expand_pattern(raw: &str) -> Result<Vec<String>, String> {
    let normalized: String = raw.trim().replace('\\', "/").nfc().collect();
    if normalized.is_empty() || normalized.starts_with('#') {
        return Ok(Vec::new());
    }

    let dir_only = normalized.ends_with('/');
    let anchored = normalized.starts_with('/') || normalized.starts_with("./");

    let mut parts: Vec<&str> = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(format!(
                "parent traversal pattern `{raw}` is not permitted in fail-closed local_only.ignore"
            ));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    let pat = parts.join("/");

    if dir_only {
        if anchored || pat.contains('/') {
            Ok(vec![format!("{pat}/**")])
        } else {
            Ok(vec![format!("{pat}/**"), format!("**/{pat}/**")])
        }
    } else if !anchored
        && let Some(prefix) = pat.strip_suffix("/**")
        && !prefix.is_empty()
        && !prefix.contains('/')
    {
        Ok(vec![pat.clone(), format!("**/{pat}")])
    } else if !anchored && !pat.contains('/') {
        // Unslashed bare pattern (e.g. `.env*`, `*.key`, `confidential`):
        // match both files AND directory subtrees at root or any nested depth (`.gitignore` semantics).
        Ok(vec![
            pat.clone(),
            format!("**/{pat}"),
            format!("{pat}/**"),
            format!("**/{pat}/**"),
        ])
    } else if pat.ends_with("/**") {
        Ok(vec![pat])
    } else {
        // Anchored or multi-segment pattern (e.g. `/root-only`, `wiki/confidential`, `wiki/secret.md`):
        // match the exact path AND any files beneath it if it names a directory.
        Ok(vec![pat.clone(), format!("{pat}/**")])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_defaults_fence_secrets_private_env_key_and_pem_without_false_positives() {
        let fence = LocalOnlyPrivacyFence::builtin_defaults();
        assert!(!fence.is_fail_closed_all());
        assert!(fence.invalid_patterns().is_empty());

        // Built-in secret paths MUST match (root, nested, mixed case, backslashes, leading ./)
        for secret in [
            "secrets/api-notes.md",
            "secrets/nested/deep/creds.md",
            "Secrets/API-Notes.md",
            "./secrets/api-notes.md",
            "secrets\\api-notes.md",
            "wiki/secrets/api-notes.md",
            "private/journal.md",
            "wiki/private/diary.md",
            "PRIVATE/keys.md",
            ".env",
            ".env.local",
            ".env.md",
            "repos/app/.env.production",
            "id_rsa.key",
            "repos/app/tls/server.key",
            "certs/ROOT.PEM",
            "ca.pem",
        ] {
            assert!(
                fence.is_local_only(secret),
                "expected `{secret}` to be fenced as local_only"
            );
            assert_eq!(
                fence.effective_privacy(secret, PrivacyLevel::Standard),
                PrivacyLevel::LocalOnly
            );
        }

        // Empty/unknown and traversal paths MUST fail closed!
        assert!(fence.is_local_only(""));
        assert!(fence.is_local_only("   "));
        assert!(fence.is_local_only("/"));
        assert!(fence.is_local_only("../secrets/api-notes.md"));

        // Normal vault docs MUST NOT false-positive
        for public in [
            "wiki/public-arch.md",
            "wiki/my-secrets-guide.md",
            "wiki/private-notes.md",
            "wiki/top-secret.md",
            "wiki/keyboard.md",
            "wiki/env-setup.md",
            "repos/core/ppr.rs",
        ] {
            assert!(
                !fence.is_local_only(public),
                "unexpected false positive for `{public}`"
            );
            assert_eq!(
                fence.effective_privacy(public, PrivacyLevel::Standard),
                PrivacyLevel::Standard
            );
            assert_eq!(
                fence.effective_privacy(public, PrivacyLevel::LocalOnly),
                PrivacyLevel::LocalOnly
            );
        }
    }

    #[test]
    fn custom_ignore_patterns_layer_on_defaults_and_malformed_patterns_fail_closed() {
        // Test bare directory names, trailing slash, spaces, mid-path `**`, `././`, `//`, and macOS NFD vs NFC!
        let nfd_dir = "cafe\u{0301}"; // NFD "café"
        let nfc_path = "caf\u{00e9}/secret.md"; // NFC "café/secret.md"
        let ignore_text = format!(
            "# user rules\n\
             confidential/\n\
             vault-private\n\
             wiki/restricted\n\
             Private Notes/\n\
             *.secret.md\n\
             /root-only/**\n\
             wiki/medical/**\n\
             repos/**/internal/*.md\n\
             ././anchored-dot/**\n\
             wiki//double-slash/./note.md\n\
             {nfd_dir}/**\n"
        );
        let fence = LocalOnlyPrivacyFence::from_str_with_defaults(&ignore_text);
        assert!(
            !fence.is_fail_closed_all(),
            "invalid: {:?}",
            fence.invalid_patterns()
        );
        assert!(fence.is_local_only("confidential/plan.md"));
        assert!(fence.is_local_only("wiki/confidential/plan.md"));
        // Bare directory name without trailing slash fences files inside it (`.gitignore` semantics)
        assert!(fence.is_local_only("vault-private/keys.md"));
        assert!(fence.is_local_only("wiki/vault-private/keys.md"));
        assert!(!fence.is_local_only("wiki/vault-private-guide.md"));
        assert!(fence.is_local_only("wiki/restricted/doc.md"));
        assert!(!fence.is_local_only("other/restricted/doc.md"));
        // Spaces in folder names
        assert!(fence.is_local_only("Private Notes/diary.md"));
        assert!(fence.is_local_only("wiki/Private Notes/diary.md"));
        // Glob suffixes and mid-path `**`
        assert!(fence.is_local_only("notes.secret.md"));
        assert!(fence.is_local_only("wiki/notes.secret.md"));
        assert!(fence.is_local_only("root-only/a.md"));
        assert!(!fence.is_local_only("wiki/root-only/a.md"));
        assert!(fence.is_local_only("wiki/medical/lab.md"));
        assert!(fence.is_local_only("repos/internal/a.md"));
        assert!(fence.is_local_only("repos/app/sub/internal/a.md"));
        // Normalized `././` and `//` and NFD->NFC parity
        assert!(fence.is_local_only("anchored-dot/file.md"));
        assert!(!fence.is_local_only("wiki/anchored-dot/file.md"));
        assert!(fence.is_local_only("wiki/double-slash/note.md"));
        assert!(fence.is_local_only(nfc_path));
        // Built-in defaults still active even though not repeated
        assert!(fence.is_local_only("secrets/api-notes.md"));

        // Malformed glob, negation, or `..` traversal in ignore file trips fail_closed_all
        let bad_glob = LocalOnlyPrivacyFence::from_str_with_defaults("[unclosed-bracket");
        assert!(bad_glob.is_fail_closed_all());
        assert!(!bad_glob.invalid_patterns().is_empty());
        assert!(bad_glob.is_local_only("wiki/public-arch.md"));

        let bad_neg = LocalOnlyPrivacyFence::from_str_with_defaults("!secrets/allow.md");
        assert!(bad_neg.is_fail_closed_all());
        assert!(bad_neg.is_local_only("secrets/allow.md"));

        let bad_trav = LocalOnlyPrivacyFence::from_str_with_defaults("../secrets/**");
        assert!(bad_trav.is_fail_closed_all());
        assert!(bad_trav.is_local_only("wiki/public-arch.md"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_target_and_external_source_checks_enforce_privacy_fence() {
        use std::os::unix::fs::symlink;

        let vault = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(vault.path().join("secrets")).unwrap();
        std::fs::create_dir_all(vault.path().join("wiki")).unwrap();
        std::fs::write(vault.path().join("secrets/api-notes.md"), "SECRET").unwrap();
        std::fs::write(vault.path().join("wiki/public.md"), "PUBLIC").unwrap();
        std::fs::write(outside.path().join("host-secret.md"), "OUTSIDE").unwrap();

        // In-vault symlink pointing to fenced secret file
        symlink(
            vault.path().join("secrets/api-notes.md"),
            vault.path().join("wiki/innocent-alias.md"),
        )
        .unwrap();
        // In-vault symlink pointing to public file
        symlink(
            vault.path().join("wiki/public.md"),
            vault.path().join("wiki/public-alias.md"),
        )
        .unwrap();
        // In-vault symlink escaping outside vault
        symlink(
            outside.path().join("host-secret.md"),
            vault.path().join("wiki/escape.md"),
        )
        .unwrap();

        let fence = LocalOnlyPrivacyFence::builtin_defaults().with_vault_root(vault.path());
        assert!(
            fence.is_local_only("wiki/innocent-alias.md"),
            "symlink to secrets/api-notes.md MUST be fenced"
        );
        assert!(
            fence.is_local_only("wiki/escape.md"),
            "symlink escaping vault root MUST fail closed"
        );
        assert!(!fence.is_local_only("wiki/public.md"));
        assert!(!fence.is_local_only("wiki/public-alias.md"));

        // External source path checks (macOS /private/tmp & /private/var/folders must NOT false-positive,
        // while deeper secrets/, private/, .env*, or symlinks to secrets MUST be fenced!)
        assert!(!fence.is_external_source_local_only(Path::new("/private/tmp/public.md")));
        assert!(!fence.is_external_source_local_only(Path::new(
            "/private/var/folders/ab/cd/T/tmp123/public.md"
        )));
        assert!(
            fence.is_external_source_local_only(Path::new("/private/tmp/secrets/api-notes.md"))
        );
        assert!(fence.is_external_source_local_only(Path::new("/private/tmp/private/diary.md")));
        assert!(fence.is_external_source_local_only(Path::new("/tmp/.env.local")));
        assert!(
            fence.is_external_source_local_only(Path::new("/Users/demon/app/secrets/tokens.md"))
        );

        let ext_secret_dir = outside.path().join("secrets");
        std::fs::create_dir_all(&ext_secret_dir).unwrap();
        let ext_secret_file = ext_secret_dir.join("prod.md");
        std::fs::write(&ext_secret_file, "SECRET").unwrap();
        let ext_link = outside.path().join("innocent.md");
        symlink(&ext_secret_file, &ext_link).unwrap();
        assert!(
            fence.is_external_source_local_only(&ext_link),
            "external symlink targeting secrets/prod.md MUST be fenced"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_ancestor_dirs_fence_nonexistent_targets_and_escapes() {
        use std::os::unix::fs::symlink;

        let vault = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(vault.path().join("secrets")).unwrap();
        std::fs::create_dir_all(vault.path().join("wiki")).unwrap();
        std::fs::create_dir_all(vault.path().join("public_dir")).unwrap();

        symlink(
            vault.path().join("secrets"),
            vault.path().join("wiki/link_secrets"),
        )
        .unwrap();
        symlink(outside.path(), vault.path().join("wiki/link_outside")).unwrap();
        symlink(
            outside.path().join("does_not_exist"),
            vault.path().join("wiki/dangling_dir"),
        )
        .unwrap();
        symlink(
            vault.path().join("public_dir"),
            vault.path().join("wiki/link_public"),
        )
        .unwrap();

        let fence = LocalOnlyPrivacyFence::builtin_defaults().with_vault_root(vault.path());

        assert!(
            fence.is_local_only("wiki/link_secrets/new.md"),
            "non-existent file under symlink to secrets/ MUST be fenced"
        );
        assert!(
            fence.is_local_only("wiki/link_secrets/nested/deep/new.md"),
            "nested non-existent file under symlink to secrets/ MUST be fenced"
        );
        assert!(
            fence.is_local_only("wiki/link_outside/new.md"),
            "non-existent file under escaping symlink dir MUST fail closed"
        );
        assert!(
            fence.is_local_only("wiki/dangling_dir/new.md"),
            "non-existent file under dangling symlink dir MUST fail closed"
        );
        assert!(
            !fence.is_local_only("wiki/link_public/new.md"),
            "non-existent file under valid public symlink dir should remain Standard"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_targeting_internal_vault_dirs_or_self_root_fail_closed_as_local_only() {
        use std::os::unix::fs::symlink;

        let vault = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(vault.path().join("wiki")).unwrap();
        std::fs::create_dir_all(vault.path().join(".git")).unwrap();
        std::fs::create_dir_all(vault.path().join(".kb")).unwrap();
        std::fs::create_dir_all(vault.path().join(".obsidian")).unwrap();
        std::fs::write(vault.path().join(".git/config"), "[core]\n").unwrap();
        std::fs::write(vault.path().join(".kb/index.db"), "sqlite").unwrap();
        std::fs::write(vault.path().join(".obsidian/app.json"), "{}").unwrap();
        std::fs::write(vault.path().join("wiki/public.md"), "ok").unwrap();

        symlink(
            vault.path().join(".git/config"),
            vault.path().join("wiki/git-link.md"),
        )
        .unwrap();
        symlink(
            vault.path().join(".kb/index.db"),
            vault.path().join("wiki/kb-link.md"),
        )
        .unwrap();
        symlink(
            vault.path().join(".obsidian/app.json"),
            vault.path().join("wiki/obsidian-link.md"),
        )
        .unwrap();
        symlink(vault.path().join(".git"), vault.path().join("wiki/git-dir")).unwrap();
        symlink(vault.path().join(".kb"), vault.path().join("wiki/kb-dir")).unwrap();
        symlink(vault.path(), vault.path().join("wiki/self-root")).unwrap();

        let fence = LocalOnlyPrivacyFence::builtin_defaults().with_vault_root(vault.path());

        for fenced in [
            "wiki/git-link.md",
            "wiki/kb-link.md",
            "wiki/obsidian-link.md",
            "wiki/git-dir/new_hook",
            "wiki/kb-dir/new.db",
            "wiki/self-root",
        ] {
            assert!(
                fence.is_local_only(fenced),
                "expected symlink path `{fenced}` to fail closed as local_only"
            );
        }

        assert!(
            !fence.is_local_only("wiki/public.md"),
            "normal public note should remain Standard"
        );
    }
}
