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
    if parts
        .iter()
        .any(|p| matches!(p.as_str(), ".git" | ".obsidian" | ".kb"))
    {
        return Err(KbError::InvalidPath {
            path: raw.to_string(),
        });
    }
    Ok(parts.join("/"))
}

/// Resolve a normalized vault-relative path safely under `vault_root`.
pub fn resolve_vault_path(vault_root: &Path, rel: &str) -> KbResult<PathBuf> {
    let norm = normalize_vault_path(rel)?;
    Ok(vault_root.join(norm))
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
    }
}
