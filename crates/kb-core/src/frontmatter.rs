use std::collections::BTreeMap;

use serde_yaml_bw::Value as YamlValue;

use crate::error::{KbError, KbResult};
use crate::types::Frontmatter;

/// Split a Markdown document into `(raw_frontmatter_without_delimiters, body)`.
pub fn split_frontmatter(raw: &str) -> (Option<&str>, &str) {
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    if !trimmed.starts_with("---\n") && !trimmed.starts_with("---\r\n") {
        return (None, raw);
    }
    let after_open = if let Some(rest) = trimmed.strip_prefix("---\r\n") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("---\n") {
        rest
    } else {
        return (None, raw);
    };

    let mut offset = 0usize;
    for line in after_open.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        if bare == "---" || bare == "..." {
            let yaml_part = &after_open[..offset];
            let body = &after_open[offset + line.len()..];
            return (Some(yaml_part), body);
        }
        offset += line.len();
    }
    // Check if the final line without trailing newline is `---`
    if after_open[offset..].trim() == "---" {
        return (Some(&after_open[..offset]), "");
    }
    (None, raw)
}

/// Validate that a YAML frontmatter string contains strictly flat Obsidian-native values
/// (scalars or flat scalar lists—zero nested mappings/objects) and parse into `Frontmatter`.
pub fn parse_frontmatter(raw: &str) -> KbResult<(Frontmatter, String)> {
    let (yaml_opt, body) = split_frontmatter(raw);
    let Some(yaml_str) = yaml_opt else {
        return Ok((Frontmatter::default(), raw.to_string()));
    };

    if yaml_str.trim().is_empty() {
        return Ok((Frontmatter::default(), body.to_string()));
    }

    let val: YamlValue = serde_yaml_bw::from_str(yaml_str)
        .map_err(|e| KbError::BadRequest(format!("invalid YAML frontmatter: {e}")))?;

    if let YamlValue::Mapping(map) = &val {
        for (k, v) in map {
            let key_str = k.as_str().unwrap_or("<non-string>");
            validate_flat_yaml_value(key_str, v)?;
        }
    } else if !val.is_null() {
        return Err(KbError::BadRequest(
            "YAML frontmatter must be a flat key-value mapping".to_string(),
        ));
    }

    let fm: Frontmatter = serde_yaml_bw::from_value(val)
        .map_err(|e| KbError::BadRequest(format!("invalid frontmatter fields: {e}")))?;
    Ok((fm, body.to_string()))
}

fn validate_flat_yaml_value(key: &str, v: &YamlValue) -> KbResult<()> {
    match v {
        YamlValue::Mapping(_) => Err(KbError::NestedFrontmatterRejected {
            key: key.to_string(),
        }),
        YamlValue::Sequence(seq) => {
            for item in seq {
                if matches!(item, YamlValue::Mapping(_) | YamlValue::Sequence(_)) {
                    return Err(KbError::NestedFrontmatterRejected {
                        key: key.to_string(),
                    });
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Typed flat YAML patch values allowed in `kb_write(action="set_frontmatter")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlatYamlValue {
    String(String),
    Bool(bool),
    List(Vec<String>),
}

impl FlatYamlValue {
    pub fn from_json(key: &str, v: &serde_json::Value) -> KbResult<Self> {
        match v {
            serde_json::Value::String(s) => Ok(Self::String(s.clone())),
            serde_json::Value::Bool(b) => Ok(Self::Bool(*b)),
            serde_json::Value::Number(n) => Ok(Self::String(n.to_string())),
            serde_json::Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        serde_json::Value::String(s) => out.push(s.clone()),
                        serde_json::Value::Number(n) => out.push(n.to_string()),
                        serde_json::Value::Bool(b) => out.push(b.to_string()),
                        serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
                            return Err(KbError::NestedFrontmatterRejected {
                                key: key.to_string(),
                            });
                        }
                        serde_json::Value::Null => {}
                    }
                }
                Ok(Self::List(out))
            }
            serde_json::Value::Object(_) => Err(KbError::NestedFrontmatterRejected {
                key: key.to_string(),
            }),
            serde_json::Value::Null => Ok(Self::String(String::new())),
        }
    }

    fn render_yaml_entry(&self, key: &str) -> String {
        match self {
            Self::Bool(b) => format!("{key}: {b}"),
            Self::String(s) => format!("{key}: {}", quote_yaml_scalar(s)),
            Self::List(items) => {
                if items.is_empty() {
                    format!("{key}: []")
                } else {
                    let mut lines = Vec::with_capacity(items.len() + 1);
                    lines.push(format!("{key}:"));
                    for item in items {
                        lines.push(format!("  - {}", quote_yaml_scalar(item)));
                    }
                    lines.join("\n")
                }
            }
        }
    }
}

fn quote_yaml_scalar(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let looks_numeric = !s.is_empty() && (s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok());
    let needs_quote = s.is_empty()
        || looks_numeric
        || s.starts_with(' ')
        || s.ends_with(' ')
        || s.ends_with(':')
        || s.contains(": ")
        || s.contains('#')
        || s.contains('\n')
        || s.contains('\r')
        || s.contains('\t')
        || s.starts_with('[')
        || s.starts_with('{')
        || s.starts_with('"')
        || s.starts_with('\'')
        || s.starts_with('*')
        || s.starts_with('&')
        || s.starts_with('!')
        || s.starts_with('%')
        || s.starts_with('@')
        || s.starts_with('`')
        || s.starts_with('-')
        || s.starts_with('?')
        || s.starts_with(':')
        || s.starts_with('>')
        || s.starts_with('|')
        || matches!(
            lower.as_str(),
            "true"
                | "false"
                | "null"
                | "yes"
                | "no"
                | "on"
                | "off"
                | "~"
                | ".nan"
                | ".inf"
                | "+.inf"
                | "-.inf"
        );
    if needs_quote {
        let escaped = s
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\t', "\\t");
        format!("\"{escaped}\"")
    } else {
        s.to_string()
    }
}

/// Losslessly patch flat YAML frontmatter preserving existing comments, blank lines, and key order.
pub fn patch_frontmatter_lossless(
    raw: &str,
    set_fields: &BTreeMap<String, FlatYamlValue>,
    unset_fields: &[String],
) -> KbResult<String> {
    for k in set_fields.keys() {
        if k.trim().is_empty() || k.contains(':') || k.contains('\n') || k.contains('\r') {
            return Err(KbError::BadRequest(format!(
                "invalid YAML frontmatter key `{k}`"
            )));
        }
    }

    let (yaml_opt, body) = split_frontmatter(raw);
    let existing_yaml = yaml_opt.unwrap_or("");

    // Parse existing YAML into ordered blocks (preserving comments, indented & 0-indented list values)
    let mut blocks: Vec<(Option<String>, String)> = Vec::new();
    let lines: Vec<&str> = existing_yaml.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || line.starts_with(' ')
            || line.starts_with('\t')
        {
            blocks.push((None, line.to_string()));
            i += 1;
            continue;
        }
        if let Some(colon_pos) = line.find(':') {
            let key = line[..colon_pos].trim().to_string();
            let after_colon = line[colon_pos + 1..].trim();
            let mut block_lines = vec![line.to_string()];
            i += 1;
            // Consume indented continuation lines (`  - foo`) AND 0-indented sequence items (`- foo`)
            while i < lines.len() {
                let next = lines[i];
                let is_indented = next.starts_with(' ') || next.starts_with('\t');
                let is_zero_indent_seq =
                    after_colon.is_empty() && (next.starts_with("- ") || next == "-");
                if is_indented || is_zero_indent_seq {
                    block_lines.push(next.to_string());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push((Some(key), block_lines.join("\n")));
        } else {
            blocks.push((None, line.to_string()));
            i += 1;
        }
    }

    let mut remaining_sets = set_fields.clone();
    let mut out_blocks = Vec::with_capacity(blocks.len() + remaining_sets.len());

    for (key_opt, text) in blocks {
        if let Some(key) = key_opt {
            if unset_fields.iter().any(|u| u == &key) {
                continue;
            }
            if let Some(new_val) = remaining_sets.remove(&key) {
                out_blocks.push(new_val.render_yaml_entry(&key));
            } else {
                out_blocks.push(text);
            }
        } else {
            out_blocks.push(text);
        }
    }

    for (key, val) in remaining_sets {
        if !unset_fields.iter().any(|u| u == &key) {
            out_blocks.push(val.render_yaml_entry(&key));
        }
    }

    let yaml_body = out_blocks.join("\n");
    let reconstructed = if yaml_body.trim().is_empty() {
        body.to_string()
    } else if body.is_empty() {
        format!("---\n{yaml_body}\n---\n")
    } else {
        format!("---\n{yaml_body}\n---\n{body}")
    };

    // Re-validate flat YAML invariant on output
    let _ = parse_frontmatter(&reconstructed)?;
    Ok(reconstructed)
}

/// Render a brand new flat frontmatter block from a `Frontmatter` struct.
pub fn render_frontmatter(fm: &Frontmatter) -> String {
    let mut map = BTreeMap::new();
    if let Some(v) = &fm.title {
        map.insert("title".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.doc_type {
        map.insert("type".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.authority_tier {
        map.insert(
            "authority_tier".to_string(),
            FlatYamlValue::String(v.clone()),
        );
    }
    if let Some(v) = &fm.status {
        map.insert("status".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.superseded_by {
        map.insert(
            "superseded_by".to_string(),
            FlatYamlValue::String(v.clone()),
        );
    }
    if let Some(v) = &fm.trust_tier {
        map.insert("trust_tier".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = fm.pinned {
        map.insert("pinned".to_string(), FlatYamlValue::Bool(v));
    }
    if let Some(v) = &fm.privacy {
        map.insert("privacy".to_string(), FlatYamlValue::String(v.clone()));
    }
    if !fm.tags.is_empty() {
        map.insert("tags".to_string(), FlatYamlValue::List(fm.tags.clone()));
    }
    if let Some(v) = &fm.valid_from {
        map.insert("valid_from".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.valid_until {
        map.insert("valid_until".to_string(), FlatYamlValue::String(v.clone()));
    }
    if !fm.supersedes.is_empty() {
        map.insert(
            "supersedes".to_string(),
            FlatYamlValue::List(fm.supersedes.clone()),
        );
    }
    if !fm.depends_on.is_empty() {
        map.insert(
            "depends_on".to_string(),
            FlatYamlValue::List(fm.depends_on.clone()),
        );
    }
    if !fm.applies_to.is_empty() {
        map.insert(
            "applies_to".to_string(),
            FlatYamlValue::List(fm.applies_to.clone()),
        );
    }
    if !fm.postmortem_of.is_empty() {
        map.insert(
            "postmortem_of".to_string(),
            FlatYamlValue::List(fm.postmortem_of.clone()),
        );
    }
    if !fm.cites.is_empty() {
        map.insert("cites".to_string(), FlatYamlValue::List(fm.cites.clone()));
    }
    if !fm.implements_policy.is_empty() {
        map.insert(
            "implements_policy".to_string(),
            FlatYamlValue::List(fm.implements_policy.clone()),
        );
    }
    if !fm.contradicts.is_empty() {
        map.insert(
            "contradicts".to_string(),
            FlatYamlValue::List(fm.contradicts.clone()),
        );
    }
    if let Some(v) = &fm.domain {
        map.insert("domain".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.scope {
        map.insert("scope".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.library {
        map.insert("library".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.version_range {
        map.insert(
            "version_range".to_string(),
            FlatYamlValue::String(v.clone()),
        );
    }
    if let Some(v) = &fm.source_url {
        map.insert("source_url".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.created {
        map.insert("created".to_string(), FlatYamlValue::String(v.clone()));
    }
    if let Some(v) = &fm.updated {
        map.insert("updated".to_string(), FlatYamlValue::String(v.clone()));
    }

    if map.is_empty() {
        return String::new();
    }
    // Canonical Obsidian-friendly key ordering (strictly NO `repo` field)
    let preferred_order = [
        "title",
        "type",
        "authority_tier",
        "status",
        "superseded_by",
        "trust_tier",
        "pinned",
        "privacy",
        "tags",
        "valid_from",
        "valid_until",
        "supersedes",
        "depends_on",
        "cites",
        "postmortem_of",
        "implements_policy",
        "contradicts",
        "applies_to",
        "domain",
        "scope",
        "library",
        "version_range",
        "source_url",
        "created",
        "updated",
    ];
    let mut lines = Vec::new();
    for key in preferred_order {
        if let Some(val) = map.remove(key) {
            lines.push(val.render_yaml_entry(key));
        }
    }
    for (k, v) in map {
        lines.push(v.render_yaml_entry(&k));
    }
    format!("---\n{}\n---\n", lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_patch_preserves_comments_and_order() {
        let doc = "---\n# Keep this comment\ntitle: Original Note\ntype: adr\nstatus: active\ntags:\n  - rust\n  - rag\n---\n\n# Heading\nBody text.\n";
        let mut set = BTreeMap::new();
        set.insert("status".into(), FlatYamlValue::String("deprecated".into()));
        set.insert(
            "valid_until".into(),
            FlatYamlValue::String("2026-12-08".into()),
        );
        let updated = patch_frontmatter_lossless(doc, &set, &["type".to_string()]).unwrap();
        assert!(updated.contains("# Keep this comment"));
        assert!(updated.contains("title: Original Note"));
        assert!(updated.contains("status: deprecated"));
        assert!(updated.contains("valid_until: 2026-12-08"));
        assert!(!updated.contains("type: adr"));
        assert!(updated.contains("# Heading\nBody text."));
    }

    #[test]
    fn rejects_nested_yaml_objects() {
        let doc = "---\ntitle: Bad\nmeta:\n  nested: true\n---\nBody\n";
        let err = parse_frontmatter(doc).unwrap_err();
        assert_eq!(err.code(), "INVALID_FRONTMATTER_NESTED");
    }

    #[test]
    fn lossless_patch_handles_zero_indented_lists_multiline_and_numeric_strings() {
        let doc = "---\ntitle: Original\ntags:\n- rust\n- rag\nstatus: active\n---\nBody\n";
        let mut set = BTreeMap::new();
        set.insert("title".into(), FlatYamlValue::String("Line1\nLine2".into()));
        set.insert("domain".into(), FlatYamlValue::String("42".into()));
        set.insert("source_url".into(), FlatYamlValue::String("True".into()));
        let updated = patch_frontmatter_lossless(doc, &set, &["tags".to_string()]).unwrap();
        assert!(!updated.contains("- rust"));
        assert!(!updated.contains("- rag"));
        let (fm, body) = parse_frontmatter(&updated).unwrap();
        assert_eq!(fm.title.as_deref(), Some("Line1\nLine2"));
        assert_eq!(fm.domain.as_deref(), Some("42"));
        assert_eq!(fm.source_url.as_deref(), Some("True"));
        assert!(fm.tags.is_empty());
        assert_eq!(body, "Body\n");
    }

    #[test]
    fn phase2_frontmatter_roundtrips_all_link_and_taxonomy_fields_without_repo() {
        let fm = Frontmatter {
            title: Some("Incident PM-042".into()),
            doc_type: Some("postmortem".into()),
            authority_tier: Some("operational_memory".into()),
            status: Some("superseded".into()),
            superseded_by: Some("wiki/pm-043.md".into()),
            pinned: Some(true),
            tags: vec!["outage".into(), "storage".into()],
            supersedes: vec!["[[pm-010]]".into()],
            depends_on: vec!["wiki/storage-spec.md".into()],
            applies_to: vec!["crates/kb-store/src/catalog_sqlite.rs".into()],
            postmortem_of: vec!["rfcs/rfc-09.md".into()],
            cites: vec!["adrs/adr-003.md#outbox".into()],
            implements_policy: vec!["policies/acid-policy.md".into()],
            contradicts: vec!["adrs/adr-001.md".into()],
            domain: Some("storage".into()),
            scope: Some("core".into()),
            library: Some("lancedb".into()),
            version_range: Some(">=0.41.0, <1.0.0".into()),
            ..Default::default()
        };

        let rendered = render_frontmatter(&fm);
        assert!(!rendered.contains("\nrepo:"));
        let (parsed, body) = parse_frontmatter(&format!("{rendered}\n# Body\n")).unwrap();
        assert_eq!(parsed, fm);
        assert_eq!(body, "\n# Body\n");

        // Verify scalar-or-list tolerance for flat YAML link fields
        let scalar_doc = "---\ntitle: Scalar Fields\npostmortem_of: rfcs/rfc-09.md\ncites: adrs/adr-003.md\nimplements_policy: policies/sec.md\ncontradicts: adrs/adr-001.md\napplies_to: crates/kb-core/**\nsuperseded_by: wiki/new.md\n---\nBody\n";
        let (scalar_fm, _) = parse_frontmatter(scalar_doc).unwrap();
        assert_eq!(scalar_fm.postmortem_of, vec!["rfcs/rfc-09.md"]);
        assert_eq!(scalar_fm.cites, vec!["adrs/adr-003.md"]);
        assert_eq!(scalar_fm.implements_policy, vec!["policies/sec.md"]);
        assert_eq!(scalar_fm.contradicts, vec!["adrs/adr-001.md"]);
        assert_eq!(scalar_fm.applies_to, vec!["crates/kb-core/**"]);
        assert_eq!(scalar_fm.superseded_by.as_deref(), Some("wiki/new.md"));
    }
}
