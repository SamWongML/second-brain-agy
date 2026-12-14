//! Deterministic graph overrides, canonical claim parsing, and Markdown/frontmatter link helpers.
//!
//! Provides 100% deterministic structural link extraction (`[[wikilinks]]`, standard Markdown `[label](path.md#anchor)`,
//! frontmatter `supersedes` / `depends_on` / `postmortem_of` / `cites` / `implements_policy` /
//! `contradicts`), canonical `wiki/claims/*.md` parsing, and reindex-safe `wiki/_graph_overrides.yaml`.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;

use kb_core::{
    ClaimTriple, FlatYamlValue, Frontmatter, GraphOverrides, RelationPredicate,
    claim_deterministic_key,
};
use regex::Regex;
use serde::{Deserialize, Serialize};

/// Deterministic link edge kinds extracted from Markdown and YAML frontmatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeterministicLinkKind {
    Wikilink,
    MarkdownLink,
    Supersedes,
    DependsOn,
    Cites,
    PostmortemOf,
    ImplementsPolicy,
    Contradicts,
}

impl DeterministicLinkKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wikilink => "wikilink",
            Self::MarkdownLink => "markdown_link",
            Self::Supersedes => "supersedes",
            Self::DependsOn => "depends_on",
            Self::Cites => "cites",
            Self::PostmortemOf => "postmortem_of",
            Self::ImplementsPolicy => "implements_policy",
            Self::Contradicts => "contradicts",
        }
    }
}

/// Deterministic document-to-document link extracted from frontmatter or Markdown prose.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeterministicLink {
    pub source_path: String,
    pub target_key: String,
    pub kind: DeterministicLinkKind,
    pub anchor: Option<String>,
}

static WIKILINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[\[([^\[\]\n]+)\]\]").expect("valid wikilink regex"));
static MD_LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"!?\[[^\]\n]*\]\(([^)\s]+)(?:\s+[^)]*)?\)").expect("valid md link regex")
});

/// Extract deterministic document links from typed [`Frontmatter`] and Markdown body,
/// skipping fenced code blocks and inline backtick code spans.
pub fn extract_deterministic_links(
    source_path: &str,
    frontmatter: &Frontmatter,
    body: &str,
) -> Vec<DeterministicLink> {
    extract_deterministic_links_with_fields(source_path, frontmatter, None, body)
}

/// Extract deterministic document links from typed [`Frontmatter`], optional extra flat YAML
/// frontmatter fields (`cites`, `postmortem_of`, `implements_policy`, `contradicts`,
/// `superseded_by`), and Markdown body.
pub fn extract_deterministic_links_with_fields(
    source_path: &str,
    frontmatter: &Frontmatter,
    extra_fields: Option<&BTreeMap<String, FlatYamlValue>>,
    body: &str,
) -> Vec<DeterministicLink> {
    let mut seen: HashSet<(String, DeterministicLinkKind, Option<String>)> = HashSet::new();
    let mut links = Vec::new();

    let mut push_link = |raw_target: &str, kind: DeterministicLinkKind| {
        if let Some((target_key, anchor)) = normalize_link_target(raw_target)
            && !target_key.is_empty()
            && seen.insert((target_key.clone(), kind, anchor.clone()))
        {
            links.push(DeterministicLink {
                source_path: source_path.to_string(),
                target_key,
                kind,
                anchor,
            });
        }
    };

    // 1. Structured frontmatter edges
    for target in &frontmatter.supersedes {
        push_link(target, DeterministicLinkKind::Supersedes);
    }
    for target in &frontmatter.depends_on {
        push_link(target, DeterministicLinkKind::DependsOn);
    }
    if let Some(fields) = extra_fields {
        for (field, kind) in [
            ("superseded_by", DeterministicLinkKind::Cites),
            ("cites", DeterministicLinkKind::Cites),
            ("postmortem_of", DeterministicLinkKind::PostmortemOf),
            ("implements_policy", DeterministicLinkKind::ImplementsPolicy),
            ("contradicts", DeterministicLinkKind::Contradicts),
        ] {
            if let Some(val) = fields.get(field) {
                for target in flat_yaml_targets(val) {
                    push_link(&target, kind);
                }
            }
        }
    }

    // 2. Body `[[wikilinks]]` and relative Markdown `[label](path.md#anchor)` links
    let mut in_fence = false;
    let mut fence_char = b'`';
    for line in body.lines() {
        let trimmed = line.trim_start();
        if !in_fence && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            in_fence = true;
            fence_char = trimmed.as_bytes()[0];
            continue;
        } else if in_fence {
            let cnt = trimmed.bytes().take_while(|&b| b == fence_char).count();
            if cnt >= 3 && trimmed[cnt..].trim().is_empty() {
                in_fence = false;
            }
            continue;
        }

        let cleaned = strip_inline_code(line);
        for cap in WIKILINK_RE.captures_iter(&cleaned) {
            let inner = cap[1].split('|').next().unwrap_or("").trim();
            push_link(inner, DeterministicLinkKind::Wikilink);
        }
        for cap in MD_LINK_RE.captures_iter(&cleaned) {
            let full = cap.get(0).map(|m| m.as_str()).unwrap_or("");
            // Skip embedded image syntax `![alt](assets/img.png)`
            if full.starts_with('!') {
                continue;
            }
            let raw_url = cap[1].trim().trim_matches('<').trim_matches('>');
            if is_external_or_anchor_only(raw_url) {
                continue;
            }
            push_link(raw_url, DeterministicLinkKind::MarkdownLink);
        }
    }

    links
}

fn flat_yaml_targets(val: &FlatYamlValue) -> Vec<String> {
    match val {
        FlatYamlValue::String(s) => vec![s.clone()],
        FlatYamlValue::List(items) => items.clone(),
        _ => Vec::new(),
    }
}

fn is_external_or_anchor_only(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    raw.is_empty()
        || raw.starts_with('#')
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:")
        || lower.starts_with("tel:")
        || lower.starts_with("data:")
        || lower.starts_with("javascript:")
}

fn normalize_link_target(raw: &str) -> Option<(String, Option<String>)> {
    let trimmed = raw
        .trim()
        .trim_start_matches("[[")
        .trim_end_matches("]]")
        .split('|')
        .next()
        .unwrap_or("")
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let (path_part, anchor) = match trimmed.split_once('#') {
        Some((p, a)) => (
            p.trim(),
            (!a.trim().is_empty()).then(|| a.trim().to_string()),
        ),
        None => (trimmed, None),
    };
    let clean_path = path_part
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string();
    if clean_path.is_empty() {
        return None;
    }
    Some((clean_path, anchor))
}

fn strip_inline_code(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_code = false;
    for ch in line.chars() {
        if ch == '`' {
            in_code = !in_code;
        } else if !in_code {
            out.push(ch);
        }
    }
    out
}

/// Parse canonical human-curated claims in `wiki/claims/*.md` (lines formatted as
/// `- Subject | predicate | Object`) at canonical weight 1.0, skipping fenced code blocks.
pub fn parse_canonical_claims_markdown(
    rel_path: &str,
    body: &str,
    valid_from_epoch: Option<i64>,
    valid_until_epoch: Option<i64>,
) -> Vec<ClaimTriple> {
    let mut out = Vec::new();
    let mut in_fence = false;
    let mut fence_char = b'`';
    for line in body.lines() {
        let trimmed = line.trim_start();
        if !in_fence && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            in_fence = true;
            fence_char = trimmed.as_bytes()[0];
            continue;
        } else if in_fence {
            let cnt = trimmed.bytes().take_while(|&b| b == fence_char).count();
            if cnt >= 3 && trimmed[cnt..].trim().is_empty() {
                in_fence = false;
            }
            continue;
        }

        let t = line
            .trim()
            .trim_start_matches('-')
            .trim_start_matches('*')
            .trim();
        let parts: Vec<&str> = t.split('|').map(str::trim).collect();
        if parts.len() == 3
            && let Some(pred) = RelationPredicate::parse(parts[1])
            && !parts[0].is_empty()
            && !parts[2].is_empty()
        {
            let key = claim_deterministic_key(rel_path, parts[0], pred, parts[2]);
            out.push(ClaimTriple {
                claim_key: key,
                source_path: rel_path.to_string(),
                chunk_id: None,
                subject: parts[0].to_string(),
                predicate: pred,
                object: parts[2].to_string(),
                confidence: 1.0,
                canonical: true,
                evidence_span: Some(t.to_string()),
                valid_from_epoch,
                valid_until_epoch,
            });
        }
    }
    out
}

/// Load Git-tracked `wiki/_graph_overrides.yaml` so index rebuilds lose ZERO human graph edits.
pub fn load_graph_overrides(path: &Path) -> GraphOverrides {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return GraphOverrides::default();
    };
    serde_yaml_bw::from_str(&raw).unwrap_or_default()
}

/// Apply suppressions, entity aliases, and human overrides from `wiki/_graph_overrides.yaml`.
pub fn apply_graph_overrides(
    claims: Vec<ClaimTriple>,
    overrides: &GraphOverrides,
    source_path: &str,
) -> Vec<ClaimTriple> {
    let suppressed: HashSet<&str> = overrides.suppress.iter().map(String::as_str).collect();
    let alias_of = |name: &str| -> String {
        overrides
            .aliases
            .get(name)
            .or_else(|| overrides.aliases.get(&name.to_ascii_lowercase()))
            .cloned()
            .unwrap_or_else(|| name.to_string())
    };

    let mut seen = HashSet::new();
    let mut out: Vec<ClaimTriple> = Vec::new();
    for mut c in claims {
        if suppressed.contains(c.claim_key.as_str()) {
            continue;
        }
        c.subject = alias_of(&c.subject);
        c.object = alias_of(&c.object);
        c.claim_key = claim_deterministic_key(&c.source_path, &c.subject, c.predicate, &c.object);
        if suppressed.contains(c.claim_key.as_str()) {
            continue;
        }
        if seen.insert(c.claim_key.clone()) {
            out.push(c);
        }
    }

    for ov in &overrides.overrides {
        if ov.source_path == source_path
            && let Some(pred) = RelationPredicate::parse(&ov.predicate)
        {
            let subj = alias_of(&ov.subject);
            let obj = alias_of(&ov.object);
            let key = claim_deterministic_key(source_path, &subj, pred, &obj);
            if !suppressed.contains(key.as_str()) && seen.insert(key.clone()) {
                out.push(ClaimTriple {
                    claim_key: key,
                    source_path: source_path.to_string(),
                    chunk_id: None,
                    subject: subj,
                    predicate: pred,
                    object: obj,
                    confidence: ov.confidence.clamp(0.1, 1.0),
                    canonical: true,
                    evidence_span: Some("wiki/_graph_overrides.yaml".to_string()),
                    valid_from_epoch: None,
                    valid_until_epoch: None,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kb_core::GraphOverrideClaim;

    #[test]
    fn extracts_wikilinks_markdown_links_and_frontmatter_edges_skipping_code() {
        let mut fm = Frontmatter::default();
        fm.supersedes.push("[[adr-012]]".into());
        fm.depends_on.push("wiki/storage-policy.md".into());

        let mut extra = BTreeMap::new();
        extra.insert(
            "postmortem_of".into(),
            FlatYamlValue::String("incidents/inc-42.md".into()),
        );
        extra.insert(
            "cites".into(),
            FlatYamlValue::List(vec!["rfcs/rfc-09.md#design".into()]),
        );

        let body = r#"
See [[adr-089|ADR 89]] and [LanceDB Spec](./specs/lancedb.md#outbox).
External [docs](https://example.com) and image ![arch](assets/arch.png) are ignored.
Inline `[[not-a-link]]` and `[nope](fake.md)` are ignored.

```markdown
[[fenced-link]]
[also-fenced](ignored.md)
```
"#;
        let links =
            extract_deterministic_links_with_fields("wiki/adr-090.md", &fm, Some(&extra), body);
        assert!(
            links
                .iter()
                .any(|l| l.target_key == "adr-012" && l.kind == DeterministicLinkKind::Supersedes)
        );
        assert!(
            links
                .iter()
                .any(|l| l.target_key == "wiki/storage-policy.md"
                    && l.kind == DeterministicLinkKind::DependsOn)
        );
        assert!(links.iter().any(|l| l.target_key == "incidents/inc-42.md"
            && l.kind == DeterministicLinkKind::PostmortemOf));
        assert!(links.iter().any(|l| l.target_key == "rfcs/rfc-09.md"
            && l.anchor.as_deref() == Some("design")
            && l.kind == DeterministicLinkKind::Cites));
        assert!(
            links
                .iter()
                .any(|l| l.target_key == "adr-089" && l.kind == DeterministicLinkKind::Wikilink)
        );
        assert!(links.iter().any(|l| l.target_key == "specs/lancedb.md"
            && l.anchor.as_deref() == Some("outbox")
            && l.kind == DeterministicLinkKind::MarkdownLink));
        assert!(!links.iter().any(|l| {
            l.target_key.contains("fenced")
                || l.target_key.contains("not-a-link")
                || l.target_key.contains("fake.md")
                || l.target_key.contains("arch.png")
                || l.target_key.contains("example.com")
        }));
    }

    #[test]
    fn canonical_claims_and_graph_overrides_survive_rebuild() {
        let md = r#"
- LanceDB | uses | IVF_RQ
```
- Fake | uses | Ignored
```
- SQLite | mitigates | DualStoreDrift
"#;
        let claims = parse_canonical_claims_markdown("wiki/claims/storage.md", md, None, None);
        assert_eq!(claims.len(), 2);

        let mut ov = GraphOverrides::default();
        ov.suppress.push(claims[1].claim_key.clone());
        ov.aliases.insert("IVF_RQ".into(), "RaBitQ".into());
        ov.overrides.push(GraphOverrideClaim {
            source_path: "wiki/claims/storage.md".into(),
            subject: "ADR-003".into(),
            predicate: "supersedes".into(),
            object: "ADR-001".into(),
            confidence: 1.0,
        });

        let applied = apply_graph_overrides(claims, &ov, "wiki/claims/storage.md");
        assert_eq!(applied.len(), 2);
        assert_eq!(applied[0].object, "RaBitQ");
        assert_eq!(applied[1].subject, "ADR-003");
    }
}
