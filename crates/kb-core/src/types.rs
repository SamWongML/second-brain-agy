use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Immutable corpus classification used as vector partition key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorpusKind {
    Note,
    Paper,
}

impl CorpusKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Paper => "paper",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "paper" => Self::Paper,
            _ => Self::Note,
        }
    }
}

/// Execution caller context for defense-in-depth privacy and policy enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallerContext {
    McpAgent,
    LocalCli,
}

impl CallerContext {
    pub fn is_mcp_agent(self) -> bool {
        matches!(self, Self::McpAgent)
    }

    pub fn allows_local_only(self) -> bool {
        matches!(self, Self::LocalCli)
    }
}

/// Obsidian-native flat YAML `type` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DocType {
    #[default]
    Note,
    Adr,
    Spec,
    Source,
    Moc,
    Proposal,
}

impl DocType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Adr => "adr",
            Self::Spec => "spec",
            Self::Source => "source",
            Self::Moc => "moc",
            Self::Proposal => "proposal",
        }
    }
}

/// Lifecycle status of a vault document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DocStatus {
    #[default]
    Active,
    Proposed,
    Deprecated,
    Superseded,
}

impl DocStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Proposed => "proposed",
            Self::Deprecated => "deprecated",
            Self::Superseded => "superseded",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "proposed" => Self::Proposed,
            "deprecated" => Self::Deprecated,
            "superseded" => Self::Superseded,
            _ => Self::Active,
        }
    }
}

/// Provenance trust tier enforcing epistemic & prompt-injection boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    #[default]
    TrustedLocal,
    UntrustedExternal,
}

impl TrustTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TrustedLocal => "trusted_local",
            Self::UntrustedExternal => "untrusted_external",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "untrusted_external" | "untrusted-external" => Self::UntrustedExternal,
            _ => Self::TrustedLocal,
        }
    }
}

/// Privacy classification governing cloud egress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyLevel {
    #[default]
    Standard,
    LocalOnly,
}

impl PrivacyLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::LocalOnly => "local_only",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "local_only" | "local-only" | "localonly" => Self::LocalOnly,
            _ => Self::Standard,
        }
    }
}

/// Strictly flat Obsidian-native YAML frontmatter (100% compatible with Obsidian Properties UI).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frontmatter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub doc_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pinned: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub privacy: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_range: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated: Option<String>,
}

impl Frontmatter {
    pub fn effective_status(&self, rel_path: &str) -> DocStatus {
        if let Some(s) = &self.status {
            return DocStatus::parse(s);
        }
        let lower = rel_path
            .trim()
            .replace('\\', "/")
            .trim_start_matches("./")
            .to_ascii_lowercase();
        if lower.starts_with("proposed/") {
            DocStatus::Proposed
        } else {
            DocStatus::Active
        }
    }

    pub fn effective_trust(&self, rel_path: &str) -> TrustTier {
        if let Some(t) = &self.trust_tier {
            return TrustTier::parse(t);
        }
        let lower = rel_path
            .trim()
            .replace('\\', "/")
            .trim_start_matches("./")
            .to_ascii_lowercase();
        if lower.starts_with("raw/") || self.source_url.is_some() {
            TrustTier::UntrustedExternal
        } else {
            TrustTier::TrustedLocal
        }
    }

    pub fn effective_privacy(&self) -> PrivacyLevel {
        self.privacy
            .as_deref()
            .map(PrivacyLevel::parse)
            .unwrap_or(PrivacyLevel::Standard)
    }

    pub fn is_pinned(&self) -> bool {
        self.pinned.unwrap_or(false)
    }

    pub fn valid_from_epoch(&self) -> Option<i64> {
        self.valid_from.as_deref().and_then(parse_date_to_epoch)
    }

    pub fn valid_until_epoch(&self) -> Option<i64> {
        self.valid_until.as_deref().and_then(parse_date_to_epoch)
    }
}

/// Parse ISO-8601 date (`YYYY-MM-DD`) or RFC3339 timestamp into Unix epoch seconds.
pub fn parse_date_to_epoch(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.timestamp());
    }
    if let Ok(d) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc().timestamp());
    }
    None
}

/// Fixed 10-verb closed-schema relation ontology for selective claim extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationPredicate {
    Uses,
    Implements,
    DependsOn,
    Supersedes,
    Contradicts,
    Cites,
    Extends,
    Mitigates,
    Causes,
    ComparesTo,
}

impl RelationPredicate {
    pub const ALL: &'static [Self] = &[
        Self::Uses,
        Self::Implements,
        Self::DependsOn,
        Self::Supersedes,
        Self::Contradicts,
        Self::Cites,
        Self::Extends,
        Self::Mitigates,
        Self::Causes,
        Self::ComparesTo,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Uses => "uses",
            Self::Implements => "implements",
            Self::DependsOn => "depends_on",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
            Self::Cites => "cites",
            Self::Extends => "extends",
            Self::Mitigates => "mitigates",
            Self::Causes => "causes",
            Self::ComparesTo => "compares_to",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uses" => Some(Self::Uses),
            "implements" => Some(Self::Implements),
            "depends_on" | "depends on" => Some(Self::DependsOn),
            "supersedes" => Some(Self::Supersedes),
            "contradicts" => Some(Self::Contradicts),
            "cites" => Some(Self::Cites),
            "extends" => Some(Self::Extends),
            "mitigates" => Some(Self::Mitigates),
            "causes" => Some(Self::Causes),
            "compares_to" | "compares to" => Some(Self::ComparesTo),
            _ => None,
        }
    }
}

/// Deterministic claim key: `sha256(source_path:norm(subject)|predicate|norm(object))`.
pub fn claim_deterministic_key(
    source_path: &str,
    subject: &str,
    predicate: RelationPredicate,
    object: &str,
) -> String {
    let norm = |s: &str| {
        s.trim()
            .to_ascii_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let payload = format!(
        "{}:{}|{}|{}",
        source_path.trim(),
        norm(subject),
        predicate.as_str(),
        norm(object)
    );
    let digest = Sha256::digest(payload.as_bytes());
    hex::encode(digest)
}

/// Extracted or canonical claim triple with provenance and confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimTriple {
    pub claim_key: String,
    pub source_path: String,
    pub chunk_id: Option<String>,
    pub subject: String,
    pub predicate: RelationPredicate,
    pub object: String,
    pub confidence: f32,
    pub canonical: bool,
    pub evidence_span: Option<String>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
}

/// Human reindex-safe overrides stored in Git-tracked `wiki/_graph_overrides.yaml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphOverrides {
    #[serde(default)]
    pub suppress: Vec<String>,
    #[serde(default)]
    pub aliases: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub overrides: Vec<GraphOverrideClaim>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphOverrideClaim {
    pub source_path: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    #[serde(default = "default_override_weight")]
    pub confidence: f32,
}

fn default_override_weight() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadingNode {
    pub level: u8,
    pub title: String,
    pub disambiguated_path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub token_estimate: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinCallout {
    pub kind: String,
    pub line_start: usize,
    pub line_end: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoFenceSpan {
    pub byte_start: usize,
    pub byte_end: usize,
    pub line_start: usize,
    pub line_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WikilinkRef {
    pub target: String,
    pub alias: Option<String>,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRecord {
    pub doc_id: String,
    pub rel_path: String,
    pub title: String,
    pub corpus_kind: CorpusKind,
    pub doc_type: String,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub pinned: bool,
    pub privacy: PrivacyLevel,
    pub tags: Vec<String>,
    pub domain: Option<String>,
    pub scope: Option<String>,
    pub library: Option<String>,
    pub version_range: Option<String>,
    pub source_url: Option<String>,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub supersedes: Vec<String>,
    pub content_hash: String,
    pub token_count: usize,
    pub l0_abstract: String,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub corpus_kind: CorpusKind,
    pub section_path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub title_headings_tags: String,
    pub ident_tokens: String,
    pub prose: String,
    pub content_hash: String,
    pub token_count: usize,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub privacy: PrivacyLevel,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    #[serde(default)]
    pub is_atomic_block: bool,
    pub is_pinned_callout: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QueryMode {
    #[default]
    Auto,
    Lexical,
    Hybrid,
    Tree,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReadView {
    #[default]
    Snippet,
    Toc,
    Full,
    Frontmatter,
    Claims,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalConflict {
    pub path: String,
    pub status: String,
    pub superseded_by: Option<String>,
    pub valid_until: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierPprNode {
    pub node_id: String,
    pub label: String,
    pub path: Option<String>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierTocStub {
    pub path: String,
    pub token_count: usize,
    pub top_headings: Vec<String>,
}

/// Compact frontier handles returned so the outer coding agent drives hops 3–4 cleanly.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrontierHandles {
    pub ppr_next: Vec<FrontierPprNode>,
    pub l1_toc: Vec<FrontierTocStub>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryHit {
    pub chunk_id: String,
    pub doc_id: String,
    pub path: String,
    pub section: String,
    pub line_start: usize,
    pub line_end: usize,
    pub score: f32,
    pub disclosure_level: String,
    pub l0_abstract: String,
    pub content: String,
    pub trust_tier: String,
    pub status: String,
    pub hash: String,
    pub bimodal_variance: Option<f32>,
    pub quarantined: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryMeta {
    pub tier: String,
    pub reranker: String,
    pub cloud_rtts: u8,
    pub confidence_calibrated: bool,
    pub vec_pending_docs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded: Option<String>,
    pub latency_ms: u64,
    pub token_budget_used: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub hits: Vec<QueryHit>,
    pub conflicts: Vec<TemporalConflict>,
    pub frontier: FrontierHandles,
    pub meta: QueryMeta,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_effective_trust_fails_closed_for_raw_notes_without_source_url() {
        let fm = Frontmatter::default();
        assert_eq!(
            fm.effective_trust("raw/unverified-note.md"),
            TrustTier::UntrustedExternal
        );
        assert_eq!(fm.effective_trust("wiki/note.md"), TrustTier::TrustedLocal);

        let fm_with_url = Frontmatter {
            source_url: Some("https://example.com/article".into()),
            ..Default::default()
        };
        assert_eq!(
            fm_with_url.effective_trust("wiki/imported.md"),
            TrustTier::UntrustedExternal
        );

        let fm_explicit = Frontmatter {
            trust_tier: Some("trusted_local".into()),
            ..Default::default()
        };
        assert_eq!(
            fm_explicit.effective_trust("raw/curated.md"),
            TrustTier::TrustedLocal
        );
    }

    #[test]
    fn frontmatter_effective_trust_and_status_match_raw_and_proposed_case_insensitively() {
        let fm = Frontmatter::default();

        for raw_path in [
            "RAW/untrusted.md",
            "Raw/note.md",
            "./RAW/untrusted.md",
            "RAW\\untrusted.md",
        ] {
            assert_eq!(
                fm.effective_trust(raw_path),
                TrustTier::UntrustedExternal,
                "expected `{raw_path}` to default to UntrustedExternal"
            );
        }
        assert_eq!(
            fm.effective_trust("raw-notes/note.md"),
            TrustTier::TrustedLocal
        );

        for proposed_path in [
            "PROPOSED/draft.md",
            "Proposed/idea.md",
            "./PROPOSED/draft.md",
            "PROPOSED\\draft.md",
            "proposed/spec.md",
        ] {
            assert_eq!(
                fm.effective_status(proposed_path),
                DocStatus::Proposed,
                "expected `{proposed_path}` to default to Proposed"
            );
        }
        assert_eq!(fm.effective_status("wiki/active.md"), DocStatus::Active);
        assert_eq!(
            fm.effective_status("proposed-archive/old.md"),
            DocStatus::Active
        );

        let fm_explicit_status = Frontmatter {
            status: Some("active".into()),
            ..Default::default()
        };
        assert_eq!(
            fm_explicit_status.effective_status("PROPOSED/draft.md"),
            DocStatus::Active
        );
    }
}
