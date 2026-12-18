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
    Rfc,
    Guideline,
    Spec,
    Postmortem,
    Runbook,
    Reference,
    Source,
    Moc,
    Proposal,
}

impl DocType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Adr => "adr",
            Self::Rfc => "rfc",
            Self::Guideline => "guideline",
            Self::Spec => "spec",
            Self::Postmortem => "postmortem",
            Self::Runbook => "runbook",
            Self::Reference => "reference",
            Self::Source => "source",
            Self::Moc => "moc",
            Self::Proposal => "proposal",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "adr" => Self::Adr,
            "rfc" => Self::Rfc,
            "guideline" | "policy" | "standard" => Self::Guideline,
            "spec" | "architecture_spec" => Self::Spec,
            "postmortem" | "incident" => Self::Postmortem,
            "runbook" | "playbook" => Self::Runbook,
            "reference" | "doc" | "docs" => Self::Reference,
            "source" => Self::Source,
            "moc" => Self::Moc,
            "proposal" => Self::Proposal,
            _ => Self::Note,
        }
    }
}

/// Authority hierarchy used for retrieval priors, `kb://standards/hot-core`, and `authority_min` filtering.
///
/// Ordered strictly from lowest (`Scratch`) to highest (`CanonicalStandard`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityTier {
    #[default]
    Scratch,
    ExternalDoc,
    OperationalMemory,
    ArchitectureSpec,
    DecisionRecord,
    CanonicalStandard,
}

impl AuthorityTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Scratch => "scratch",
            Self::ExternalDoc => "external_doc",
            Self::OperationalMemory => "operational_memory",
            Self::ArchitectureSpec => "architecture_spec",
            Self::DecisionRecord => "decision_record",
            Self::CanonicalStandard => "canonical_standard",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "canonical_standard" | "canonical-standard" | "standard" => Self::CanonicalStandard,
            "decision_record" | "decision-record" | "adr" => Self::DecisionRecord,
            "architecture_spec" | "architecture-spec" | "spec" | "rfc" => Self::ArchitectureSpec,
            "operational_memory" | "operational-memory" | "postmortem" | "runbook" => {
                Self::OperationalMemory
            }
            "external_doc" | "external-doc" | "reference" | "source" => Self::ExternalDoc,
            _ => Self::Scratch,
        }
    }

    /// Infer a default authority tier from document type, trust tier, and pinned status.
    pub fn infer(doc_type: &str, trust_tier: TrustTier, pinned: bool) -> Self {
        if trust_tier == TrustTier::UntrustedExternal {
            return Self::ExternalDoc;
        }
        if pinned {
            return Self::CanonicalStandard;
        }
        match DocType::parse(doc_type) {
            DocType::Guideline => Self::CanonicalStandard,
            DocType::Adr => Self::DecisionRecord,
            DocType::Rfc | DocType::Spec => Self::ArchitectureSpec,
            DocType::Postmortem | DocType::Runbook => Self::OperationalMemory,
            DocType::Reference | DocType::Source => Self::ExternalDoc,
            DocType::Note | DocType::Moc | DocType::Proposal => Self::Scratch,
        }
    }

    /// Small deterministic ranking prior boost applied in retrieval Stage 3.
    pub fn prior_boost(&self) -> f32 {
        match self {
            Self::CanonicalStandard => 0.08,
            Self::DecisionRecord => 0.05,
            Self::ArchitectureSpec => 0.03,
            Self::OperationalMemory => 0.02,
            Self::ExternalDoc => 0.0,
            Self::Scratch => -0.01,
        }
    }
}

/// Calibrated CRAG (Corrective RAG) retrieval confidence verdict.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum CragVerdict {
    #[default]
    None,
    Low,
    Medium,
    High,
}

impl CragVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
            Self::None => "none",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "high" => Self::High,
            "medium" => Self::Medium,
            "low" => Self::Low,
            _ => Self::None,
        }
    }

    pub fn is_weak(self) -> bool {
        matches!(self, Self::Low | Self::None)
    }
}

/// Integer-packed inclusive semver bounds (`major * 1_000_000 + minor * 1_000 + patch`)
/// used as a sound superset pre-filter in LanceDB / DataFusion SQL `WHERE` clauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VersionBounds {
    pub version_min_num: i64,
    pub version_max_num: i64,
}

impl VersionBounds {
    pub const fn new(version_min_num: i64, version_max_num: i64) -> Self {
        Self {
            version_min_num,
            version_max_num,
        }
    }

    pub const fn unbounded() -> Self {
        Self {
            version_min_num: 0,
            version_max_num: i64::MAX,
        }
    }

    pub const fn contains(&self, version_num: i64) -> bool {
        self.version_min_num <= version_num && version_num <= self.version_max_num
    }

    pub const fn is_empty(&self) -> bool {
        self.version_min_num > self.version_max_num
    }
}

/// Domain-agnostic document taxonomy & semver metadata attached to catalog records and search rows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocTaxonomy {
    pub doc_type: String,
    pub authority_tier: AuthorityTier,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_range: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_bounds: Option<VersionBounds>,
}

/// Target LanceDB table family referenced by a standalone `lance_outbox` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxTableKind {
    ChunksFts,
    ChunksVec,
    ClaimsVec,
    VisualPages,
}

impl OutboxTableKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ChunksFts => "chunks_fts",
            Self::ChunksVec => "chunks_vec",
            Self::ClaimsVec => "claims_vec",
            Self::VisualPages => "visual_pages",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "chunks_fts" => Some(Self::ChunksFts),
            "chunks_vec" => Some(Self::ChunksVec),
            "claims_vec" => Some(Self::ClaimsVec),
            "visual_pages" => Some(Self::VisualPages),
            _ => None,
        }
    }
}

/// Idempotent mutation operation recorded inside SQLite WAL `lance_outbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxOp {
    Upsert,
    Delete,
    UpdatePrivacy,
}

impl OutboxOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Upsert => "upsert",
            Self::Delete => "delete",
            Self::UpdatePrivacy => "update_privacy",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "upsert" => Some(Self::Upsert),
            "delete" => Some(Self::Delete),
            "update_privacy" => Some(Self::UpdatePrivacy),
            _ => None,
        }
    }
}

/// Standalone non-cascading transactional outbox entry synchronizing SQLite WAL → Embedded LanceDB.
///
/// `chunk_hash` is verified against `chunks_manifest.chunk_hash` before embedding/upserting so
/// superseded edits from rapid file saves are safely skipped (Guardrail #1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanceOutboxEntry {
    pub outbox_id: i64,
    pub table_kind: OutboxTableKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_space_id: Option<String>,
    pub target_id: String,
    pub doc_id: String,
    pub op: OutboxOp,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_hash: Option<String>,
    pub enqueued_at: i64,
    pub attempts: u32,
}

/// Classification of pre-materialized conflicts stored in `temporal_conflicts_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalConflictKind {
    ActiveSupersedesActive,
    OverlappingVersionPolicy,
    DetectedContradiction,
}

impl TemporalConflictKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ActiveSupersedesActive => "active_supersedes_active",
            Self::OverlappingVersionPolicy => "overlapping_version_policy",
            Self::DetectedContradiction => "detected_contradiction",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "active_supersedes_active" => Some(Self::ActiveSupersedesActive),
            "overlapping_version_policy" => Some(Self::OverlappingVersionPolicy),
            "detected_contradiction" => Some(Self::DetectedContradiction),
            _ => None,
        }
    }
}

/// Pre-materialized conflict entry cached in SQLite `temporal_conflicts_cache` for O(1) query-time lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedTemporalConflict {
    pub conflict_id: String,
    pub doc_a_id: String,
    pub doc_b_id: String,
    pub conflict_kind: TemporalConflictKind,
    pub summary: String,
    pub privacy_scope: PrivacyLevel,
    pub detected_at: i64,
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

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, SeqAccess, Visitor};
    use std::fmt;

    struct StringOrVecVisitor;

    impl<'de> Visitor<'de> for StringOrVecVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string or a sequence of strings")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(elem) = seq.next_element::<Option<String>>()? {
                if let Some(s) = elem {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_string());
                    }
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(StringOrVecVisitor)
}

fn deserialize_opt_string_or_first<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, SeqAccess, Visitor};
    use std::fmt;

    struct OptStringOrFirstVisitor;

    impl<'de> Visitor<'de> for OptStringOrFirstVisitor {
        type Value = Option<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("null, a string, or a sequence of strings")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            deserializer.deserialize_any(self)
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut first = None;
            while let Some(elem) = seq.next_element::<Option<String>>()? {
                if first.is_none()
                    && let Some(s) = elem
                {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        first = Some(trimmed.to_string());
                    }
                }
            }
            Ok(first)
        }
    }

    deserializer.deserialize_any(OptStringOrFirstVisitor)
}

/// Strictly flat Obsidian-native YAML frontmatter (100% compatible with Obsidian Properties UI).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frontmatter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub doc_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub authority_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_opt_string_or_first",
        skip_serializing_if = "Option::is_none"
    )]
    pub superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pinned: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub privacy: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub supersedes: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub depends_on: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub applies_to: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub postmortem_of: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub cites: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub implements_policy: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub contradicts: Vec<String>,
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

    pub fn effective_authority_tier(&self, rel_path: &str) -> AuthorityTier {
        let trust = self.effective_trust(rel_path);
        // Fail-closed prompt-injection guard: untrusted external content can never self-elevate.
        if trust == TrustTier::UntrustedExternal {
            return AuthorityTier::ExternalDoc;
        }
        if let Some(raw_tier) = self.authority_tier.as_deref() {
            let trimmed = raw_tier.trim();
            if !trimmed.is_empty() {
                return AuthorityTier::parse(trimmed);
            }
        }
        let doc_type = self.doc_type.as_deref().unwrap_or("note");
        AuthorityTier::infer(doc_type, trust, self.is_pinned())
    }

    /// Derive normalized document taxonomy and integer-packed semver bounds (when `version_range` parses cleanly).
    pub fn taxonomy(&self, rel_path: &str) -> DocTaxonomy {
        let version_bounds = self
            .version_range
            .as_deref()
            .and_then(|raw| crate::taxonomy::version_range_bounds(raw).ok());
        DocTaxonomy {
            doc_type: self.doc_type.clone().unwrap_or_else(|| "note".to_string()),
            authority_tier: self.effective_authority_tier(rel_path),
            domain: self
                .domain
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            scope: self
                .scope
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            library: self
                .library
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            version_range: self.version_range.clone(),
            version_bounds,
        }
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WikilinkRef {
    pub target: String,
    pub alias: Option<String>,
    pub line: usize,
}

/// Standard Markdown relative vault link `[label](target.md#anchor)` extracted via `pulldown-cmark`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownLinkRef {
    pub target: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor: Option<String>,
    pub label: String,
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

impl DocumentRecord {
    pub fn effective_authority_tier(&self) -> AuthorityTier {
        AuthorityTier::infer(&self.doc_type, self.trust_tier, self.pinned)
    }

    pub fn taxonomy(&self) -> DocTaxonomy {
        let version_bounds = self
            .version_range
            .as_deref()
            .and_then(|raw| crate::taxonomy::version_range_bounds(raw).ok());
        DocTaxonomy {
            doc_type: self.doc_type.clone(),
            authority_tier: self.effective_authority_tier(),
            domain: self
                .domain
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            scope: self
                .scope
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            library: self
                .library
                .as_deref()
                .and_then(crate::taxonomy::normalize_taxonomy_slug),
            version_range: self.version_range.clone(),
            version_bounds,
        }
    }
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
    Section,
    Lines,
    Toc,
    Full,
    Frontmatter,
    Claims,
    VisualPage,
}

impl ReadView {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Snippet => "snippet",
            Self::Section => "section",
            Self::Lines => "lines",
            Self::Toc => "toc",
            Self::Full => "full",
            Self::Frontmatter => "frontmatter",
            Self::Claims => "claims",
            Self::VisualPage => "visual_page",
        }
    }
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

    #[test]
    fn phase1_types_ordering_serde_and_taxonomy_derivation() {
        assert!(AuthorityTier::Scratch < AuthorityTier::ExternalDoc);
        assert!(AuthorityTier::ExternalDoc < AuthorityTier::OperationalMemory);
        assert!(AuthorityTier::OperationalMemory < AuthorityTier::ArchitectureSpec);
        assert!(AuthorityTier::ArchitectureSpec < AuthorityTier::DecisionRecord);
        assert!(AuthorityTier::DecisionRecord < AuthorityTier::CanonicalStandard);

        assert_eq!(
            AuthorityTier::infer("adr", TrustTier::TrustedLocal, false),
            AuthorityTier::DecisionRecord
        );
        assert_eq!(
            AuthorityTier::infer("note", TrustTier::TrustedLocal, true),
            AuthorityTier::CanonicalStandard
        );
        assert_eq!(
            AuthorityTier::infer("adr", TrustTier::UntrustedExternal, true),
            AuthorityTier::ExternalDoc
        );

        assert!(CragVerdict::None < CragVerdict::Low);
        assert!(CragVerdict::Low < CragVerdict::Medium);
        assert!(CragVerdict::Medium < CragVerdict::High);
        assert!(CragVerdict::None.is_weak());
        assert!(CragVerdict::Low.is_weak());
        assert!(!CragVerdict::Medium.is_weak());
        assert!(!CragVerdict::High.is_weak());

        let outbox = LanceOutboxEntry {
            outbox_id: 42,
            table_kind: OutboxTableKind::ChunksVec,
            embedding_space_id: Some("qwen3_06b_mrl512".into()),
            target_id: "chunk-1".into(),
            doc_id: "doc-1".into(),
            op: OutboxOp::Upsert,
            chunk_hash: Some("deadbeef".into()),
            enqueued_at: 1_700_000_000,
            attempts: 0,
        };
        let encoded = serde_json::to_string(&outbox).unwrap();
        let decoded: LanceOutboxEntry = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, outbox);
        assert_eq!(
            OutboxTableKind::parse("chunks_fts"),
            Some(OutboxTableKind::ChunksFts)
        );
        assert_eq!(
            OutboxOp::parse("update_privacy"),
            Some(OutboxOp::UpdatePrivacy)
        );

        let conflict = CachedTemporalConflict {
            conflict_id: "c-1".into(),
            doc_a_id: "doc-a".into(),
            doc_b_id: "doc-b".into(),
            conflict_kind: TemporalConflictKind::ActiveSupersedesActive,
            summary: "ADR-02 supersedes active ADR-01".into(),
            privacy_scope: PrivacyLevel::Standard,
            detected_at: 1_700_000_123,
        };
        let c_json = serde_json::to_string(&conflict).unwrap();
        let c_dec: CachedTemporalConflict = serde_json::from_str(&c_json).unwrap();
        assert_eq!(c_dec, conflict);
        assert_eq!(
            TemporalConflictKind::parse("overlapping_version_policy"),
            Some(TemporalConflictKind::OverlappingVersionPolicy)
        );

        let fm = Frontmatter {
            doc_type: Some("adr".into()),
            domain: Some(" Payments ".into()),
            scope: Some("Backend".into()),
            library: Some("RMCP".into()),
            version_range: Some("3.x".into()),
            ..Default::default()
        };
        let tax = fm.taxonomy("wiki/adr-001.md");
        assert_eq!(tax.authority_tier, AuthorityTier::DecisionRecord);
        assert_eq!(tax.domain.as_deref(), Some("payments"));
        assert_eq!(tax.scope.as_deref(), Some("backend"));
        assert_eq!(tax.library.as_deref(), Some("rmcp"));
        assert_eq!(
            tax.version_bounds,
            Some(VersionBounds::new(3_000_000, 3_999_999))
        );
    }

    #[test]
    fn phase2_frontmatter_authority_override_clamps_untrusted_and_read_view_serde() {
        let trusted_override = Frontmatter {
            doc_type: Some("note".into()),
            authority_tier: Some("canonical_standard".into()),
            ..Default::default()
        };
        assert_eq!(
            trusted_override.effective_authority_tier("wiki/rule.md"),
            AuthorityTier::CanonicalStandard
        );

        let untrusted_override = Frontmatter {
            doc_type: Some("note".into()),
            trust_tier: Some("untrusted_external".into()),
            authority_tier: Some("canonical_standard".into()),
            pinned: Some(true),
            ..Default::default()
        };
        assert_eq!(
            untrusted_override.effective_authority_tier("raw/ext.md"),
            AuthorityTier::ExternalDoc
        );

        for (view, expected) in [
            (ReadView::Section, "\"section\""),
            (ReadView::Lines, "\"lines\""),
            (ReadView::VisualPage, "\"visual_page\""),
            (ReadView::Snippet, "\"snippet\""),
        ] {
            let encoded = serde_json::to_string(&view).unwrap();
            assert_eq!(encoded, expected);
            let decoded: ReadView = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, view);
        }
    }
}
