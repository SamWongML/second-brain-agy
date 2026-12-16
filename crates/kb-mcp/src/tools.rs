//! Official `rmcp 3.x` MCP tool definitions and execution dispatch for all 6 KB tools
//! (`kb_query`, `kb_read`, `kb_graph`, `kb_write`, `kb_ingest`, `kb_admin`).
//!
//! Every tool input schema is generated via `schemars` and flattened through
//! [`crate::schema_flat::flat_input_schema_for`] to guarantee **ZERO** `anyOf`/`oneOf`/`allOf`
//! combinators and `"additionalProperties": false`.

use std::sync::Arc;

use kb_core::{CallerContext, KbError, KbResult, QueryMode, ReadView};
use kb_engine::{
    AdminRequest, BrainEngine, GraphRequest, IngestRequest, QueryRequest, ReadRequest, WriteRequest,
};
use rmcp::ErrorData;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorCode, Tool,
    ToolAnnotations,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::resources::{
    decode_and_validate_mcp_resource_path, read_document_links_mcp, read_kb_uri_mcp,
};
use crate::schema_flat::{assert_union_free_schema, flat_input_schema_for};

// =============================================================================
// Typed Flat Tool Input Schemas (Generated via `schemars` -> Flattened Union-Free)
// =============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbQueryModeArg {
    Auto,
    Lexical,
    Hybrid,
    Tree,
}

impl From<KbQueryModeArg> for QueryMode {
    fn from(value: KbQueryModeArg) -> Self {
        match value {
            KbQueryModeArg::Auto => QueryMode::Auto,
            KbQueryModeArg::Lexical => QueryMode::Lexical,
            KbQueryModeArg::Hybrid => QueryMode::Hybrid,
            KbQueryModeArg::Tree => QueryMode::Tree,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbTrustTierArg {
    TrustedLocal,
    UntrustedExternal,
}

impl KbTrustTierArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::TrustedLocal => "trusted_local",
            Self::UntrustedExternal => "untrusted_external",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbAuthorityTierArg {
    Scratch,
    ExternalDoc,
    OperationalMemory,
    ArchitectureSpec,
    DecisionRecord,
    CanonicalStandard,
}

impl KbAuthorityTierArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Scratch => "scratch",
            Self::ExternalDoc => "external_doc",
            Self::OperationalMemory => "operational_memory",
            Self::ArchitectureSpec => "architecture_spec",
            Self::DecisionRecord => "decision_record",
            Self::CanonicalStandard => "canonical_standard",
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbQueryArgs {
    /// Primary search query, exact path, or `[[wikilink]]`.
    pub query: String,
    /// Optional decomposed subqueries (max 4, replaces deprecated MCP Sampling).
    #[schemars(length(max = 4))]
    pub subqueries: Option<Vec<String>>,
    /// Retrieval mode (default: auto).
    pub mode: Option<KbQueryModeArg>,
    /// Server-side graph hop ceiling (0..2, default 2).
    #[schemars(range(min = 0, max = 2))]
    pub max_hops: Option<usize>,
    /// Maximum hits to return (1..20, default 8).
    #[schemars(range(min = 1, max = 20))]
    pub limit: Option<usize>,
    /// Progressive L0/L1/L2 token budget (256..32000, default 2500).
    #[schemars(range(min = 256, max = 32000))]
    pub token_budget: Option<usize>,
    /// Optional trust tier filter.
    pub trust_filter: Option<KbTrustTierArg>,
    /// Optional ISO-8601 date (`YYYY-MM-DD`) for bi-temporal filtering.
    pub as_of: Option<String>,
    /// Optional taxonomy domain filter (e.g. `distributed-systems`, `security`).
    pub domain: Option<String>,
    /// Optional taxonomy scope filter (e.g. `platform`, `backend`, `team`).
    pub scope: Option<String>,
    /// Optional library or framework name filter (e.g. `rmcp`, `lancedb`).
    pub library: Option<String>,
    /// Optional version range filter (e.g. `>=3.0,<4.0`).
    pub version_range: Option<String>,
    /// Optional Phase 1 target semver (e.g. `3.13.0`); mapped to version matching when `version_range` is absent.
    pub version: Option<String>,
    /// Optional Phase 1 minimum authority tier filter.
    pub authority_min: Option<KbAuthorityTierArg>,
    /// Optional Phase 1 document type filter (`adr`, `rfc`, `guideline`, `spec`, `postmortem`, `runbook`, `reference`, `note`).
    pub doc_types: Option<Vec<String>>,
    /// Optional required tag list.
    pub tags: Option<Vec<String>>,
    /// Include staged `proposed/` notes (default false).
    pub include_proposed: Option<bool>,
    /// Include deprecated or superseded notes with warning banners (default false).
    pub include_deprecated: Option<bool>,
    /// Force local-only retrieval with zero cloud egress (default false; MCP callers still NEVER receive `local_only` private documents).
    pub local_only: Option<bool>,
    /// Optional Phase 1 progressive disclosure cap: inline L2 section text only for top `0..=2` hits (compact L0 cards for the rest).
    #[schemars(range(min = 0, max = 2))]
    pub expand_top: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbReadViewArg {
    Snippet,
    Section,
    Lines,
    Toc,
    Outline,
    Full,
    Frontmatter,
    Claims,
    Links,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbReadArgs {
    /// Vault-relative path or `kb://` URI (`kb://doc/...`, `kb://toc/...`, `kb://outline/...`, `kb://links/...`, `kb://claims/...`, `kb://status`).
    pub target: String,
    /// View projection (default: snippet).
    pub view: Option<KbReadViewArg>,
    /// Disambiguated section heading path (e.g. `'## Parent > ### Child'`).
    pub section: Option<String>,
    /// Optional Phase 1 alias for `section`.
    pub section_id: Option<String>,
    /// 1-based start line for snippet/lines view.
    #[schemars(range(min = 1))]
    pub line_start: Option<usize>,
    /// 1-based inclusive end line for snippet/lines view.
    #[schemars(range(min = 1))]
    pub line_end: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbGraphDirectionArg {
    Out,
    In,
    Both,
}

impl KbGraphDirectionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Out => "out",
            Self::In => "in",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbGraphArgs {
    /// Up to 5 seed node keys or vault paths.
    #[schemars(length(min = 1, max = 5))]
    pub seed_ids: Vec<String>,
    /// Traversal direction (default: both).
    pub direction: Option<KbGraphDirectionArg>,
    /// Optional edge kind filter (`wikilink`, `markdown_link`, `supersedes`, `depends_on`, `cites`, `postmortem_of`, `implements_policy`, `contradicts`, `git_cochange`, `synonymy`, `extracted_claim`).
    pub edge_types: Option<Vec<String>>,
    /// Hop depth (1 or 2, default 1).
    #[schemars(range(min = 1, max = 2))]
    pub hops: Option<usize>,
    /// Optional ISO-8601 date for bi-temporal edge masking.
    pub as_of: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbWriteActionArg {
    Create,
    PatchSection,
    Append,
    SetFrontmatter,
    StageProposal,
}

impl KbWriteActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::PatchSection => "patch_section",
            Self::Append => "append",
            Self::SetFrontmatter => "set_frontmatter",
            Self::StageProposal => "stage_proposal",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbDocTypeArg {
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

impl KbDocTypeArg {
    fn as_str(self) -> &'static str {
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
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbDocStatusArg {
    Active,
    Proposed,
    Deprecated,
    Superseded,
}

impl KbDocStatusArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Proposed => "proposed",
            Self::Deprecated => "deprecated",
            Self::Superseded => "superseded",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbPrivacyArg {
    Standard,
    LocalOnly,
}

impl KbPrivacyArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::LocalOnly => "local_only",
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbWriteArgs {
    /// Write action.
    pub action: KbWriteActionArg,
    /// Vault-relative Markdown path.
    pub path: String,
    /// Markdown body or section replacement text.
    pub content: Option<String>,
    /// Target heading path (or `'kb:auto'`) for `patch_section`.
    pub section: Option<String>,
    /// Expected BLAKE3 hash from `kb_read` for optimistic concurrency (CAS).
    pub if_match_hash: Option<String>,
    /// Frontmatter keys to remove in `set_frontmatter`.
    pub unset_fields: Option<Vec<String>>,
    /// Flat YAML title.
    pub title: Option<String>,
    /// Flat YAML note type.
    #[serde(rename = "type")]
    pub doc_type: Option<KbDocTypeArg>,
    /// Flat YAML lifecycle status.
    pub status: Option<KbDocStatusArg>,
    /// Flat YAML trust tier (elevation blocked via MCP).
    pub trust_tier: Option<KbTrustTierArg>,
    /// Flat YAML pinned checkbox (setting `true` blocked via MCP).
    pub pinned: Option<bool>,
    /// Flat YAML cloud egress policy.
    pub privacy: Option<KbPrivacyArg>,
    /// Flat YAML tags list.
    pub tags: Option<Vec<String>>,
    /// ISO-8601 `valid_from` date.
    pub valid_from: Option<String>,
    /// ISO-8601 `valid_until` date.
    pub valid_until: Option<String>,
    /// Wikilink targets superseded by this note.
    pub supersedes: Option<Vec<String>>,
    /// Wikilink dependencies.
    pub depends_on: Option<Vec<String>>,
    /// Flat YAML taxonomy domain.
    pub domain: Option<String>,
    /// Flat YAML taxonomy scope.
    pub scope: Option<String>,
    /// Flat YAML library or framework name.
    pub library: Option<String>,
    /// Flat YAML version range.
    pub version_range: Option<String>,
    /// Canonical external source URL.
    pub source_url: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbIngestSourceKindArg {
    LocalFile,
    WebClip,
    PdfText,
    PdfDoc,
    OfficeDoc,
    WebUrl,
    LlmsTxt,
}

impl KbIngestSourceKindArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::LocalFile => "local_file",
            Self::WebClip => "web_clip",
            Self::PdfText => "pdf_text",
            Self::PdfDoc => "pdf_doc",
            Self::OfficeDoc => "office_doc",
            Self::WebUrl => "web_url",
            Self::LlmsTxt => "llms_txt",
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbIngestArgs {
    /// Source kind.
    pub source_kind: KbIngestSourceKindArg,
    /// Relative target filename under `raw/`.
    pub target_name: String,
    /// Direct text content to ingest.
    pub content: Option<String>,
    /// Local file path to read content from.
    pub source_path: Option<String>,
    /// Origin URL (locks provenance to `untrusted_external`).
    pub source_url: Option<String>,
    /// Optional document title.
    pub title: Option<String>,
    /// Privacy level.
    pub privacy: Option<KbPrivacyArg>,
    /// Optional tags.
    pub tags: Option<Vec<String>>,
    /// Optional taxonomy domain.
    pub domain: Option<String>,
    /// Optional taxonomy scope.
    pub scope: Option<String>,
    /// Optional library or framework name.
    pub library: Option<String>,
    /// Optional version range.
    pub version_range: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbAdminActionArg {
    Status,
    Health,
    Spend,
    Conflicts,
    VerifyPolicy,
    Reindex,
    Compact,
    ClearBillingPaused,
}

impl KbAdminActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Status => "status",
            Self::Health => "health",
            Self::Spend => "spend",
            Self::Conflicts => "conflicts",
            Self::VerifyPolicy => "verify_policy",
            Self::Reindex => "reindex",
            Self::Compact => "compact",
            Self::ClearBillingPaused => "clear_billing_paused",
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbAdminArgs {
    /// Administrative action.
    pub action: KbAdminActionArg,
    /// Job ID to poll when `action = "status"`.
    pub job_id: Option<String>,
    /// Optional ISO-8601 date for `action = "conflicts"`.
    pub as_of: Option<String>,
}

// =============================================================================
// Tool Catalog Construction (Startup-Verified Union-Free)
// =============================================================================

/// Build all 6 MCP `rmcp::model::Tool` definitions from `schemars` + `schema_flat.rs`,
/// verifying at startup that **0** forbidden union keywords (`anyOf`, `oneOf`, `allOf`) exist.
pub fn build_mcp_tools() -> KbResult<Vec<Tool>> {
    let tools = vec![
        Tool::new(
            "kb_query",
            "Unified hybrid + <=2-hop CSR PPR + PageIndex L1 tree knowledge query returning L0/L1/L2 hits, temporal conflicts, and compact frontier handles (ppr_next, l1_toc). Enforces CallerContext::McpAgent fail-closed privacy.",
            flat_input_schema_for::<KbQueryArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Query Knowledge Base")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_read",
            "Read a vault path or kb:// URI (snippet, section, lines, toc, outline, full, frontmatter, claims, links). Always returns the document's BLAKE3 hash for CAS-guarded writes.",
            flat_input_schema_for::<KbReadArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Read Vault Document")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_graph",
            "Expand 1-2 structural hops from frontier seed_ids[] (max 5) across wikilinks, markdown links, supersedes/depends_on, citations, claims, synonymy, and optional Git co-change.",
            flat_input_schema_for::<KbGraphArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Traverse Knowledge Graph")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_write",
            "CAS-guarded Obsidian-safe write with flat YAML frontmatter. Refuses pinned: true notes, trust elevation, and proposed/ self-promotion via MCP.",
            flat_input_schema_for::<KbWriteArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Write Vault Note (CAS)")
                .read_only(false)
                .destructive(false)
                .idempotent(false)
                .open_world(false),
        ),
        Tool::new(
            "kb_ingest",
            "Ingest a local file, PDF/office document, web clip/URL, or llms.txt into raw/ with fail-closed untrusted_external provenance.",
            flat_input_schema_for::<KbIngestArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Ingest External Source")
                .read_only(false)
                .destructive(false)
                .idempotent(false)
                .open_world(true),
        ),
        Tool::new(
            "kb_admin",
            "Daemon health, spend ledger, temporal conflicts, policy verification, and background reindex/compact jobs (returns pollable job_id). Never deletes user Markdown.",
            flat_input_schema_for::<KbAdminArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("KB Daemon Admin")
                .read_only(false)
                .destructive(false)
                .idempotent(true)
                .open_world(false),
        ),
    ];

    // Startup fail-closed union-free verification across the entire serialized Tool list!
    for tool in &tools {
        let schema_val = tool.schema_as_json_value();
        assert_union_free_schema(&tool.name, &schema_val)?;
        let serialized_tool = serde_json::to_value(tool).map_err(|e| {
            KbError::Internal(format!("failed to serialize tool `{}`: {e}", tool.name))
        })?;
        assert_union_free_schema(&tool.name, &serialized_tool)?;
    }

    Ok(tools)
}

/// Export all 6 verified union-free tool definitions as JSON values (useful for CI/eval audits).
pub fn all_tool_definitions() -> Vec<Value> {
    build_mcp_tools()
        .expect("compiled KB MCP tool schemas must always flatten cleanly")
        .into_iter()
        .map(|tool| serde_json::to_value(tool).expect("Tool serialization cannot fail"))
        .collect()
}

// =============================================================================
// Tool Execution Dispatch (Fail-Closed MCP Privacy & Policy Enforcement)
// =============================================================================

/// Execute an MCP `tools/call` invocation against [`BrainEngine`] with cooperative cancellation.
pub async fn dispatch_tool_call(
    engine: &Arc<BrainEngine>,
    request: CallToolRequestParams,
    cancel: CancellationToken,
) -> Result<CallToolResponse, ErrorData> {
    let tool_name = request.name.as_ref();
    let args_value = Value::Object(request.arguments.unwrap_or_default());

    // Unknown tool names are protocol-level invalid_params (cannot be routed).
    if !matches!(
        tool_name,
        "kb_query" | "kb_read" | "kb_graph" | "kb_write" | "kb_ingest" | "kb_admin"
    ) {
        return Err(ErrorData::invalid_params(
            format!("unknown tool `{tool_name}`"),
            None,
        ));
    }

    let exec_fut = execute_known_tool(engine, tool_name, args_value);

    let outcome = tokio::select! {
        _ = cancel.cancelled() => {
            return Err(ErrorData::new(
                ErrorCode(-32000),
                "tool call cancelled on client disconnect",
                None,
            ));
        }
        res = exec_fut => res,
    };

    match outcome {
        Ok(val) => {
            let compact = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
            let mut result = CallToolResult::success(vec![ContentBlock::text(compact)]);
            if val.is_object() {
                result.structured_content = Some(val);
            }
            Ok(result.into())
        }
        Err(e) => {
            let err_payload = json!({
                "error_code": e.code(),
                "message": e.to_string(),
            });
            let err_json = serde_json::to_string(&err_payload).unwrap_or_default();
            let result = CallToolResult::error(vec![ContentBlock::text(err_json)]);
            Ok(result.into())
        }
    }
}

pub(crate) fn build_query_request(
    parsed: KbQueryArgs,
) -> KbResult<(QueryRequest, bool, Option<usize>)> {
    if let Some(expand_top) = parsed.expand_top
        && expand_top > 2
    {
        return Err(KbError::BadRequest(
            "`expand_top` must be between 0 and 2".into(),
        ));
    }
    let include_deprecated = parsed.include_deprecated.unwrap_or(false);
    let expand_top = parsed.expand_top;
    let version_range = parsed.version_range.or(parsed.version);
    let req = QueryRequest {
        query: parsed.query,
        subqueries: parsed.subqueries.unwrap_or_default(),
        mode: parsed.mode.map(Into::into).unwrap_or(QueryMode::Auto),
        max_hops: parsed.max_hops.unwrap_or(2),
        limit: parsed.limit.unwrap_or(8),
        token_budget: parsed.token_budget.unwrap_or(2500),
        trust_filter: parsed.trust_filter.map(|t| t.as_str().to_string()),
        as_of: parsed.as_of,
        domain: parsed.domain,
        scope: parsed.scope,
        library: parsed.library,
        version_range,
        doc_types: parsed.doc_types.unwrap_or_default(),
        authority_min: parsed.authority_min.map(|a| a.as_str().to_string()),
        tags: parsed.tags.unwrap_or_default(),
        include_proposed: parsed.include_proposed.unwrap_or(false),
        local_only: parsed.local_only.unwrap_or(false),
    };
    Ok((req, include_deprecated, expand_top))
}

async fn execute_known_tool(
    engine: &Arc<BrainEngine>,
    tool_name: &str,
    args: Value,
) -> KbResult<Value> {
    match tool_name {
        "kb_query" => {
            let parsed: KbQueryArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let (req, include_deprecated, expand_top) = build_query_request(parsed)?;
            // STRICT FAIL-CLOSED PRIVACY: MCP tool calls ALWAYS execute under `CallerContext::McpAgent`!
            let mut resp = engine.kb_query(&req, CallerContext::McpAgent).await?;

            if !include_deprecated {
                resp.hits
                    .retain(|h| h.status != "deprecated" && h.status != "superseded");
            }
            if let Some(expand_top) = expand_top {
                for (idx, hit) in resp.hits.iter_mut().enumerate() {
                    if idx >= expand_top && hit.disclosure_level == "L2" {
                        hit.disclosure_level = "L0".to_string();
                        hit.content.clear();
                    }
                }
            }
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_read" => {
            let parsed: KbReadArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let section = parsed.section.or(parsed.section_id);
            let target_trimmed = parsed.target.trim();

            if target_trimmed.starts_with("kb://outline/")
                || target_trimmed.starts_with("kb://links/")
            {
                let resp = read_kb_uri_mcp(engine, target_trimmed)?;
                return serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()));
            }

            // Apply strict UTF-8 + double-percent-encoding traversal & privacy checks on all
            // `kb://` URIs passed to `kb_read` (parity with `resources/read`).
            let validated_target = if target_trimmed == "kb://status" {
                target_trimmed.to_string()
            } else if let Some(tail) = target_trimmed.strip_prefix("kb://doc/") {
                let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
                format!("kb://doc/{norm}")
            } else if let Some(tail) = target_trimmed.strip_prefix("kb://toc/") {
                let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
                format!("kb://toc/{norm}")
            } else if let Some(tail) = target_trimmed.strip_prefix("kb://claims/") {
                let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
                format!("kb://claims/{norm}")
            } else if target_trimmed.starts_with("kb://") {
                return Err(KbError::BadRequest(format!(
                    "unsupported kb:// URI `{target_trimmed}`"
                )));
            } else {
                parsed.target
            };

            if matches!(parsed.view, Some(KbReadViewArg::Links)) {
                let raw_tail = validated_target
                    .strip_prefix("kb://doc/")
                    .or_else(|| validated_target.strip_prefix("kb://links/"))
                    .unwrap_or(&validated_target);
                let norm = decode_and_validate_mcp_resource_path(engine, raw_tail)?;
                let resp = read_document_links_mcp(engine, &norm)?;
                return serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()));
            }

            let view = match parsed.view.unwrap_or(KbReadViewArg::Snippet) {
                KbReadViewArg::Snippet | KbReadViewArg::Section | KbReadViewArg::Lines => {
                    ReadView::Snippet
                }
                KbReadViewArg::Toc | KbReadViewArg::Outline => ReadView::Toc,
                KbReadViewArg::Full => ReadView::Full,
                KbReadViewArg::Frontmatter => ReadView::Frontmatter,
                KbReadViewArg::Claims => ReadView::Claims,
                KbReadViewArg::Links => unreachable!("handled above"),
            };

            let req = ReadRequest {
                target: validated_target,
                view,
                section,
                line_start: parsed.line_start,
                line_end: parsed.line_end,
            };
            // Fail-closed MCP read (`is_mcp_agent = true`)
            let resp = engine.kb_read(&req)?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_graph" => {
            let parsed: KbGraphArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = GraphRequest {
                seed_ids: parsed.seed_ids,
                direction: parsed
                    .direction
                    .unwrap_or(KbGraphDirectionArg::Both)
                    .as_str()
                    .to_string(),
                edge_types: parsed.edge_types.unwrap_or_default(),
                hops: parsed.hops.unwrap_or(1),
                as_of: parsed.as_of,
            };
            let resp = engine.kb_graph(&req)?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_write" => {
            let parsed: KbWriteArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = WriteRequest {
                action: parsed.action.as_str().to_string(),
                path: parsed.path,
                content: parsed.content,
                section: parsed.section,
                if_match_hash: parsed.if_match_hash,
                unset_fields: parsed.unset_fields.unwrap_or_default(),
                title: parsed.title,
                doc_type: parsed.doc_type.map(|t| t.as_str().to_string()),
                status: parsed.status.map(|s| s.as_str().to_string()),
                trust_tier: parsed.trust_tier.map(|t| t.as_str().to_string()),
                pinned: parsed.pinned,
                privacy: parsed.privacy.map(|p| p.as_str().to_string()),
                tags: parsed.tags,
                valid_from: parsed.valid_from,
                valid_until: parsed.valid_until,
                supersedes: parsed.supersedes,
                depends_on: parsed.depends_on,
                domain: parsed.domain,
                scope: parsed.scope,
                library: parsed.library,
                version_range: parsed.version_range,
                source_url: parsed.source_url,
            };
            // STRICT FAIL-CLOSED POLICY: MCP writes ALWAYS pass `is_mcp_agent = true`!
            let resp = engine.kb_write(&req, true).await?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_ingest" => {
            let parsed: KbIngestArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = IngestRequest {
                source_kind: parsed.source_kind.as_str().to_string(),
                target_name: parsed.target_name,
                content: parsed.content,
                source_path: parsed.source_path,
                source_url: parsed.source_url,
                title: parsed.title,
                privacy: parsed.privacy.map(|p| p.as_str().to_string()),
                tags: parsed.tags.unwrap_or_default(),
                domain: parsed.domain,
                scope: parsed.scope,
                library: parsed.library,
                version_range: parsed.version_range,
            };
            // STRICT FAIL-CLOSED POLICY: MCP ingest ALWAYS passes `is_mcp_agent = true`!
            let resp = engine.kb_ingest(&req, true).await?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_admin" => {
            let parsed: KbAdminArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = AdminRequest {
                action: parsed.action.as_str().to_string(),
                job_id: parsed.job_id,
                as_of: parsed.as_of,
            };
            engine.kb_admin(&req).await
        }

        other => Err(KbError::BadRequest(format!("unknown tool `{other}`"))),
    }
}
