//! Official `rmcp 3.x` Phase 2 4-Tier Progressive Disclosure MCP tool definitions and dispatch
//! for all 7 KB tools (`kb_search`, `kb_outline`, `kb_read`, `kb_traverse`, `kb_propose`,
//! `kb_ingest`, `kb_admin`).
//!
//! Every tool input schema is generated via `schemars` and flattened through
//! [`crate::schema_flat::flat_input_schema_for`] to guarantee **ZERO** `anyOf`/`oneOf`/`allOf`
//! combinators and `"additionalProperties": false`.

use std::sync::Arc;
use std::time::Instant;

use kb_core::{CallerContext, KbError, KbResult, ReadView, estimate_tokens};
use kb_engine::{
    AdminRequest, BrainEngine, HOT_CORE_URI, IngestRequest, OutlineRequest, ProposeRequest,
    ReadRequest, SearchRequest, TraverseRequest,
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
use tracing::Instrument;

use crate::resources::{decode_and_validate_mcp_resource_path, read_kb_uri_mcp_with_session};
use crate::schema_flat::{assert_union_free_schema, flat_input_schema_for};

// =============================================================================
// Typed Flat Tool Input Schemas (Generated via `schemars` -> Flattened Union-Free)
// =============================================================================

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

/// Tier 1: Compact Decision Cards (`kb_search`) — ~70–100 tokens/card, <= 1,100 tokens total when `expand_top == 0`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbSearchArgs {
    /// Natural-language R&D query, exact error code, ADR ID, or `[[wikilink]]`.
    pub query: String,
    /// Optional decomposed subqueries (max 4).
    #[schemars(length(max = 4))]
    pub subqueries: Option<Vec<String>>,
    /// Filter by engineering/business domain (e.g. `payments`, `security`).
    pub domain: Option<String>,
    /// Filter by project/org scope.
    pub scope: Option<String>,
    /// Filter by library/framework name (e.g. `rmcp`, `nextjs`, `lancedb`).
    pub library: Option<String>,
    /// Target semver (matched against doc `version_range`, e.g. `3.8.0`).
    pub version: Option<String>,
    /// Optional semver range filter (e.g. `>=3.0.0, <4.0.0`).
    pub version_range: Option<String>,
    /// Document types (`adr`, `rfc`, `guideline`, `spec`, `postmortem`, `runbook`, `reference`, `note`).
    pub doc_types: Option<Vec<String>>,
    /// Minimum authority tier filter.
    pub authority_min: Option<KbAuthorityTierArg>,
    /// Required tag list.
    pub tags: Option<Vec<String>>,
    /// ISO-8601 date (`YYYY-MM-DD`) for bi-temporal snapshot (`[valid_from, valid_until)`).
    pub as_of: Option<String>,
    /// Include deprecated/superseded docs with warning banners (default false).
    pub include_deprecated: Option<bool>,
    /// Include HITL staged proposals under `proposed/` (default false).
    pub include_proposed: Option<bool>,
    /// Include architecture diagrams & PDF visual pages (default auto).
    pub include_visual: Option<bool>,
    /// Max compact decision cards to return (1..15, default 8).
    #[schemars(range(min = 1, max = 15))]
    pub limit: Option<usize>,
    /// Optional: inline intact section for top 0..2 hits (default 0 to prevent context rot).
    #[schemars(range(min = 0, max = 2))]
    pub expand_top: Option<usize>,
}

/// Tier 2: Full PageIndex Heading Tree & Typed Link Summary (`kb_outline`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbOutlineArgs {
    /// Document identifier (`doc_id`), vault-relative path, or `kb://` URI.
    pub target: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbReadViewArg {
    Section,
    Lines,
    Frontmatter,
    Full,
    VisualPage,
}

/// Tier 3: Exact Intact Section / Visual Page Reader (`kb_read`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbReadArgs {
    /// Document identifier (`doc_id`), vault-relative path, or `kb://` URI (`kb://standards/hot-core`, `kb://doc/...`, `kb://outline/...`, `kb://toc/...`, `kb://links/...`, `kb://claims/...`, `kb://status`).
    pub target: String,
    /// View mode (default: `section`).
    pub view: Option<KbReadViewArg>,
    /// Exact `section_id` or heading breadcrumb from `kb_search`/`kb_outline`.
    pub section_id: Option<String>,
    /// Expand to parent heading ONLY if combined tokens <= 1500 (default false).
    pub include_parent: Option<bool>,
    /// 1-based start line for `lines` view.
    #[schemars(range(min = 1))]
    pub line_start: Option<usize>,
    /// 1-based inclusive end line for `lines` view.
    #[schemars(range(min = 1))]
    pub line_end: Option<usize>,
    /// 1-based visual page / diagram index for `view = "visual_page"`.
    #[schemars(range(min = 1))]
    pub page_num: Option<usize>,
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

/// Tier 4: Deterministic 1–2 Hop Typed Link, Citation & Supersession Graph Walk (`kb_traverse`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbTraverseArgs {
    /// Between 1 and 5 seed `doc_id`s, node keys (`doc:<path>`), or vault paths.
    #[schemars(length(min = 1, max = 5))]
    pub seed_ids: Vec<String>,
    /// Traversal direction (default: `both`).
    pub direction: Option<KbGraphDirectionArg>,
    /// Optional typed edge filter (`wikilink`, `markdown_link`, `supersedes`, `depends_on`, `cites`, `postmortem_of`, `implements_policy`, `contradicts`, `git_cochange`).
    pub edge_types: Option<Vec<String>>,
    /// Hop depth (1 or 2, default 1).
    #[schemars(range(min = 1, max = 2))]
    pub hops: Option<usize>,
    /// Optional ISO-8601 date (`YYYY-MM-DD`) for bi-temporal edge masking.
    pub as_of: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KbProposeActionArg {
    Create,
    PatchSection,
    Append,
    SetFrontmatter,
    StageProposal,
    ProposeSupersession,
}

impl KbProposeActionArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::PatchSection => "patch_section",
            Self::Append => "append",
            Self::SetFrontmatter => "set_frontmatter",
            Self::StageProposal => "stage_proposal",
            Self::ProposeSupersession => "propose_supersession",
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

/// Write-Back (`kb_propose`): CAS-guarded Obsidian-safe edits and HITL proposals with flat YAML metadata.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KbProposeArgs {
    /// Write or proposal action.
    pub action: KbProposeActionArg,
    /// Vault-relative Markdown path.
    pub path: String,
    /// Markdown body or section replacement text.
    pub content: Option<String>,
    /// Target heading path (or `'kb:auto'`) for `patch_section`.
    pub section: Option<String>,
    /// Expected BLAKE3 hash from `kb_read`/`kb_outline` for optimistic concurrency (CAS).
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
    /// Flat YAML authority tier.
    pub authority_tier: Option<KbAuthorityTierArg>,
    /// Optional target doc_id/path superseding this note.
    pub superseded_by: Option<String>,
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
    /// Wikilink targets superseded by this note (required for `propose_supersession`).
    pub supersedes: Option<Vec<String>>,
    /// Wikilink dependencies.
    pub depends_on: Option<Vec<String>>,
    /// Live repository path globs or component references this document applies to.
    pub applies_to: Option<Vec<String>>,
    /// Incident or system references this postmortem documents.
    pub postmortem_of: Option<Vec<String>>,
    /// Explicit citation targets (`cites` edges).
    pub cites: Option<Vec<String>>,
    /// Policy documents implemented by this note (`implements_policy` edges).
    pub implements_policy: Option<Vec<String>>,
    /// Contradicted documents (`contradicts` edges).
    pub contradicts: Option<Vec<String>>,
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
    LocalMarkdown,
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
            Self::LocalMarkdown => "local_markdown",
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
    DocGaps,
    EvalSummary,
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
            Self::DocGaps => "doc_gaps",
            Self::EvalSummary => "eval_summary",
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
    /// Optional lookback window in days for `action = "doc_gaps"` (default 30).
    #[schemars(range(min = 1, max = 365))]
    pub window_days: Option<u32>,
}

// =============================================================================
// Tool Catalog Construction (Startup-Verified Union-Free)
// =============================================================================

/// Build all 7 Phase 2 MCP `rmcp::model::Tool` definitions from `schemars` + `schema_flat.rs`,
/// verifying at startup that **0** forbidden union keywords (`anyOf`, `oneOf`, `allOf`) exist
/// and `"additionalProperties": false` is enforced on every tool.
pub fn build_mcp_tools() -> KbResult<Vec<Tool>> {
    let tools = vec![
        Tool::new(
            "kb_search",
            "Tier-1 compact decision card search (~70-100 tokens/card, <=1,100 tokens total when expand_top=0) with CRAG confidence gate, bi-temporal filtering, semver matching, and fail-closed MCP live privacy.",
            flat_input_schema_for::<KbSearchArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Search Knowledge Base (Tier 1)")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_outline",
            "Tier-2 document inspector returning full PageIndex heading tree (section_id, line ranges, token counts), frontmatter metadata, and live privacy-filtered incoming/outgoing typed link summary.",
            flat_input_schema_for::<KbOutlineArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Inspect Document Outline (Tier 2)")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_read",
            "Tier-3 exact intact Markdown section / visual page / line range reader (preserves atomic fenced code blocks & tables, supports include_parent <= 1500 tokens, and returns BLAKE3 CAS hash).",
            flat_input_schema_for::<KbReadArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Read Vault Section or Resource (Tier 3)")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_traverse",
            "Tier-4 deterministic 1-2 hop typed link, citation, and supersession graph walk from seed_ids (1..5), strictly live privacy-filtered for MCP agents.",
            flat_input_schema_for::<KbTraverseArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Traverse Typed Knowledge Graph (Tier 4)")
                .read_only(true)
                .idempotent(true)
                .open_world(false),
        ),
        Tool::new(
            "kb_propose",
            "CAS-guarded Obsidian-safe write & HITL proposal tool with flat YAML taxonomy/typed-link metadata (create, patch_section, append, set_frontmatter, stage_proposal, propose_supersession). Refuses pinned: true edits and trust elevation via MCP.",
            flat_input_schema_for::<KbProposeArgs>()?,
        )
        .with_annotations(
            ToolAnnotations::with_title("Propose or Write Vault Note (CAS)")
                .read_only(false)
                .destructive(false)
                .idempotent(false)
                .open_world(false),
        ),
        Tool::new(
            "kb_ingest",
            "Ingest a local Markdown/file, PDF/office document, web clip/URL, or llms.txt into raw/ with fail-closed untrusted_external provenance.",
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
            "Daemon health, spend ledger, temporal conflicts, policy verification, behavioral doc_gaps analytics, eval_summary, and background reindex/compact jobs (returns pollable SEP-2663 job_id). Never deletes user Markdown.",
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

/// Export all 7 verified union-free tool definitions as JSON values (useful for CI/eval audits).
pub fn all_tool_definitions() -> Vec<Value> {
    build_mcp_tools()
        .expect("compiled KB MCP tool schemas must always flatten cleanly")
        .into_iter()
        .map(|tool| serde_json::to_value(tool).expect("Tool serialization cannot fail"))
        .collect()
}

// =============================================================================
// Tool Execution Dispatch (Fail-Closed MCP Privacy, OTel Spans & Trajectories)
// =============================================================================

/// Execute an MCP `tools/call` invocation against [`BrainEngine`] with cooperative cancellation,
/// session attribution, and structured OpenTelemetry span attributes.
pub async fn dispatch_tool_call(
    engine: &Arc<BrainEngine>,
    request: CallToolRequestParams,
    cancel: CancellationToken,
    session_id: &str,
) -> Result<CallToolResponse, ErrorData> {
    let tool_name = request.name.as_ref();
    let args_value = Value::Object(request.arguments.unwrap_or_default());

    // Unknown tool names are protocol-level invalid_params (cannot be routed).
    if !matches!(
        tool_name,
        "kb_search"
            | "kb_outline"
            | "kb_read"
            | "kb_traverse"
            | "kb_propose"
            | "kb_ingest"
            | "kb_admin"
    ) {
        return Err(ErrorData::invalid_params(
            format!("unknown tool `{tool_name}`"),
            None,
        ));
    }

    let start = Instant::now();
    let sid = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let span = tracing::info_span!(
        "mcp.tool_call",
        "kb.tool" = tool_name,
        "kb.session_id" = sid,
        "kb.crag_verdict" = tracing::field::Empty,
        "kb.tokens_returned" = tracing::field::Empty,
        "kb.latency_ms" = tracing::field::Empty,
        "kb.degraded_reason" = tracing::field::Empty,
    );

    let exec_fut = execute_known_tool(engine, tool_name, args_value, sid).instrument(span.clone());

    let outcome = tokio::select! {
        _ = cancel.cancelled() => {
            span.record("kb.degraded_reason", "client_cancelled");
            span.record("kb.latency_ms", start.elapsed().as_millis() as u64);
            return Err(ErrorData::new(
                ErrorCode(-32000),
                "tool call cancelled on client disconnect",
                None,
            ));
        }
        res = exec_fut => res,
    };

    let latency_ms = start.elapsed().as_millis() as u64;
    span.record("kb.latency_ms", latency_ms);

    match outcome {
        Ok(val) => {
            let compact = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
            let tokens_returned = estimate_tokens(&compact) as u64;
            span.record("kb.tokens_returned", tokens_returned);
            if let Some(verdict) = val.get("crag_verdict").and_then(Value::as_str) {
                span.record("kb.crag_verdict", verdict);
            }
            if let Some(degraded) = val.get("degraded_reason").and_then(Value::as_str) {
                span.record("kb.degraded_reason", degraded);
            }
            let mut result = CallToolResult::success(vec![ContentBlock::text(compact)]);
            if val.is_object() {
                result.structured_content = Some(val);
            }
            Ok(result.into())
        }
        Err(e) => {
            span.record("kb.degraded_reason", e.code());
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

pub(crate) fn build_search_request(
    parsed: KbSearchArgs,
    session_id: &str,
) -> KbResult<SearchRequest> {
    let limit = parsed.limit.unwrap_or(8);
    if !(1..=15).contains(&limit) {
        return Err(KbError::BadRequest(
            "`limit` must be between 1 and 15".into(),
        ));
    }
    let expand_top = parsed.expand_top.unwrap_or(0);
    if expand_top > 2 {
        return Err(KbError::BadRequest(
            "`expand_top` must be between 0 and 2".into(),
        ));
    }
    let subqueries = parsed.subqueries.unwrap_or_default();
    if subqueries.len() > 4 {
        return Err(KbError::BadRequest(
            "`subqueries` may contain at most 4 items".into(),
        ));
    }
    Ok(SearchRequest {
        query: parsed.query,
        subqueries,
        domain: parsed.domain,
        scope: parsed.scope,
        library: parsed.library,
        version: parsed.version,
        version_range: parsed.version_range,
        doc_types: parsed.doc_types.unwrap_or_default(),
        authority_min: parsed.authority_min.map(|a| a.as_str().to_string()),
        tags: parsed.tags.unwrap_or_default(),
        as_of: parsed.as_of,
        include_deprecated: parsed.include_deprecated.unwrap_or(false),
        include_proposed: parsed.include_proposed.unwrap_or(false),
        include_visual: parsed.include_visual,
        limit,
        expand_top,
        session_id: Some(session_id.to_string()),
        ..Default::default()
    })
}

async fn execute_known_tool(
    engine: &Arc<BrainEngine>,
    tool_name: &str,
    args: Value,
    session_id: &str,
) -> KbResult<Value> {
    match tool_name {
        "kb_search" => {
            let parsed: KbSearchArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = build_search_request(parsed, session_id)?;
            // STRICT FAIL-CLOSED PRIVACY: MCP tool calls ALWAYS execute under `CallerContext::McpAgent`!
            let resp = engine.kb_search(&req, CallerContext::McpAgent).await?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_outline" => {
            let parsed: KbOutlineArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let validated_target = validate_mcp_target_uri(engine, &parsed.target)?;
            let req = OutlineRequest {
                target: validated_target,
                session_id: Some(session_id.to_string()),
            };
            let resp = engine.kb_outline(&req, CallerContext::McpAgent)?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_read" => {
            let parsed: KbReadArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let target_trimmed = parsed.target.trim();

            if target_trimmed.starts_with("kb://outline/")
                || target_trimmed.starts_with("kb://links/")
            {
                let resp = read_kb_uri_mcp_with_session(engine, target_trimmed, Some(session_id))?;
                return serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()));
            }

            // Apply strict UTF-8 + double-percent-encoding traversal & live privacy checks on all
            // `kb://` URIs passed to `kb_read` (parity with `resources/read`).
            let validated_target = validate_mcp_target_uri(engine, target_trimmed)?;

            let view = match parsed.view.unwrap_or(KbReadViewArg::Section) {
                KbReadViewArg::Section => ReadView::Section,
                KbReadViewArg::Lines => ReadView::Lines,
                KbReadViewArg::Frontmatter => ReadView::Frontmatter,
                KbReadViewArg::Full => ReadView::Full,
                KbReadViewArg::VisualPage => ReadView::VisualPage,
            };

            let req = ReadRequest {
                target: validated_target,
                view,
                view_override: None,
                section: None,
                section_id: parsed.section_id,
                include_parent: parsed.include_parent.unwrap_or(false),
                line_start: parsed.line_start,
                line_end: parsed.line_end,
                page_num: parsed.page_num,
                session_id: Some(session_id.to_string()),
            };
            // Fail-closed MCP read (`is_mcp_agent = true`)
            let resp = engine.kb_read(&req)?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_traverse" => {
            let parsed: KbTraverseArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = TraverseRequest {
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
            let resp = engine.kb_traverse_with_session(
                &req,
                CallerContext::McpAgent,
                Some(session_id),
            )?;
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }

        "kb_propose" => {
            let parsed: KbProposeArgs =
                serde_json::from_value(args).map_err(|e| KbError::BadRequest(e.to_string()))?;
            let req = ProposeRequest {
                action: parsed.action.as_str().to_string(),
                path: parsed.path,
                content: parsed.content,
                section: parsed.section,
                if_match_hash: parsed.if_match_hash,
                unset_fields: parsed.unset_fields.unwrap_or_default(),
                title: parsed.title,
                doc_type: parsed.doc_type.map(|t| t.as_str().to_string()),
                status: parsed.status.map(|s| s.as_str().to_string()),
                authority_tier: parsed.authority_tier.map(|a| a.as_str().to_string()),
                superseded_by: parsed.superseded_by,
                trust_tier: parsed.trust_tier.map(|t| t.as_str().to_string()),
                pinned: parsed.pinned,
                privacy: parsed.privacy.map(|p| p.as_str().to_string()),
                tags: parsed.tags,
                valid_from: parsed.valid_from,
                valid_until: parsed.valid_until,
                supersedes: parsed.supersedes,
                depends_on: parsed.depends_on,
                applies_to: parsed.applies_to,
                postmortem_of: parsed.postmortem_of,
                cites: parsed.cites,
                implements_policy: parsed.implements_policy,
                contradicts: parsed.contradicts,
                domain: parsed.domain,
                scope: parsed.scope,
                library: parsed.library,
                version_range: parsed.version_range,
                source_url: parsed.source_url,
            };
            // STRICT FAIL-CLOSED POLICY: MCP writes ALWAYS pass `is_mcp_agent = true`!
            let resp = engine
                .kb_propose_with_session(&req, true, Some(session_id))
                .await?;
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
            // STRICT FAIL-CLOSED POLICY: MCP ingests ALWAYS pass `is_mcp_agent = true`!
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
                window_days: parsed.window_days,
            };
            engine.kb_admin(&req).await
        }

        other => Err(KbError::BadRequest(format!("unknown tool `{other}`"))),
    }
}

/// Validate percent-encoded `kb://` URIs passed to `kb_read` / `kb_outline` with strict parity
/// against `resources/read`. Non-`kb://` targets (`doc_id` or plain vault path) pass through to
/// `BrainEngine`'s canonical path + live privacy checks.
fn validate_mcp_target_uri(engine: &BrainEngine, target: &str) -> KbResult<String> {
    let trimmed = target.trim();
    if trimmed == "kb://status" || trimmed == HOT_CORE_URI {
        return Ok(trimmed.to_string());
    }
    if let Some(tail) = trimmed.strip_prefix("kb://doc/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return Ok(format!("kb://doc/{norm}"));
    }
    if let Some(tail) = trimmed.strip_prefix("kb://toc/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return Ok(format!("kb://toc/{norm}"));
    }
    if let Some(tail) = trimmed.strip_prefix("kb://outline/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return Ok(format!("kb://outline/{norm}"));
    }
    if let Some(tail) = trimmed.strip_prefix("kb://claims/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return Ok(format!("kb://claims/{norm}"));
    }
    if let Some(tail) = trimmed.strip_prefix("kb://links/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return Ok(format!("kb://links/{norm}"));
    }
    if trimmed.starts_with("kb://") {
        return Err(KbError::BadRequest(format!(
            "unsupported kb:// URI `{trimmed}`"
        )));
    }
    Ok(trimmed.to_string())
}
