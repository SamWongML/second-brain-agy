//! MCP `kb://` resource handlers with fail-closed percent-encoding traversal & `local_only` privacy guards.
//!
//! Supported URIs:
//! - `kb://standards/hot-core` — Tier-0 prompt-cacheable CAG Hot-Core manifest (with BLAKE3 ETag `_meta`)
//! - `kb://status` — daemon health, index stats, and graph counts
//! - `kb://doc/{path}` — full vault Markdown document + BLAKE3 CAS hash
//! - `kb://outline/{path}` — Tier-2 PageIndex heading tree, metadata, and typed link summary
//! - `kb://toc/{path}` — PageIndex L1 heading outline (legacy alias)
//! - `kb://links/{path}` — 1-hop typed link neighborhood (wikilinks, supersedes, depends_on, claims)
//! - `kb://claims/{path}` — extracted & canonical graph claims for a document

use kb_core::{
    CallerContext, KbError, KbResult, ReadView, normalize_vault_path, validate_mcp_read_path,
};
use kb_engine::{
    BrainEngine, HOT_CORE_URI, OutlineRequest, ReadRequest, ReadResponse, TraverseRequest,
};
use percent_encoding::percent_decode_str;
use rmcp::ErrorData;
use rmcp::model::{
    CacheScope, ErrorCode, JsonObject, ListResourceTemplatesResult, ListResourcesResult,
    MetaObject, ReadResourceResult, Resource, ResourceContents, ResourceTemplate, ResultType,
};
use serde_json::{Value, json};

/// List concrete MCP-visible vault resources (`kb://standards/hot-core`, `kb://status`, and
/// non-`local_only`, non-`proposed/` docs).
pub fn list_resources(engine: &BrainEngine) -> Result<ListResourcesResult, ErrorData> {
    let items = engine.list_resources().map_err(kb_error_to_mcp_error)?;
    let hot_core_meta = engine.compile_hot_core(CallerContext::McpAgent).ok().map(|hot| {
        let mut map = JsonObject::new();
        map.insert("etag".to_string(), json!(hot.etag));
        map.insert("token_count".to_string(), json!(hot.token_count));
        map.insert("max_tokens".to_string(), json!(hot.max_tokens));
        map.insert("truncated".to_string(), json!(hot.truncated));
        map.insert("included_docs".to_string(), json!(hot.included_docs));
        MetaObject(map)
    });

    let resources = items
        .into_iter()
        .map(|(uri, name, mime)| {
            let mut r = Resource::new(uri.clone(), name).with_mime_type(mime);
            if uri == HOT_CORE_URI {
                r = r.with_description(
                    "Tier-0 prompt-cacheable CAG manifest of pinned/canonical org invariants and KB Table of Contents (stable BLAKE3 ETag in _meta)",
                );
                if let Some(ref meta) = hot_core_meta {
                    r = r.with_meta(meta.clone());
                }
            }
            r
        })
        .collect();
    Ok(ListResourcesResult {
        result_type: Some(ResultType::COMPLETE),
        meta: None,
        next_cursor: None,
        ttl_ms: Some(engine.config.server.resource_ttl_ms),
        cache_scope: Some(CacheScope::Private),
        resources,
    })
}

/// List RFC 6570 resource templates advertised by the KB server.
pub fn list_resource_templates(engine: &BrainEngine) -> ListResourceTemplatesResult {
    let templates = vec![
        ResourceTemplate::new("kb://doc/{path}", "Vault Document")
            .with_description("Read full Markdown content and BLAKE3 CAS hash")
            .with_mime_type("text/markdown"),
        ResourceTemplate::new("kb://outline/{path}", "Document PageIndex Outline")
            .with_description(
                "Read Tier-2 PageIndex heading tree, frontmatter metadata, and incoming/outgoing typed link summary",
            )
            .with_mime_type("application/json"),
        ResourceTemplate::new("kb://toc/{path}", "Document L1 Outline (Legacy Alias)")
            .with_description("Read PageIndex L1 heading outline for a document (legacy alias)")
            .with_mime_type("application/json"),
        ResourceTemplate::new("kb://links/{path}", "Document Typed Link Graph")
            .with_description(
                "Read 1-hop incoming/outgoing typed links (wikilinks, supersedes, depends_on, citations)",
            )
            .with_mime_type("application/json"),
        ResourceTemplate::new("kb://claims/{path}", "Document Extracted Claims")
            .with_description("Read extracted and canonical graph claims for a document")
            .with_mime_type("application/json"),
    ];
    ListResourceTemplatesResult {
        result_type: Some(ResultType::COMPLETE),
        meta: None,
        next_cursor: None,
        ttl_ms: Some(engine.config.server.resource_ttl_ms),
        cache_scope: Some(CacheScope::Private),
        resource_templates: templates,
    }
}

/// Strictly decode and validate the `{path}` tail of a `kb://` resource URI against:
/// - invalid UTF-8 percent-sequences and embedded NUL bytes
/// - single- and double-percent-encoded path traversal (`%2e%2e`, `%252e%252e`, `%2f`, `%5c`)
/// - internal/config/override paths (`.kb`, `.git`, `.obsidian`, `kb.toml`, `_graph_overrides.yaml`)
/// - live `LocalOnlyPrivacyFence` patterns (`secrets/**`, `private/**`, `.env*`, `.kb/local_only.ignore`)
pub fn decode_and_validate_mcp_resource_path(
    engine: &BrainEngine,
    raw_tail: &str,
) -> KbResult<String> {
    let trimmed = raw_tail.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.to_ascii_lowercase().contains("%00")
    {
        return Err(KbError::InvalidPath {
            path: raw_tail.to_string(),
        });
    }

    let decoded_once = percent_decode_str(trimmed)
        .decode_utf8()
        .map_err(|_| KbError::InvalidPath {
            path: raw_tail.to_string(),
        })?
        .into_owned();

    if decoded_once.contains('\0')
        || decoded_once.starts_with('/')
        || decoded_once.starts_with('\\')
    {
        return Err(KbError::InvalidPath {
            path: raw_tail.to_string(),
        });
    }

    // Defense-in-depth against double-percent-encoding bypasses (e.g., `%252e%252e%252f`).
    let decoded_twice = percent_decode_str(&decoded_once)
        .decode_utf8()
        .map_err(|_| KbError::InvalidPath {
            path: raw_tail.to_string(),
        })?;
    if decoded_twice != decoded_once {
        if decoded_twice.contains('\0')
            || decoded_twice.starts_with('/')
            || decoded_twice.starts_with('\\')
            || normalize_vault_path(&decoded_twice).is_err()
        {
            return Err(KbError::InvalidPath {
                path: raw_tail.to_string(),
            });
        }
        let norm_twice = normalize_vault_path(&decoded_twice)?;
        validate_mcp_read_path(&norm_twice)?;
        if engine.current_privacy_fence().is_local_only(&norm_twice) {
            return Err(KbError::PrivacyBlocked {
                reason: format!("path `{norm_twice}` is fenced as local_only"),
            });
        }
    }

    let norm = normalize_vault_path(&decoded_once)?;
    validate_mcp_read_path(&norm)?;
    if engine.current_privacy_fence().is_local_only(&norm) {
        return Err(KbError::PrivacyBlocked {
            reason: format!("path `{norm}` is fenced as local_only"),
        });
    }
    Ok(norm)
}

/// Read the 1-hop typed links for a vault document under full fail-closed MCP privacy checks.
pub fn read_document_links_mcp(engine: &BrainEngine, norm_path: &str) -> KbResult<ReadResponse> {
    read_document_links_mcp_with_session(engine, norm_path, None)
}

/// Read the 1-hop typed links for a vault document under full fail-closed MCP privacy checks
/// with explicit session attribution for `mcp_trajectories`.
pub fn read_document_links_mcp_with_session(
    engine: &BrainEngine,
    norm_path: &str,
    session_id: Option<&str>,
) -> KbResult<ReadResponse> {
    // First validate document existence, symlink containment, config protection, and
    // frontmatter `privacy: local_only` using the engine's fail-closed MCP reader.
    let meta_read = engine.kb_read(&ReadRequest {
        target: format!("kb://doc/{norm_path}"),
        view: ReadView::Frontmatter,
        session_id: session_id.map(str::to_string),
        ..Default::default()
    })?;

    let graph = engine.kb_traverse_with_session(
        &TraverseRequest {
            seed_ids: vec![format!("doc:{}", meta_read.path)],
            direction: "both".to_string(),
            edge_types: Vec::new(),
            hops: 1,
            as_of: None,
        },
        CallerContext::McpAgent,
        session_id,
    )?;

    let content = serde_json::to_value(&graph)
        .map_err(|e| KbError::Internal(format!("failed to serialize link graph: {e}")))?;

    Ok(ReadResponse {
        doc_id: meta_read.doc_id,
        path: meta_read.path.clone(),
        uri: format!("kb://links/{}", meta_read.path),
        view: "links".to_string(),
        hash: meta_read.hash,
        content,
        line_start: None,
        line_end: None,
        section_id: None,
        breadcrumb: None,
        expanded_to_parent: None,
        token_count: None,
    })
}

/// Read a `kb://` resource URI for `resources/read`.
pub fn read_resource(engine: &BrainEngine, uri: &str) -> Result<ReadResourceResult, ErrorData> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err(ErrorData::invalid_params(
            "resources/read requires a non-empty `uri`",
            None,
        ));
    }

    if trimmed == HOT_CORE_URI {
        let hot = engine
            .compile_hot_core(CallerContext::McpAgent)
            .map_err(kb_error_to_mcp_error)?;
        let mut meta = JsonObject::new();
        meta.insert("etag".to_string(), json!(hot.etag));
        meta.insert("token_count".to_string(), json!(hot.token_count));
        meta.insert("max_tokens".to_string(), json!(hot.max_tokens));
        meta.insert("truncated".to_string(), json!(hot.truncated));
        meta.insert("included_docs".to_string(), json!(hot.included_docs));
        meta.insert(
            "taxonomy".to_string(),
            serde_json::to_value(&hot.taxonomy).unwrap_or(Value::Null),
        );
        let content = ResourceContents::text(hot.markdown, HOT_CORE_URI)
            .with_mime_type("text/markdown")
            .with_meta(MetaObject(meta));
        return Ok(ReadResourceResult::new(vec![content])
            .with_ttl_ms(engine.config.server.resource_ttl_ms)
            .with_cache_scope(CacheScope::Private));
    }

    let resp = read_kb_uri_mcp(engine, trimmed).map_err(kb_error_to_mcp_error)?;
    let mut meta = JsonObject::new();
    meta.insert("etag".to_string(), json!(resp.hash));
    let text = serde_json::to_string(&resp).map_err(|e| {
        ErrorData::internal_error(format!("failed to serialize resource payload: {e}"), None)
    })?;

    let content = ResourceContents::text(text, trimmed)
        .with_mime_type("application/json")
        .with_meta(MetaObject(meta));
    Ok(ReadResourceResult::new(vec![content])
        .with_ttl_ms(engine.config.server.resource_ttl_ms)
        .with_cache_scope(CacheScope::Private))
}

/// Resolve any supported `kb://` URI (`standards/hot-core`, `status`, `doc`, `outline`, `toc`,
/// `links`, `claims`) under fail-closed MCP read rules. Shared by `resources/read` and `kb_read`.
pub fn read_kb_uri_mcp(engine: &BrainEngine, uri: &str) -> KbResult<ReadResponse> {
    read_kb_uri_mcp_with_session(engine, uri, None)
}

/// Resolve any supported `kb://` URI under fail-closed MCP read rules while preserving explicit
/// `session_id` attribution for `mcp_trajectories` and OpenTelemetry spans.
pub fn read_kb_uri_mcp_with_session(
    engine: &BrainEngine,
    uri: &str,
    session_id: Option<&str>,
) -> KbResult<ReadResponse> {
    let trimmed = uri.trim();
    let sid_owned = session_id.map(str::to_string);
    if trimmed == HOT_CORE_URI {
        return engine.kb_read(&ReadRequest {
            target: HOT_CORE_URI.to_string(),
            view: ReadView::Full,
            session_id: sid_owned,
            ..Default::default()
        });
    }

    if trimmed == "kb://status" {
        return engine.kb_read(&ReadRequest {
            target: "kb://status".to_string(),
            view: ReadView::Full,
            session_id: sid_owned,
            ..Default::default()
        });
    }

    if let Some(tail) = trimmed.strip_prefix("kb://doc/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return engine.kb_read(&ReadRequest {
            target: format!("kb://doc/{norm}"),
            view: ReadView::Full,
            session_id: sid_owned,
            ..Default::default()
        });
    }

    if let Some(tail) = trimmed.strip_prefix("kb://toc/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return engine.kb_read(&ReadRequest {
            target: format!("kb://toc/{norm}"),
            view: ReadView::Toc,
            session_id: sid_owned,
            ..Default::default()
        });
    }

    if let Some(tail) = trimmed.strip_prefix("kb://outline/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        let outline = engine.kb_outline(
            &OutlineRequest {
                target: norm.clone(),
                session_id: sid_owned,
            },
            CallerContext::McpAgent,
        )?;
        let content = serde_json::to_value(&outline)
            .map_err(|e| KbError::Internal(format!("failed to serialize outline: {e}")))?;
        return Ok(ReadResponse {
            doc_id: Some(outline.doc_id),
            path: outline.path.clone(),
            uri: format!("kb://outline/{}", outline.path),
            view: "outline".to_string(),
            hash: outline.blake3_hash,
            content,
            line_start: None,
            line_end: None,
            section_id: None,
            breadcrumb: None,
            expanded_to_parent: None,
            token_count: Some(outline.token_count),
        });
    }

    if let Some(tail) = trimmed.strip_prefix("kb://links/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return read_document_links_mcp_with_session(engine, &norm, session_id);
    }

    if let Some(tail) = trimmed.strip_prefix("kb://claims/") {
        let norm = decode_and_validate_mcp_resource_path(engine, tail)?;
        return engine.kb_read(&ReadRequest {
            target: format!("kb://claims/{norm}"),
            view: ReadView::Claims,
            session_id: sid_owned,
            ..Default::default()
        });
    }

    Err(KbError::BadRequest(format!(
        "unsupported kb:// resource URI `{trimmed}`"
    )))
}

/// Convert a domain [`KbError`] into an `rmcp::ErrorData` with structured error code metadata.
pub fn kb_error_to_mcp_error(err: KbError) -> ErrorData {
    let data: Value = json!({ "code": err.code() });
    match &err {
        KbError::NotFound(_) | KbError::SectionNotFound { .. } => {
            ErrorData::resource_not_found(err.to_string(), Some(data))
        }
        KbError::InvalidPath { .. } | KbError::BadRequest(_) => {
            ErrorData::invalid_params(err.to_string(), Some(data))
        }
        KbError::PrivacyBlocked { .. }
        | KbError::PinnedNoteProtected { .. }
        | KbError::TrustElevationBlocked { .. }
        | KbError::LicenseBlocked { .. } => {
            ErrorData::new(ErrorCode(-32003), err.to_string(), Some(data))
        }
        _ => ErrorData::new(ErrorCode(-32000), err.to_string(), Some(data)),
    }
}
