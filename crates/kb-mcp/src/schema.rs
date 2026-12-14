//! Locked 6-tool flat union-free MCP schemas (`kb_query`, `kb_read`, `kb_graph`,
//! `kb_write`, `kb_ingest`, `kb_admin`).
//!
//! Strictly ZERO `anyOf`, `oneOf`, or `allOf` keywords anywhere in any schema
//! (prevents Gemini/Antigravity HTTP 400, Anthropic rejections, and Codex CLI schema corruption).

use serde_json::{Value, json};

pub fn all_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "kb_query",
            "description": "Unified hybrid + <=2-hop CSR PPR + PageIndex L1 tree knowledge query returning L0/L1/L2 hits, temporal conflicts, and compact frontier handles (ppr_next, l1_toc).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Primary search query, exact path, or [[wikilink]]." },
                    "subqueries": { "type": "array", "items": { "type": "string" }, "maxItems": 4, "description": "Optional decomposed subqueries (max 4, replaces deprecated MCP Sampling)." },
                    "mode": { "type": "string", "enum": ["auto", "lexical", "hybrid", "tree"], "description": "Retrieval mode (default: auto)." },
                    "max_hops": { "type": "integer", "minimum": 0, "maximum": 2, "description": "Server-side graph hop ceiling (0..2, default 2)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Maximum hits to return (1..20, default 8)." },
                    "token_budget": { "type": "integer", "minimum": 256, "maximum": 32000, "description": "Progressive L0/L1/L2 token budget (default 2500)." },
                    "trust_filter": { "type": "string", "enum": ["trusted_local", "untrusted_external"], "description": "Optional trust tier filter." },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 date (YYYY-MM-DD) for bi-temporal filtering." },
                    "domain": { "type": "string", "description": "Optional taxonomy domain filter (e.g. 'distributed-systems', 'security')." },
                    "scope": { "type": "string", "description": "Optional taxonomy scope filter (e.g. 'platform', 'backend', 'team')." },
                    "library": { "type": "string", "description": "Optional library or framework name filter." },
                    "version_range": { "type": "string", "description": "Optional version range filter (e.g. '>=1.0,<2.0')." },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional required tag list." },
                    "include_proposed": { "type": "boolean", "description": "Include staged proposed/ notes (default false)." },
                    "local_only": { "type": "boolean", "description": "Force local-only retrieval with zero cloud egress (default false)." }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kb_read",
            "description": "Read a vault path or kb:// URI (snippet, toc, full, frontmatter, claims). Always returns the document's blake3 hash for CAS-guarded writes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": { "type": "string", "description": "Vault-relative path or kb:// URI (kb://doc/..., kb://toc/..., kb://claims/..., kb://status)." },
                    "view": { "type": "string", "enum": ["snippet", "toc", "full", "frontmatter", "claims"], "description": "View projection (default: snippet)." },
                    "section": { "type": "string", "description": "Disambiguated section heading path (e.g. '## Parent > ### Child')." },
                    "line_start": { "type": "integer", "minimum": 1, "description": "1-based start line for snippet view." },
                    "line_end": { "type": "integer", "minimum": 1, "description": "1-based inclusive end line for snippet view." }
                },
                "required": ["target"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kb_graph",
            "description": "Expand 1-2 structural hops from frontier seed_ids[] (max 5) across wikilinks, supersedes/depends_on, claims, synonymy, and optional Git co-change.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "seed_ids": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 5, "description": "Up to 5 seed node keys or vault paths." },
                    "direction": { "type": "string", "enum": ["out", "in", "both"], "description": "Traversal direction (default: both)." },
                    "edge_types": { "type": "array", "items": { "type": "string" }, "description": "Optional edge kind filter (wikilink, supersedes, depends_on, git_cochange, synonymy, extracted_claim)." },
                    "hops": { "type": "integer", "minimum": 1, "maximum": 2, "description": "Hop depth (1 or 2, default 1)." },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 date for bi-temporal edge masking." }
                },
                "required": ["seed_ids"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kb_write",
            "description": "CAS-guarded Obsidian-safe write with flat YAML frontmatter. Refuses pinned: true notes, trust elevation, and proposed/ self-promotion via MCP.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["create", "patch_section", "append", "set_frontmatter", "stage_proposal"], "description": "Write action." },
                    "path": { "type": "string", "description": "Vault-relative Markdown path." },
                    "content": { "type": "string", "description": "Markdown body or section replacement text." },
                    "section": { "type": "string", "description": "Target heading path (or 'kb:auto') for patch_section." },
                    "if_match_hash": { "type": "string", "description": "Expected blake3 hash from kb_read for optimistic concurrency (CAS)." },
                    "unset_fields": { "type": "array", "items": { "type": "string" }, "description": "Frontmatter keys to remove in set_frontmatter." },
                    "title": { "type": "string", "description": "Flat YAML title." },
                    "type": { "type": "string", "enum": ["note", "adr", "spec", "source", "moc", "proposal"], "description": "Flat YAML note type." },
                    "status": { "type": "string", "enum": ["active", "proposed", "deprecated", "superseded"], "description": "Flat YAML lifecycle status." },
                    "trust_tier": { "type": "string", "enum": ["trusted_local", "untrusted_external"], "description": "Flat YAML trust tier (elevation blocked via MCP)." },
                    "pinned": { "type": "boolean", "description": "Flat YAML pinned checkbox (setting true blocked via MCP)." },
                    "privacy": { "type": "string", "enum": ["standard", "local_only"], "description": "Flat YAML cloud egress policy." },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Flat YAML tags list." },
                    "valid_from": { "type": "string", "description": "ISO-8601 valid_from date." },
                    "valid_until": { "type": "string", "description": "ISO-8601 valid_until date." },
                    "supersedes": { "type": "array", "items": { "type": "string" }, "description": "Wikilink targets superseded by this note." },
                    "depends_on": { "type": "array", "items": { "type": "string" }, "description": "Wikilink dependencies." },
                    "domain": { "type": "string", "description": "Flat YAML taxonomy domain." },
                    "scope": { "type": "string", "description": "Flat YAML taxonomy scope." },
                    "library": { "type": "string", "description": "Flat YAML library or framework name." },
                    "version_range": { "type": "string", "description": "Flat YAML version range." },
                    "source_url": { "type": "string", "description": "Canonical external source URL." }
                },
                "required": ["action", "path"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kb_ingest",
            "description": "Ingest a local file, web clip, or PDF text into raw/ with fail-closed untrusted_external provenance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_kind": { "type": "string", "enum": ["local_file", "web_clip", "pdf_text"], "description": "Source kind." },
                    "target_name": { "type": "string", "description": "Relative target filename under raw/." },
                    "content": { "type": "string", "description": "Direct text content to ingest." },
                    "source_path": { "type": "string", "description": "Local file path to read content from." },
                    "source_url": { "type": "string", "description": "Origin URL (locks provenance to untrusted_external)." },
                    "title": { "type": "string", "description": "Optional document title." },
                    "privacy": { "type": "string", "enum": ["standard", "local_only"], "description": "Privacy level." },
                    "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags." },
                    "domain": { "type": "string", "description": "Optional taxonomy domain." },
                    "scope": { "type": "string", "description": "Optional taxonomy scope." },
                    "library": { "type": "string", "description": "Optional library or framework name." },
                    "version_range": { "type": "string", "description": "Optional version range." }
                },
                "required": ["source_kind", "target_name"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kb_admin",
            "description": "Daemon health, spend ledger, temporal conflicts, policy verification, and background reindex/compact jobs (returns pollable job_id). Never deletes user Markdown.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["status", "health", "spend", "conflicts", "verify_policy", "reindex", "compact", "clear_billing_paused"], "description": "Administrative action." },
                    "job_id": { "type": "string", "description": "Job ID to poll when action='status'." },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 date for action='conflicts'." }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        }),
    ]
}

/// Recursively audit a JSON Schema value to guarantee ZERO forbidden union combinators
/// (`anyOf`, `oneOf`, `allOf`) exist anywhere in the tree.
pub fn find_forbidden_schema_keywords(val: &Value, path: &str, violations: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf") {
                    violations.push(format!("{path}.{k}"));
                }
                find_forbidden_schema_keywords(v, &format!("{path}.{k}"), violations);
            }
        }
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                find_forbidden_schema_keywords(item, &format!("{path}[{i}]"), violations);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_tool_schemas_are_strictly_union_free_and_code_intel_free() {
        let tools = all_tool_definitions();
        assert_eq!(tools.len(), 6);
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            vec![
                "kb_query",
                "kb_read",
                "kb_graph",
                "kb_write",
                "kb_ingest",
                "kb_admin"
            ]
        );
        let mut violations = Vec::new();
        for t in &tools {
            find_forbidden_schema_keywords(t, t["name"].as_str().unwrap(), &mut violations);
        }
        assert!(
            violations.is_empty(),
            "forbidden schema union keywords found: {violations:?}"
        );

        let full_json = serde_json::to_string(&tools).unwrap();
        for removed in [
            "lsp_hints",
            "repo_snapshot",
            "\"repo\"",
            "calls, imports, defines",
        ] {
            assert!(
                !full_json.contains(removed),
                "removed code-intel token `{removed}` must not appear in MCP schemas"
            );
        }

        for tool_name in ["kb_query", "kb_write", "kb_ingest"] {
            let tool = tools.iter().find(|t| t["name"] == tool_name).unwrap();
            let props = tool["inputSchema"]["properties"].as_object().unwrap();
            assert!(!props.contains_key("repo"));
            for field in ["domain", "scope", "library", "version_range"] {
                assert!(
                    props.contains_key(field),
                    "{tool_name} must expose taxonomy field `{field}`"
                );
            }
        }

        let admin = tools.iter().find(|t| t["name"] == "kb_admin").unwrap();
        let actions = admin["inputSchema"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap();
        assert!(
            actions.iter().any(|v| v == "clear_billing_paused"),
            "kb_admin action enum must include clear_billing_paused: {actions:?}"
        );
    }
}
