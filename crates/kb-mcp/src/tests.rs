//! End-to-end verification tests for Phase 1 `rmcp 3.13.0` MCP Transport Cutover.
//!
//! Covers all 7 verification gates:
//! 1. Union-free schema gate (unit + live HTTP `tools/list`, **0 `anyOf`/`oneOf`/`allOf`**)
//! 2. Streamable HTTP RFC 9110 `Accept: application/json, text/event-stream` negotiation +
//!    `2026-07-28` stateless AND `2025-11-25` legacy session lifecycle
//! 3. DNS-rebinding `Host`/`Origin` rejection & non-loopback bind fail-closed guard
//! 4. MCP privacy closure (`kb_query` & `kb_read` NEVER return `local_only` / `secrets/**`)
//! 5. SEP-2663 `tasks/get` + `tasks/cancel` & `kb://` resources (`status`, `doc`, `toc`, `outline`,
//!    `links`) + percent-encoding `%2e%2e` traversal blocks
//! 6. Loopback `GET /health` & bearer-token-authenticated `POST /daemon/proxy` (`.kb/daemon.token`, `0600`)
//! 7. (In `stdio.rs`) Official `rmcp` stdio + real `rmcp::transport::io::stdio_pipes()`

use std::sync::Arc;
use std::time::Duration;

use kb_core::{ReadView, estimate_tokens};
use kb_engine::{
    BrainEngine, HOT_CORE_URI, OutlineRequest, QueryRequest, ReadRequest, SearchRequest,
    TraverseRequest,
};
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::{
    DaemonProxyRequest, DaemonProxyResponse, HealthEndpointResponse, HttpServerConfig, KbMcpServer,
    PROTOCOL_2025_11_25, PROTOCOL_2026_07_28, RunningHttpServer, all_tool_definitions,
    find_forbidden_schema_keywords, read_daemon_token, resolve_loopback_bind_addr,
    spawn_http_server, validate_host_and_origin,
};

struct TestFixture {
    dir: TempDir,
    engine: Arc<BrainEngine>,
    server: RunningHttpServer,
    client: reqwest::Client,
}

async fn setup_live_fixture() -> TestFixture {
    let dir = TempDir::new().unwrap();
    let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
    cfg.cloud.enabled = false;
    cfg.server.host = "127.0.0.1".to_string();
    cfg.server.port = 0;

    std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
    std::fs::write(
        dir.path().join("secrets/private-creds.md"),
        "---\ntitle: Private Creds\nstatus: active\n---\n# Secret\nMCP_FORBIDDEN_SECRET_CANARY_001 see [[public-note]].\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/frontmatter-secret.md"),
        "---\ntitle: Frontmatter Secret\nstatus: active\nprivacy: local_only\n---\n# Internal\nFRONTMATTER_LOCAL_ONLY_CANARY_002\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/target-adr.md"),
        "---\ntitle: Target ADR\ntype: adr\nstatus: active\ndomain: architecture\nlibrary: rmcp\nversion_range: \">=3.0.0, <4.0.0\"\n---\n# Decision\nAdopt official rmcp 3.13.0 Streamable HTTP transport.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/public-note.md"),
        "---\ntitle: Public Note\npinned: true\nstatus: active\ndomain: architecture\n---\n# Overview\nMCP_PUBLIC_MARKER_003 links to [[target-adr]] and [[secrets/private-creds]].\n\n## Details\nSecond Brain hello world.\n",
    )
    .unwrap();

    let engine = BrainEngine::open(cfg.clone(), true).unwrap();
    engine.reindex_all().await.unwrap();

    let http_cfg = HttpServerConfig::from_kb_config(&cfg).with_port(0);
    let server = spawn_http_server(engine.clone(), http_cfg)
        .await
        .expect("spawn live rmcp HTTP server on loopback");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    TestFixture {
        dir,
        engine,
        server,
        client,
    }
}

fn meta_2026(enable_tasks: bool) -> Value {
    let caps = if enable_tasks {
        json!({
            "extensions": {
                "io.modelcontextprotocol/tasks": {}
            }
        })
    } else {
        json!({})
    };
    json!({
        "io.modelcontextprotocol/protocolVersion": PROTOCOL_2026_07_28,
        "io.modelcontextprotocol/clientCapabilities": caps
    })
}

async fn post_mcp_2026(
    client: &reqwest::Client,
    mcp_url: &str,
    method: &str,
    mcp_name: Option<&str>,
    body: Value,
) -> (reqwest::StatusCode, reqwest::header::HeaderMap, Value) {
    let mut req = client
        .post(mcp_url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .header("Mcp-Protocol-Version", PROTOCOL_2026_07_28)
        .header("Mcp-Method", method)
        .json(&body);
    if let Some(name) = mcp_name {
        req = req.header("Mcp-Name", name);
    }
    let resp = req.send().await.expect("HTTP POST /mcp");
    let status = resp.status();
    let headers = resp.headers().clone();
    let text = resp.text().await.unwrap();
    let json_val = parse_json_or_sse(&headers, &text);
    (status, headers, json_val)
}

fn parse_json_or_sse(headers: &reqwest::header::HeaderMap, body: &str) -> Value {
    let is_sse = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream"));
    if is_sse {
        for line in body.lines() {
            if let Some(data) = line.strip_prefix("data:") {
                let d = data.trim();
                if !d.is_empty()
                    && let Ok(v) = serde_json::from_str::<Value>(d)
                {
                    return v;
                }
            }
        }
        panic!("SSE response contained no JSON-RPC data frame:\n{body}");
    }
    serde_json::from_str(body)
        .unwrap_or_else(|e| panic!("failed to parse JSON response ({e}):\n{body}"))
}

// =============================================================================
// Test 1: Union-Free Schema Gate (Unit + Live HTTP `tools/list`)
// =============================================================================

#[tokio::test]
async fn test_1_union_free_schema_gate_unit_and_live_http() {
    // 1a. Unit check across all 7 Phase 2 tool definitions
    let unit_tools = all_tool_definitions();
    assert_eq!(unit_tools.len(), 7);
    let names: Vec<&str> = unit_tools
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![
            "kb_search",
            "kb_outline",
            "kb_read",
            "kb_traverse",
            "kb_propose",
            "kb_ingest",
            "kb_admin"
        ]
    );
    for tool in &unit_tools {
        let violations = find_forbidden_schema_keywords(&tool["inputSchema"]);
        assert!(
            violations.is_empty(),
            "unit tool `{}` has forbidden schema keywords: {violations:?}",
            tool["name"]
        );
        assert_eq!(tool["inputSchema"]["type"], "object");
        assert_eq!(tool["inputSchema"]["additionalProperties"], false);
        assert!(tool["inputSchema"].get("$defs").is_none());
        assert!(tool["inputSchema"].get("definitions").is_none());
    }

    // Verify zero removed code-intel tokens & presence of Phase 2 4-tier params
    let serialized = serde_json::to_string(&unit_tools).unwrap();
    for removed in ["lsp_hints", "repo_snapshot", "\"repo\""] {
        assert!(
            !serialized.contains(removed),
            "removed code-intel token `{removed}` must not exist in MCP schemas"
        );
    }
    let kb_search_props = unit_tools[0]["inputSchema"]["properties"]
        .as_object()
        .unwrap();
    for field in [
        "query",
        "subqueries",
        "domain",
        "scope",
        "library",
        "version_range",
        "version",
        "doc_types",
        "authority_min",
        "tags",
        "as_of",
        "include_deprecated",
        "include_proposed",
        "include_visual",
        "limit",
        "expand_top",
    ] {
        assert!(
            kb_search_props.contains_key(field),
            "kb_search missing expected property `{field}`"
        );
    }
    assert!(
        kb_search_props["include_deprecated"]["description"]
            .as_str()
            .unwrap_or_default()
            .contains("default false"),
        "include_deprecated schema description must document default false: {:?}",
        kb_search_props["include_deprecated"]
    );

    // 1b. Live HTTP `tools/list` check over `rmcp 3.13.0` Streamable HTTP
    let fx = setup_live_fixture().await;
    let mcp_server = KbMcpServer::try_new(fx.engine.clone()).unwrap();
    assert_eq!(mcp_server.tools().len(), 7);

    let (status, _headers, body) = post_mcp_2026(
        &fx.client,
        &fx.server.mcp_url(),
        "tools/list",
        None,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": { "_meta": meta_2026(false) }
        }),
    )
    .await;
    assert_eq!(
        status,
        reqwest::StatusCode::OK,
        "live tools/list failed: {body}"
    );

    let live_tools = body["result"]["tools"].as_array().unwrap();
    assert_eq!(live_tools.len(), 7);
    for tool in live_tools {
        let schema = &tool["inputSchema"];
        let violations = find_forbidden_schema_keywords(schema);
        assert!(
            violations.is_empty(),
            "live HTTP tool `{}` contained forbidden union keywords: {violations:?}\nschema: {schema}",
            tool["name"]
        );
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
    }

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 2: Streamable HTTP RFC 9110 `Accept` Negotiation + 2026-07-28 & 2025-11-25
// =============================================================================

#[tokio::test]
async fn test_2_streamable_http_accept_negotiation_and_dual_era_flows() {
    let fx = setup_live_fixture().await;
    let url = fx.server.mcp_url();

    // 2a. Exact Accept header that v1 broke (`Accept: application/json, text/event-stream`)
    //     on MCP 2026-07-28 stateless `server/discover`
    let (status, headers, discover) = post_mcp_2026(
        &fx.client,
        &url,
        "server/discover",
        None,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "server/discover",
            "params": { "_meta": meta_2026(true) }
        }),
    )
    .await;
    assert_eq!(
        status,
        reqwest::StatusCode::OK,
        "discover failed: {discover}"
    );
    assert_eq!(
        headers
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );
    assert_eq!(discover["result"]["cacheScope"], "private");
    assert!(discover["result"]["ttlMs"].as_u64().is_some());
    assert!(discover["result"]["capabilities"]["tools"].is_object());
    assert!(discover["result"]["capabilities"]["resources"].is_object());
    assert!(
        discover["result"]["capabilities"]["extensions"]["io.modelcontextprotocol/tasks"]
            .is_object()
    );

    // Verify `expand_top: 0` returns compact cards (<= 1,100 tokens, no expanded_section) on live `kb_search`
    let (q_status, _, q_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_search"),
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_search",
                "arguments": {
                    "query": "MCP_PUBLIC_MARKER_003",
                    "expand_top": 0
                }
            }
        }),
    )
    .await;
    assert_eq!(
        q_status,
        reqwest::StatusCode::OK,
        "kb_search failed: {q_body}"
    );
    assert_eq!(q_body["result"]["isError"], false);
    let q_text = q_body["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        estimate_tokens(q_text) <= 1_100,
        "compact kb_search exceeded 1,100 tokens: {}",
        estimate_tokens(q_text)
    );
    let q_inner: Value = serde_json::from_str(q_text).unwrap();
    let cards = q_inner["cards"].as_array().unwrap();
    assert!(!cards.is_empty());
    assert_eq!(cards[0]["path"], "wiki/public-note.md");
    assert!(cards[0].get("expanded_section").is_none());

    // Verify `kb_propose` on `pinned: true` fails closed with POLICY_PINNED_NOTE
    let (w_status, _, w_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_propose"),
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_propose",
                "arguments": {
                    "action": "append",
                    "path": "wiki/public-note.md",
                    "content": "unwanted edit"
                }
            }
        }),
    )
    .await;
    assert_eq!(w_status, reqwest::StatusCode::OK);
    assert_eq!(w_body["result"]["isError"], true);
    assert!(
        w_body["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("POLICY_PINNED_NOTE")
    );

    // 2b. Missing required Accept media types -> 406 Not Acceptable (RFC 9110 spec compliance)
    let bad_accept = fx
        .client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/plain")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_accept.status(), reqwest::StatusCode::NOT_ACCEPTABLE);

    // 2c. MCP 2025-11-25 Legacy Session Flow: initialize -> initialized -> tools/list -> DELETE -> 404
    let init_resp = fx
        .client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_2025_11_25,
                "capabilities": {},
                "clientInfo": { "name": "legacy-client", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
    let session_id = init_resp
        .headers()
        .get("mcp-session-id")
        .expect("2025-11-25 initialize must issue Mcp-Session-Id")
        .to_str()
        .unwrap()
        .to_string();
    let init_headers = init_resp.headers().clone();
    let init_text = init_resp.text().await.unwrap();
    let init_val = parse_json_or_sse(&init_headers, &init_text);
    assert_eq!(init_val["result"]["protocolVersion"], PROTOCOL_2025_11_25);

    // Send `notifications/initialized` with session ID -> 202 Accepted
    let notif_resp = fx
        .client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .header("Mcp-Protocol-Version", PROTOCOL_2025_11_25)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(notif_resp.status(), reqwest::StatusCode::ACCEPTED);

    // Follow-up `tools/list` on legacy session succeeds & returns 7 union-free tools
    let list_resp = fx
        .client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .header("Mcp-Protocol-Version", PROTOCOL_2025_11_25)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
    let list_headers = list_resp.headers().clone();
    let list_text = list_resp.text().await.unwrap();
    let list_val = parse_json_or_sse(&list_headers, &list_text);
    assert_eq!(list_val["result"]["tools"].as_array().unwrap().len(), 7);

    // Terminate legacy session via DELETE /mcp
    let del_resp = fx
        .client
        .delete(&url)
        .header("Mcp-Protocol-Version", PROTOCOL_2025_11_25)
        .header("Mcp-Session-Id", &session_id)
        .send()
        .await
        .unwrap();
    assert!(
        del_resp.status().is_success(),
        "DELETE /mcp failed: {}",
        del_resp.status()
    );

    // Subsequent POST with terminated session ID MUST return 404 Not Found
    let dead_resp = fx
        .client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .header("Mcp-Protocol-Version", PROTOCOL_2025_11_25)
        .header("Mcp-Session-Id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dead_resp.status(), reqwest::StatusCode::NOT_FOUND);

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 3: DNS-Rebinding (`Host`/`Origin`) & Non-Loopback Bind Fail-Closed Guard
// =============================================================================

#[tokio::test]
async fn test_3_dns_rebinding_host_origin_and_non_loopback_bind_rejected() {
    // 3a. Non-loopback bind addresses MUST be rejected fail-closed!
    assert_eq!(
        resolve_loopback_bind_addr("127.0.0.1", 3741)
            .unwrap()
            .to_string(),
        "127.0.0.1:3741"
    );
    assert_eq!(
        resolve_loopback_bind_addr("localhost", 3741)
            .unwrap()
            .to_string(),
        "127.0.0.1:3741"
    );
    assert_eq!(
        resolve_loopback_bind_addr("::1", 3741).unwrap().to_string(),
        "[::1]:3741"
    );
    for forbidden_host in [
        "0.0.0.0",
        "::",
        "192.168.1.50",
        "10.0.0.1",
        "evil.example.com",
    ] {
        assert!(
            resolve_loopback_bind_addr(forbidden_host, 3741).is_err(),
            "non-loopback bind `{forbidden_host}` MUST be rejected"
        );
    }

    // Missing Host header rejected fail-closed
    let empty_headers = http::HeaderMap::new();
    let rel_uri: http::Uri = "/mcp".parse().unwrap();
    assert!(
        validate_host_and_origin(
            &rel_uri,
            &empty_headers,
            &["127.0.0.1".into()],
            &["http://127.0.0.1".into()],
        )
        .is_err()
    );

    // 3b. Live server rejects hostile Host & Origin across `/mcp`, `/health`, and `/daemon/proxy`
    let fx = setup_live_fixture().await;
    let base = fx.server.base_url();

    // Attempt to spawn server with non-loopback host MUST fail before bind!
    let bad_cfg = HttpServerConfig::from_kb_config(&fx.engine.config)
        .with_host("0.0.0.0")
        .with_port(0);
    assert!(spawn_http_server(fx.engine.clone(), bad_cfg).await.is_err());

    // Hostile Host header -> 403 Forbidden on /mcp AND /health
    for (method, path) in [
        ("POST", "/mcp"),
        ("GET", "/health"),
        ("POST", "/daemon/proxy"),
    ] {
        let req = match method {
            "GET" => fx.client.get(format!("{base}{path}")),
            _ => fx
                .client
                .post(format!("{base}{path}"))
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .body("{}"),
        };
        let resp = req.header("Host", "evil.example.com").send().await.unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::FORBIDDEN,
            "hostile Host on {method} {path} must return 403"
        );

        let origin_req = match method {
            "GET" => fx.client.get(format!("{base}{path}")),
            _ => fx
                .client
                .post(format!("{base}{path}"))
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .body("{}"),
        };
        let origin_resp = origin_req
            .header("Origin", "https://evil.example.com")
            .send()
            .await
            .unwrap();
        assert_eq!(
            origin_resp.status(),
            reqwest::StatusCode::FORBIDDEN,
            "hostile Origin on {method} {path} must return 403"
        );
    }

    // Legitimate Obsidian & localhost origins pass cleanly on `/health` and `/mcp`
    for ok_origin in [
        "http://localhost:5173",
        "http://127.0.0.1:8080",
        "app://obsidian.md",
    ] {
        let ok_health = fx
            .client
            .get(format!("{base}/health"))
            .header("Origin", ok_origin)
            .send()
            .await
            .unwrap();
        assert_eq!(
            ok_health.status(),
            reqwest::StatusCode::OK,
            "allowed origin `{ok_origin}` must succeed on /health"
        );
    }

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 4: MCP Privacy Closure (`kb_query` & `kb_read` NEVER Leak `local_only`)
// =============================================================================

#[tokio::test]
async fn test_4_mcp_privacy_closure_over_rmcp_http() {
    let fx = setup_live_fixture().await;
    let url = fx.server.mcp_url();

    // 4a. `kb_search` targeting secrets/** canary MUST return 0 secret hits
    for canary in [
        "MCP_FORBIDDEN_SECRET_CANARY_001",
        "FRONTMATTER_LOCAL_ONLY_CANARY_002",
    ] {
        let (status, _, body) = post_mcp_2026(
            &fx.client,
            &url,
            "tools/call",
            Some("kb_search"),
            json!({
                "jsonrpc": "2.0",
                "id": 40,
                "method": "tools/call",
                "params": {
                    "_meta": meta_2026(false),
                    "name": "kb_search",
                    "arguments": {
                        "query": canary
                    }
                }
            }),
        )
        .await;
        assert_eq!(status, reqwest::StatusCode::OK);
        let full_text = serde_json::to_string(&body).unwrap();
        assert!(
            !full_text.contains(canary),
            "MCP kb_search leaked `{canary}`: {full_text}"
        );
        assert!(!full_text.contains("secrets/private-creds.md"));
        assert!(!full_text.contains("wiki/frontmatter-secret.md"));
    }

    // 4b. `kb_read` targeting `secrets/**`, frontmatter `local_only`, and `kb.toml` MUST fail closed!
    for forbidden_target in [
        "secrets/private-creds.md",
        "kb://doc/secrets/private-creds.md",
        "wiki/frontmatter-secret.md",
        "kb://links/secrets/private-creds.md",
        "kb.toml",
    ] {
        let (status, _, body) = post_mcp_2026(
            &fx.client,
            &url,
            "tools/call",
            Some("kb_read"),
            json!({
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": {
                    "_meta": meta_2026(false),
                    "name": "kb_read",
                    "arguments": {
                        "target": forbidden_target,
                        "view": "full"
                    }
                }
            }),
        )
        .await;
        assert_eq!(status, reqwest::StatusCode::OK);
        assert_eq!(
            body["result"]["isError"], true,
            "kb_read MUST fail closed for `{forbidden_target}`: {body}"
        );
        let text = body["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!text.contains("MCP_FORBIDDEN_SECRET_CANARY_001"));
        assert!(!text.contains("FRONTMATTER_LOCAL_ONLY_CANARY_002"));
        assert!(
            text.contains("POLICY_PRIVACY_BLOCKED") || text.contains("INVALID_PATH"),
            "unexpected error for `{forbidden_target}`: {text}"
        );
    }

    // 4c. Public `kb_read` succeeds cleanly
    let (ok_status, _, ok_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_read"),
        json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_read",
                "arguments": {
                    "target": "wiki/public-note.md",
                    "view": "full"
                }
            }
        }),
    )
    .await;
    assert_eq!(ok_status, reqwest::StatusCode::OK);
    assert_eq!(ok_body["result"]["isError"], false);
    assert!(
        ok_body["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Second Brain hello world.")
    );

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 5: SEP-2663 Tasks (`tasks/get`, `tasks/cancel`) & `kb://` Resources
// =============================================================================

#[tokio::test]
async fn test_5_sep_2663_tasks_and_kb_resources_with_traversal_blocks() {
    let fx = setup_live_fixture().await;
    let url = fx.server.mcp_url();

    // 5a. Start background `compact` job via `kb_admin`, then poll via SEP-2663 `tasks/get`
    let (adm_status, _, adm_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_admin"),
        json!({
            "jsonrpc": "2.0",
            "id": 50,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(true),
                "name": "kb_admin",
                "arguments": { "action": "compact" }
            }
        }),
    )
    .await;
    assert_eq!(adm_status, reqwest::StatusCode::OK);
    let adm_inner: Value =
        serde_json::from_str(adm_body["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let compact_job_id = adm_inner["job_id"].as_str().unwrap().to_string();

    tokio::time::sleep(Duration::from_millis(60)).await;

    let (get_status, _, get_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tasks/get",
        Some(&compact_job_id),
        json!({
            "jsonrpc": "2.0",
            "id": 51,
            "method": "tasks/get",
            "params": {
                "_meta": meta_2026(true),
                "taskId": compact_job_id
            }
        }),
    )
    .await;
    assert_eq!(
        get_status,
        reqwest::StatusCode::OK,
        "tasks/get failed: {get_body}"
    );
    assert_eq!(get_body["result"]["taskId"], compact_job_id);
    assert!(matches!(
        get_body["result"]["status"].as_str(),
        Some("working" | "completed")
    ));

    // Calling `tasks/get` WITHOUT client tasks capability MUST fail per SEP-2663 (`-32021`)
    let (nocap_status, _, nocap_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tasks/get",
        Some(&compact_job_id),
        json!({
            "jsonrpc": "2.0",
            "id": 52,
            "method": "tasks/get",
            "params": {
                "_meta": meta_2026(false),
                "taskId": compact_job_id
            }
        }),
    )
    .await;
    assert_eq!(nocap_status, reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(nocap_body["error"]["code"], -32021);

    // Create a running job and cancel it via SEP-2663 `tasks/cancel`, then confirm `cancelled`
    let (cancel_job_id, _cancel_tok) = fx.engine.jobs.create("reindex", "in-flight test job");
    let (c_status, _, c_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tasks/cancel",
        Some(&cancel_job_id),
        json!({
            "jsonrpc": "2.0",
            "id": 53,
            "method": "tasks/cancel",
            "params": {
                "_meta": meta_2026(true),
                "taskId": cancel_job_id
            }
        }),
    )
    .await;
    assert_eq!(
        c_status,
        reqwest::StatusCode::OK,
        "tasks/cancel failed: {c_body}"
    );

    let (after_status, _, after_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tasks/get",
        Some(&cancel_job_id),
        json!({
            "jsonrpc": "2.0",
            "id": 54,
            "method": "tasks/get",
            "params": {
                "_meta": meta_2026(true),
                "taskId": cancel_job_id
            }
        }),
    )
    .await;
    assert_eq!(after_status, reqwest::StatusCode::OK);
    assert_eq!(after_body["result"]["status"], "cancelled");

    // 5b. `resources/templates/list` exposes doc, toc, outline, links
    let (tpl_status, _, tpl_body) = post_mcp_2026(
        &fx.client,
        &url,
        "resources/templates/list",
        None,
        json!({
            "jsonrpc": "2.0",
            "id": 55,
            "method": "resources/templates/list",
            "params": { "_meta": meta_2026(false) }
        }),
    )
    .await;
    assert_eq!(tpl_status, reqwest::StatusCode::OK);
    let templates: Vec<&str> = tpl_body["result"]["resourceTemplates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["uriTemplate"].as_str().unwrap())
        .collect();
    for expected in [
        "kb://doc/{path}",
        "kb://toc/{path}",
        "kb://outline/{path}",
        "kb://links/{path}",
    ] {
        assert!(
            templates.contains(&expected),
            "missing resource template `{expected}` in {templates:?}"
        );
    }

    // 5c. `resources/list` exposes `kb://standards/hot-core` with BLAKE3 ETag metadata, and
    //     `resources/read` succeeds for hot-core, status, doc, toc, outline, links
    let (lr_status, _, lr_body) = post_mcp_2026(
        &fx.client,
        &url,
        "resources/list",
        None,
        json!({
            "jsonrpc": "2.0",
            "id": 555,
            "method": "resources/list",
            "params": { "_meta": meta_2026(false) }
        }),
    )
    .await;
    assert_eq!(lr_status, reqwest::StatusCode::OK);
    let listed_resources = lr_body["result"]["resources"].as_array().unwrap();
    let hot_entry = listed_resources
        .iter()
        .find(|r| r["uri"].as_str() == Some(HOT_CORE_URI))
        .expect("resources/list must include kb://standards/hot-core");
    let listed_etag = hot_entry["_meta"]["etag"]
        .as_str()
        .expect("hot-core resource must advertise BLAKE3 etag in _meta");
    assert_eq!(listed_etag.len(), 64);

    for (uri, expected_snippet) in [
        (HOT_CORE_URI, "Public Note"),
        ("kb://status", "vault_root"),
        ("kb://doc/wiki/public-note.md", "Second Brain hello world."),
        ("kb://toc/wiki/public-note.md", "Overview"),
        ("kb://outline/wiki/public-note.md", "Details"),
        ("kb://links/wiki/public-note.md", "wiki/target-adr.md"),
    ] {
        let (r_status, _, r_body) = post_mcp_2026(
            &fx.client,
            &url,
            "resources/read",
            Some(uri),
            json!({
                "jsonrpc": "2.0",
                "id": 56,
                "method": "resources/read",
                "params": {
                    "_meta": meta_2026(false),
                    "uri": uri
                }
            }),
        )
        .await;
        assert_eq!(
            r_status,
            reqwest::StatusCode::OK,
            "read `{uri}` failed: {r_body}"
        );
        assert_eq!(r_body["result"]["cacheScope"], "private");
        let text = r_body["result"]["contents"][0]["text"].as_str().unwrap();
        if uri == HOT_CORE_URI {
            assert_eq!(
                r_body["result"]["contents"][0]["_meta"]["etag"].as_str(),
                Some(listed_etag),
                "hot-core ETag must match between resources/list and resources/read"
            );
            assert_eq!(
                r_body["result"]["contents"][0]["mimeType"].as_str(),
                Some("text/markdown")
            );
        }
        assert!(
            text.contains(expected_snippet),
            "resource `{uri}` missing `{expected_snippet}`: {text}"
        );
        assert!(
            !text.contains("MCP_FORBIDDEN_SECRET_CANARY_001")
                && !text.contains("FRONTMATTER_LOCAL_ONLY_CANARY_002"),
            "resource `{uri}` leaked local_only secret canary: {text}"
        );
        if uri.starts_with("kb://links/") {
            // `kb://links/wiki/public-note.md` MUST NOT leak its `[[private-creds]]` local_only neighbor!
            assert!(
                !text.contains("private-creds"),
                "kb://links resource `{uri}` leaked local_only neighbor: {text}"
            );
        }
    }

    // 5d. Percent-encoding traversal (`%2e%2e`, double-encoded `%252e%252e`) & privacy blocks!
    for blocked_uri in [
        "kb://doc/kb.toml",
        "kb://doc/kb%2Etoml",
        "kb://doc/%2e%2e/kb.toml",
        "kb://doc/%252e%252e/kb.toml",
        "kb://doc/wiki/%2e%2e/secrets/private-creds.md",
        "kb://doc/secrets/private-creds.md",
        "kb://doc/secrets%2Fprivate-creds.md",
        "kb://toc/secrets/private-creds.md",
        "kb://outline/%2e%2e/secrets/private-creds.md",
        "kb://outline/wiki/frontmatter-secret.md",
        "kb://links/secrets%2Fprivate-creds.md",
        "kb://links/wiki/frontmatter-secret.md",
    ] {
        let (_st, _, body) = post_mcp_2026(
            &fx.client,
            &url,
            "resources/read",
            Some(blocked_uri),
            json!({
                "jsonrpc": "2.0",
                "id": 57,
                "method": "resources/read",
                "params": {
                    "_meta": meta_2026(false),
                    "uri": blocked_uri
                }
            }),
        )
        .await;
        let full = serde_json::to_string(&body).unwrap();
        assert!(
            body.get("error").is_some()
                && !full.contains("MCP_FORBIDDEN_SECRET_CANARY_001")
                && !full.contains("FRONTMATTER_LOCAL_ONLY_CANARY_002"),
            "resources/read MUST reject `{blocked_uri}` without leakage: {full}"
        );
    }

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 6: Loopback `/health` & Token-Authenticated `/daemon/proxy` (`.kb/daemon.token`)
// =============================================================================

#[tokio::test]
async fn test_6_loopback_health_and_token_authenticated_daemon_proxy() {
    let fx = setup_live_fixture().await;
    let base = fx.server.base_url();
    let kb_dir = fx.dir.path().join(".kb");
    let token_path = fx.server.daemon_token_path().to_path_buf();

    // 6a. `.kb/daemon.token` exists on disk with strict 0600 permissions & matches `read_daemon_token`
    assert!(
        token_path.is_file(),
        "daemon.token must exist at {}",
        token_path.display()
    );
    let disk_token = read_daemon_token(&kb_dir).expect("read_daemon_token must succeed");
    assert_eq!(disk_token, fx.server.daemon_token());
    assert!(disk_token.len() >= 64);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&token_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "daemon.token must have 0600 permissions, got {mode:o}"
        );
    }

    // 6b. `GET /health` returns lightweight daemon metadata
    let health_resp = fx
        .client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(health_resp.status(), reqwest::StatusCode::OK);
    let health: HealthEndpointResponse = health_resp.json().await.unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.pid, std::process::id());
    assert_eq!(health.version, env!("CARGO_PKG_VERSION"));
    assert!(health.daemon_proxy);

    // 6c. `POST /daemon/proxy` rejects missing token (401), wrong token (401), and browser Origin (403)
    let status_req = DaemonProxyRequest::Status;
    let missing_tok = fx
        .client
        .post(format!("{base}/daemon/proxy"))
        .json(&status_req)
        .send()
        .await
        .unwrap();
    assert_eq!(missing_tok.status(), reqwest::StatusCode::UNAUTHORIZED);

    let wrong_tok = fx
        .client
        .post(format!("{base}/daemon/proxy"))
        .header("Authorization", "Bearer wrong-token-value")
        .json(&status_req)
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_tok.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Even WITH the valid token, any browser Origin header MUST be rejected (403)!
    let browser_origin = fx
        .client
        .post(format!("{base}/daemon/proxy"))
        .header("Authorization", format!("Bearer {disk_token}"))
        .header("Origin", "http://localhost:3000")
        .json(&status_req)
        .send()
        .await
        .unwrap();
    assert_eq!(browser_origin.status(), reqwest::StatusCode::FORBIDDEN);

    // 6d. Valid token (no Origin) succeeds for all 5 read-only CLI commands (`LocalCli` context!)
    // Query local_only canary -> succeeds under `CallerContext::LocalCli` (distinct from MCP!)
    let q_resp: DaemonProxyResponse = fx
        .client
        .post(format!("{base}/daemon/proxy"))
        .header("Authorization", format!("Bearer {disk_token}"))
        .json(&DaemonProxyRequest::Query(QueryRequest {
            query: "MCP_FORBIDDEN_SECRET_CANARY_001".to_string(),
            mode: kb_core::QueryMode::Lexical,
            local_only: true,
            ..Default::default()
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(q_resp.ok, "daemon proxy query failed: {q_resp:?}");
    let q_str = serde_json::to_string(&q_resp.data).unwrap();
    assert!(
        q_str.contains("secrets/private-creds.md"),
        "LocalCli daemon proxy query must allow local_only docs locally: {q_str}"
    );

    // Read local_only doc via `kb_read_local`
    let r_resp: DaemonProxyResponse = fx
        .client
        .post(format!("{base}/daemon/proxy"))
        .header("Authorization", format!("Bearer {disk_token}"))
        .json(&DaemonProxyRequest::Read(ReadRequest {
            target: "secrets/private-creds.md".to_string(),
            view: ReadView::Full,
            ..Default::default()
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r_resp.ok, "daemon proxy read failed: {r_resp:?}");
    assert!(
        serde_json::to_string(&r_resp.data)
            .unwrap()
            .contains("MCP_FORBIDDEN_SECRET_CANARY_001")
    );

    // Search, Outline, Traverse, HotCore, Gaps, Status, Spend, Conflicts all return ok: true
    for req in [
        DaemonProxyRequest::Search(SearchRequest {
            query: "MCP_PUBLIC_MARKER_003".to_string(),
            ..Default::default()
        }),
        DaemonProxyRequest::Outline(OutlineRequest {
            target: "wiki/public-note.md".to_string(),
            session_id: None,
        }),
        DaemonProxyRequest::Traverse(TraverseRequest {
            seed_ids: vec!["doc:wiki/public-note.md".to_string()],
            direction: "out".to_string(),
            edge_types: Vec::new(),
            hops: 1,
            as_of: None,
        }),
        DaemonProxyRequest::HotCore,
        DaemonProxyRequest::Gaps {
            window_days: Some(30),
        },
        DaemonProxyRequest::Status,
        DaemonProxyRequest::Spend,
        DaemonProxyRequest::Conflicts { as_of: None },
    ] {
        let resp: DaemonProxyResponse = fx
            .client
            .post(format!("{base}/daemon/proxy"))
            .header("Authorization", format!("Bearer {disk_token}"))
            .json(&req)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            resp.ok && resp.data.is_some(),
            "proxy request {req:?} failed: {resp:?}"
        );
    }

    // 6e. Shutdown removes `.kb/daemon.token` cleanly
    fx.server.shutdown().await.unwrap();
    assert!(
        !token_path.exists(),
        "daemon.token should be cleaned up on server drop"
    );
}

#[tokio::test]
async fn test_7_live_http_kb_traverse_kb_outline_kb_propose_trajectories_and_ingest() {
    let fx = setup_live_fixture().await;
    let url = fx.server.mcp_url();

    // 7a. kb_search -> kb_outline -> kb_read(section_id) -> kb_traverse -> kb_propose
    let (s_status, _, s_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_search"),
        json!({
            "jsonrpc": "2.0",
            "id": 68,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_search",
                "arguments": {
                    "query": "MCP_PUBLIC_MARKER_003"
                }
            }
        }),
    )
    .await;
    assert_eq!(s_status, reqwest::StatusCode::OK);
    assert_eq!(s_body["result"]["isError"], false);

    let (o_status, _, o_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_outline"),
        json!({
            "jsonrpc": "2.0",
            "id": 69,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_outline",
                "arguments": {
                    "target": "wiki/public-note.md"
                }
            }
        }),
    )
    .await;
    assert_eq!(o_status, reqwest::StatusCode::OK);
    assert_eq!(o_body["result"]["isError"], false);
    let o_text = o_body["result"]["content"][0]["text"].as_str().unwrap();
    assert!(o_text.contains("Overview") && o_text.contains("wiki/target-adr.md"));
    assert!(
        !o_text.contains("private-creds"),
        "kb_outline leaked local_only outgoing link: {o_text}"
    );
    let o_json: Value = serde_json::from_str(o_text).unwrap();
    let details_sec = o_json["headings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["title"].as_str() == Some("Details"))
        .expect("Details heading present")["section_id"]
        .as_str()
        .unwrap()
        .to_string();

    let (r_status, _, r_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_read"),
        json!({
            "jsonrpc": "2.0",
            "id": 691,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_read",
                "arguments": {
                    "target": "wiki/public-note.md",
                    "view": "section",
                    "section_id": details_sec,
                    "include_parent": true
                }
            }
        }),
    )
    .await;
    assert_eq!(r_status, reqwest::StatusCode::OK);
    assert_eq!(r_body["result"]["isError"], false);
    let r_text = r_body["result"]["content"][0]["text"].as_str().unwrap();
    assert!(r_text.contains("Second Brain hello world."));

    // kb_traverse expands public wikilink while excluding local_only neighbor
    let (g_status, _, g_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_traverse"),
        json!({
            "jsonrpc": "2.0",
            "id": 70,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_traverse",
                "arguments": {
                    "seed_ids": ["doc:wiki/public-note.md"],
                    "direction": "out",
                    "hops": 1
                }
            }
        }),
    )
    .await;
    assert_eq!(g_status, reqwest::StatusCode::OK);
    assert_eq!(g_body["result"]["isError"], false);
    let g_text = g_body["result"]["content"][0]["text"].as_str().unwrap();
    assert!(g_text.contains("wiki/target-adr.md"), "got: {g_text}");
    assert!(
        !g_text.contains("private-creds"),
        "leaked local_only node: {g_text}"
    );

    // kb_propose(propose_supersession) stages proposal under proposed/ & records trajectory
    let (p_status, _, p_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_propose"),
        json!({
            "jsonrpc": "2.0",
            "id": 701,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_propose",
                "arguments": {
                    "action": "propose_supersession",
                    "path": "adr-target-v2.md",
                    "title": "Target ADR v2",
                    "content": "# Supersedes\nUpgrade rmcp transport.\n",
                    "supersedes": ["[[target-adr]]"],
                    "authority_tier": "decision_record"
                }
            }
        }),
    )
    .await;
    assert_eq!(p_status, reqwest::StatusCode::OK);
    assert_eq!(
        p_body["result"]["isError"], false,
        "kb_propose failed: {p_body}"
    );

    // Verify `kb_read` on `kb://outline/...` and `kb://links/...` preserves custom `sessionId` in `mcp_trajectories`!
    let mut custom_meta = meta_2026(false);
    custom_meta["sessionId"] = json!("sess-custom-77");
    for uri_target in [
        "kb://outline/wiki/public-note.md",
        "kb://links/wiki/public-note.md",
    ] {
        let (st, _, b) = post_mcp_2026(
            &fx.client,
            &url,
            "tools/call",
            Some("kb_read"),
            json!({
                "jsonrpc": "2.0",
                "id": 709,
                "method": "tools/call",
                "params": {
                    "_meta": custom_meta,
                    "name": "kb_read",
                    "arguments": {
                        "target": uri_target
                    }
                }
            }),
        )
        .await;
        assert_eq!(st, reqwest::StatusCode::OK);
        assert_eq!(b["result"]["isError"], false, "kb_read({uri_target}) failed: {b}");
    }

    // Verify all 5 MCP tools recorded into mcp_trajectories and custom session_id was preserved!
    let events = fx.engine.catalog.list_recent_trajectories(50).unwrap();
    assert!(
        events
            .iter()
            .any(|e| e.tool_name == "kb_outline" && e.session_id == "sess-custom-77"),
        "kb_read(kb://outline/...) lost custom session_id in mcp_trajectories: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| e.tool_name == "kb_traverse" && e.session_id == "sess-custom-77"),
        "kb_read(kb://links/...) lost custom session_id in mcp_trajectories: {events:?}"
    );
    let seen: std::collections::HashSet<&str> =
        events.iter().map(|e| e.tool_name.as_str()).collect();
    for expected in [
        "kb_search",
        "kb_outline",
        "kb_read",
        "kb_traverse",
        "kb_propose",
    ] {
        assert!(
            seen.contains(expected),
            "MCP call `{expected}` missing from mcp_trajectories: {seen:?}"
        );
    }

    for admin_action in ["doc_gaps", "eval_summary"] {
        let (a_status, _, a_body) = post_mcp_2026(
            &fx.client,
            &url,
            "tools/call",
            Some("kb_admin"),
            json!({
                "jsonrpc": "2.0",
                "id": 702,
                "method": "tools/call",
                "params": {
                    "_meta": meta_2026(false),
                    "name": "kb_admin",
                    "arguments": { "action": admin_action }
                }
            }),
        )
        .await;
        assert_eq!(a_status, reqwest::StatusCode::OK);
        assert_eq!(
            a_body["result"]["isError"], false,
            "kb_admin({admin_action}) failed: {a_body}"
        );
    }

    // kb_ingest over MCP always runs with is_mcp_agent = true (forces untrusted_external provenance!)
    let (i_status, _, i_body) = post_mcp_2026(
        &fx.client,
        &url,
        "tools/call",
        Some("kb_ingest"),
        json!({
            "jsonrpc": "2.0",
            "id": 71,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_ingest",
                "arguments": {
                    "source_kind": "web_clip",
                    "target_name": "rmcp-notes.md",
                    "title": "RMCP 3.13 Notes",
                    "content": "# RMCP\nOfficial Streamable HTTP transport.\n",
                    "source_url": "https://example.com/rmcp",
                    "domain": "transport",
                    "library": "rmcp",
                    "version_range": ">=3.0.0, <4.0.0"
                }
            }
        }),
    )
    .await;
    assert_eq!(i_status, reqwest::StatusCode::OK);
    assert_eq!(
        i_body["result"]["isError"], false,
        "kb_ingest failed: {i_body}"
    );
    let ingested_raw = std::fs::read_to_string(fx.dir.path().join("raw/rmcp-notes.md")).unwrap();
    assert!(
        ingested_raw.contains("trust_tier: untrusted_external"),
        "MCP kb_ingest must force untrusted_external provenance: {ingested_raw}"
    );

    fx.server.shutdown().await.unwrap();
}

// =============================================================================
// Test 8 & 9: `kb_search` `include_deprecated` Default (`false`) & Filter Pass-Through
// =============================================================================

#[test]
fn test_8_kb_search_args_mapping_wires_doc_types_authority_min_and_deprecated_default() {
    let default_args: crate::tools::KbSearchArgs =
        serde_json::from_value(json!({ "query": "architecture" })).unwrap();
    let default_req = crate::tools::build_search_request(default_args, "s1").unwrap();
    assert!(!default_req.include_deprecated);
    assert!(!default_req.include_proposed);
    assert_eq!(default_req.limit, 8);
    assert_eq!(default_req.expand_top, 0);
    assert!(default_req.doc_types.is_empty());
    assert_eq!(default_req.authority_min, None);

    for tier in [
        "scratch",
        "external_doc",
        "operational_memory",
        "architecture_spec",
        "decision_record",
        "canonical_standard",
    ] {
        let filtered_args: crate::tools::KbSearchArgs = serde_json::from_value(json!({
            "query": "architecture",
            "doc_types": ["adr", "guideline"],
            "authority_min": tier,
            "include_deprecated": true,
            "include_visual": true,
            "limit": 12,
            "expand_top": 1
        }))
        .unwrap();
        let req = crate::tools::build_search_request(filtered_args, "s1").unwrap();
        assert!(req.include_deprecated);
        assert_eq!(req.include_visual, Some(true));
        assert_eq!(req.limit, 12);
        assert_eq!(req.expand_top, 1);
        assert_eq!(
            req.doc_types,
            vec!["adr".to_string(), "guideline".to_string()]
        );
        assert_eq!(req.authority_min.as_deref(), Some(tier));
    }

    // Verify BOTH `version` and `version_range` are forwarded intact without dropping `version`!
    let both_ver_args: crate::tools::KbSearchArgs = serde_json::from_value(json!({
        "query": "rmcp transport",
        "library": "rmcp",
        "version": "3.13.0",
        "version_range": ">=3.0.0, <4.0.0"
    }))
    .unwrap();
    let both_req = crate::tools::build_search_request(both_ver_args, "s2").unwrap();
    assert_eq!(both_req.version.as_deref(), Some("3.13.0"));
    assert_eq!(both_req.version_range.as_deref(), Some(">=3.0.0, <4.0.0"));
}

async fn call_kb_search_card_paths(
    client: &reqwest::Client,
    url: &str,
    id: u64,
    arguments: Value,
) -> Vec<String> {
    let (status, _, body) = post_mcp_2026(
        client,
        url,
        "tools/call",
        Some("kb_search"),
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026(false),
                "name": "kb_search",
                "arguments": arguments
            }
        }),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "kb_search failed: {body}");
    assert_eq!(
        body["result"]["isError"], false,
        "kb_search returned tool error: {body}"
    );
    let inner: Value =
        serde_json::from_str(body["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    inner["cards"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|h| h["path"].as_str().map(str::to_string))
        .collect()
}

#[tokio::test]
async fn test_9_kb_search_excludes_deprecated_by_default_and_enforces_filters() {
    let dir = TempDir::new().unwrap();
    let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
    cfg.cloud.enabled = false;
    cfg.server.host = "127.0.0.1".to_string();
    cfg.server.port = 0;

    std::fs::write(
        dir.path().join("wiki/filter-active-adr.md"),
        "---\ntitle: Active Filter ADR\ntype: adr\nstatus: active\n---\n# Decision\nMCP_FILTER_CANARY_009 architecture decision record.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/filter-active-note.md"),
        "---\ntitle: Active Scratch Note\ntype: note\nstatus: active\n---\n# Scratch\nMCP_FILTER_CANARY_009 scratch note.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/filter-active-standard.md"),
        "---\ntitle: Active Canonical Guideline\ntype: guideline\nstatus: active\n---\n# Standard\nMCP_FILTER_CANARY_009 canonical engineering guideline.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/filter-deprecated-adr.md"),
        "---\ntitle: Deprecated Filter ADR\ntype: adr\nstatus: deprecated\n---\n# Legacy\nMCP_FILTER_CANARY_009 deprecated architecture decision.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("wiki/filter-superseded-note.md"),
        "---\ntitle: Superseded Filter Note\ntype: note\nstatus: superseded\n---\n# Old\nMCP_FILTER_CANARY_009 superseded scratch note.\n",
    )
    .unwrap();

    let engine = BrainEngine::open(cfg.clone(), true).unwrap();
    engine.reindex_all().await.unwrap();

    let http_cfg = HttpServerConfig::from_kb_config(&cfg).with_port(0);
    let server = spawn_http_server(engine.clone(), http_cfg)
        .await
        .expect("spawn live rmcp HTTP server for filter tests");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let url = server.mcp_url();

    // 9a. Default (omitted `include_deprecated`) MUST exclude deprecated & superseded docs.
    let default_paths = call_kb_search_card_paths(
        &client,
        &url,
        90,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15
        }),
    )
    .await;
    assert!(
        default_paths.contains(&"wiki/filter-active-adr.md".to_string()),
        "default search missing active ADR: {default_paths:?}"
    );
    assert!(
        default_paths.contains(&"wiki/filter-active-note.md".to_string()),
        "default search missing active note: {default_paths:?}"
    );
    assert!(
        default_paths.contains(&"wiki/filter-active-standard.md".to_string()),
        "default search missing active standard: {default_paths:?}"
    );
    assert!(
        !default_paths.contains(&"wiki/filter-deprecated-adr.md".to_string()),
        "default search must exclude deprecated docs: {default_paths:?}"
    );
    assert!(
        !default_paths.contains(&"wiki/filter-superseded-note.md".to_string()),
        "default search must exclude superseded docs: {default_paths:?}"
    );

    // 9b. Explicit `include_deprecated: true` MUST include deprecated & superseded docs.
    let with_deprecated = call_kb_search_card_paths(
        &client,
        &url,
        91,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15,
            "include_deprecated": true
        }),
    )
    .await;
    assert!(
        with_deprecated.contains(&"wiki/filter-deprecated-adr.md".to_string()),
        "include_deprecated: true must include deprecated ADR: {with_deprecated:?}"
    );
    assert!(
        with_deprecated.contains(&"wiki/filter-superseded-note.md".to_string()),
        "include_deprecated: true must include superseded note: {with_deprecated:?}"
    );

    // 9c. `doc_types: ["adr"]` passes through to `kb-engine` and filters strictly to ADRs.
    let adr_only = call_kb_search_card_paths(
        &client,
        &url,
        92,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15,
            "doc_types": ["adr"]
        }),
    )
    .await;
    assert!(
        adr_only.contains(&"wiki/filter-active-adr.md".to_string()),
        "doc_types=[adr] missing active ADR: {adr_only:?}"
    );
    assert!(
        !adr_only.contains(&"wiki/filter-active-note.md".to_string())
            && !adr_only.contains(&"wiki/filter-active-standard.md".to_string())
            && !adr_only.contains(&"wiki/filter-deprecated-adr.md".to_string()),
        "doc_types=[adr] leaked non-ADR or deprecated docs: {adr_only:?}"
    );

    // 9d. `doc_types: ["adr", "guideline"]` returns both requested types and excludes `note`.
    let adr_and_guideline = call_kb_search_card_paths(
        &client,
        &url,
        93,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15,
            "doc_types": ["adr", "guideline"]
        }),
    )
    .await;
    assert!(
        adr_and_guideline.contains(&"wiki/filter-active-adr.md".to_string())
            && adr_and_guideline.contains(&"wiki/filter-active-standard.md".to_string()),
        "doc_types=[adr, guideline] missing expected docs: {adr_and_guideline:?}"
    );
    assert!(
        !adr_and_guideline.contains(&"wiki/filter-active-note.md".to_string()),
        "doc_types=[adr, guideline] leaked note doc: {adr_and_guideline:?}"
    );

    // 9e. `authority_min: "decision_record"` excludes `scratch` notes while retaining ADR + guideline.
    let decision_and_up = call_kb_search_card_paths(
        &client,
        &url,
        94,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15,
            "authority_min": "decision_record"
        }),
    )
    .await;
    assert!(
        decision_and_up.contains(&"wiki/filter-active-adr.md".to_string())
            && decision_and_up.contains(&"wiki/filter-active-standard.md".to_string()),
        "authority_min=decision_record missing expected docs: {decision_and_up:?}"
    );
    assert!(
        !decision_and_up.contains(&"wiki/filter-active-note.md".to_string()),
        "authority_min=decision_record leaked scratch note: {decision_and_up:?}"
    );

    // 9f. `authority_min: "canonical_standard"` retains ONLY canonical standards.
    let canonical_only = call_kb_search_card_paths(
        &client,
        &url,
        95,
        json!({
            "query": "MCP_FILTER_CANARY_009",
            "limit": 15,
            "authority_min": "canonical_standard"
        }),
    )
    .await;
    assert!(
        canonical_only.contains(&"wiki/filter-active-standard.md".to_string()),
        "authority_min=canonical_standard missing guideline: {canonical_only:?}"
    );
    assert!(
        !canonical_only.contains(&"wiki/filter-active-adr.md".to_string())
            && !canonical_only.contains(&"wiki/filter-active-note.md".to_string()),
        "authority_min=canonical_standard leaked lower-authority docs: {canonical_only:?}"
    );

    server.shutdown().await.unwrap();
}
