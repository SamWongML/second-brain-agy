//! Official `rmcp 3.13.0` stdio transport (`rmcp::transport::io::stdio` / `stdio_pipes`)
//! plus a spec-compliant stdio -> Streamable HTTP proxy for connecting to a live `kb serve` daemon.

use kb_core::{KbError, KbResult};
use rmcp::service::{RoleServer, ServerInitializeError, ServiceExt};
use rmcp::transport::IntoTransport;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio_util::sync::CancellationToken;

use crate::server_rmcp::{KbMcpServer, PROTOCOL_2026_07_28};

/// Run [`KbMcpServer`] directly over process `stdin`/`stdout` via `rmcp::transport::io::stdio()`.
pub async fn serve_stdio(server: impl Into<KbMcpServer>) -> KbResult<()> {
    serve_stdio_transport(
        server,
        rmcp::transport::io::stdio(),
        CancellationToken::new(),
    )
    .await
}

/// Run [`KbMcpServer`] directly over `rmcp::transport::io::stdio_pipes()` (non-blocking FIFO
/// transport on Linux, falling back cleanly to `stdio()` on macOS/Windows).
pub async fn serve_stdio_pipes(server: impl Into<KbMcpServer>) -> KbResult<()> {
    serve_stdio_transport(
        server,
        rmcp::transport::io::stdio_pipes(),
        CancellationToken::new(),
    )
    .await
}

/// Run [`KbMcpServer`] over any `rmcp`-compatible transport (`(AsyncRead, AsyncWrite)`,
/// `tokio::io::DuplexStream`, `stdio()`, or `stdio_pipes()`) with cooperative cancellation.
pub async fn serve_stdio_transport<T, E, A>(
    server: impl Into<KbMcpServer>,
    transport: T,
    ct: CancellationToken,
) -> KbResult<()>
where
    T: IntoTransport<RoleServer, E, A>,
    E: std::error::Error + Send + Sync + 'static,
{
    let mcp_server = server.into();
    match mcp_server.serve_with_ct(transport, ct).await {
        Ok(running) => {
            let _quit = running
                .waiting()
                .await
                .map_err(|e| KbError::Internal(format!("MCP stdio service task failed: {e}")))?;
            Ok(())
        }
        // Clean EOF before the first request / initialize handshake is a normal exit for stdio pipes.
        Err(ServerInitializeError::ConnectionClosed(_)) | Err(ServerInitializeError::Cancelled) => {
            Ok(())
        }
        Err(err) => Err(KbError::Internal(format!(
            "MCP stdio server initialization failed: {err}"
        ))),
    }
}

/// Thin stdio -> Streamable HTTP proxy forwarding newline-delimited MCP JSON-RPC frames to a
/// running loopback `kb serve` daemon (`POST /mcp`), negotiating RFC 9110
/// `Accept: application/json, text/event-stream`, attaching SEP-2243 `Mcp-Method`/`Mcp-Name`
/// headers for `2026-07-28`, and preserving `Mcp-Session-Id` for legacy sessions.
pub async fn serve_stdio_proxy(daemon_url: &str) -> KbResult<()> {
    let client = reqwest::Client::new();
    let endpoint = format!("{}/mcp", daemon_url.trim_end_matches('/'));
    let mut stdin = BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();
    let mut session_id: Option<String> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = stdin.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = serde_json::from_str::<Value>(trimmed).ok();
        let req_id = parsed
            .as_ref()
            .and_then(|v| v.get("id").cloned())
            .unwrap_or(Value::Null);
        let protocol_version = infer_protocol_version(parsed.as_ref());

        let mut req = client
            .post(&endpoint)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .body(trimmed.to_string());
        if let Some(ref ver) = protocol_version {
            req = req.header("Mcp-Protocol-Version", ver);
            if ver.as_str() >= PROTOCOL_2026_07_28
                && let Some(v) = parsed.as_ref()
                && let Some(method) = v.get("method").and_then(Value::as_str)
            {
                req = req.header("Mcp-Method", method);
                if let Some(name) = extract_sep2243_name(method, v.get("params")) {
                    req = req.header("Mcp-Name", name);
                }
            }
        }
        if let Some(ref sid) = session_id {
            req = req.header("Mcp-Session-Id", sid);
        }

        match req.send().await {
            Ok(resp) => {
                if let Some(sid) = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|v| v.to_str().ok())
                {
                    session_id = Some(sid.to_string());
                }
                let status = resp.status().as_u16();
                let is_sse = resp
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|ct| ct.contains("text/event-stream"));
                let body = resp.text().await.unwrap_or_default();
                if status != 202 && !body.trim().is_empty() {
                    if is_sse {
                        for ev_line in body.lines() {
                            if let Some(data) = ev_line.strip_prefix("data:") {
                                let d = data.trim();
                                if !d.is_empty() {
                                    stdout.write_all(d.as_bytes()).await?;
                                    stdout.write_all(b"\n").await?;
                                }
                            }
                        }
                        stdout.flush().await?;
                    } else {
                        stdout.write_all(body.trim().as_bytes()).await?;
                        stdout.write_all(b"\n").await?;
                        stdout.flush().await?;
                    }
                }
            }
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32000,
                        "message": format!("daemon proxy error: {e}")
                    }
                });
                let s = serde_json::to_string(&err).unwrap_or_default();
                stdout.write_all(s.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }
    }
    Ok(())
}

fn infer_protocol_version(msg: Option<&Value>) -> Option<String> {
    let v = msg?;
    if v.get("method").and_then(Value::as_str) == Some("initialize") {
        return v
            .get("params")
            .and_then(|p| p.get("protocolVersion"))
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    if let Some(meta_ver) = v
        .get("params")
        .and_then(|p| p.get("_meta"))
        .and_then(|m| m.get("io.modelcontextprotocol/protocolVersion"))
        .and_then(Value::as_str)
    {
        return Some(meta_ver.to_owned());
    }
    if v.get("method").and_then(Value::as_str) == Some("server/discover") {
        return Some(PROTOCOL_2026_07_28.to_string());
    }
    None
}

fn extract_sep2243_name(method: &str, params: Option<&Value>) -> Option<String> {
    let params = params?;
    let key = match method {
        "tools/call" | "prompts/get" => "name",
        "resources/read" | "resources/subscribe" | "resources/unsubscribe" => "uri",
        "tasks/get" | "tasks/update" | "tasks/cancel" => "taskId",
        _ => return None,
    };
    params.get(key)?.as_str().map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use kb_engine::BrainEngine;
    use tempfile::TempDir;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    use super::*;
    use crate::schema_flat::find_forbidden_schema_keywords;

    async fn create_stdio_test_vault() -> (TempDir, std::sync::Arc<BrainEngine>) {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::write(
            dir.path().join("secrets/stdio-secret.md"),
            "---\ntitle: Stdio Secret\nstatus: active\n---\n# Secret\nSTDIO_FORBIDDEN_CANARY_999\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/stdio-public.md"),
            "---\ntitle: Stdio Public\nstatus: active\ndomain: transport\n---\n# Stdio\nHello rmcp stdio transport.\n",
        )
        .unwrap();
        let engine = BrainEngine::open(cfg, true).unwrap();
        engine.reindex_all().await.unwrap();
        (dir, engine)
    }

    #[tokio::test]
    async fn stdio_transport_duplex_roundtrip_2026_and_2025() {
        let (_dir, engine) = create_stdio_test_vault().await;

        // 1. 2026-07-28 inline lifecycle over `rmcp` AsyncRwTransport (`tokio::io::duplex`)
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let server_engine = engine.clone();
        let ct = CancellationToken::new();
        let server_task = tokio::spawn(async move {
            serve_stdio_transport(server_engine, server_io, ct)
                .await
                .unwrap();
        });

        let (client_read, mut client_write) = tokio::io::split(client_io);
        let mut lines = BufReader::new(client_read).lines();

        let meta_2026 = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {}
        });

        let discover = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": { "_meta": meta_2026 }
        });
        let list_tools = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": { "_meta": meta_2026 }
        });
        let call_public = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026,
                "name": "kb_query",
                "arguments": { "query": "rmcp stdio transport", "mode": "lexical" }
            }
        });
        let call_secret = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "_meta": meta_2026,
                "name": "kb_query",
                "arguments": { "query": "STDIO_FORBIDDEN_CANARY_999", "mode": "lexical", "local_only": true }
            }
        });

        for frame in [&discover, &list_tools, &call_public, &call_secret] {
            let line = format!("{}\n", serde_json::to_string(frame).unwrap());
            client_write.write_all(line.as_bytes()).await.unwrap();
        }
        client_write.flush().await.unwrap();

        let mut replies = Vec::new();
        for _ in 0..4 {
            let raw = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
                .await
                .expect("timed out reading stdio reply")
                .unwrap()
                .expect("expected JSON-RPC response line");
            replies.push(serde_json::from_str::<Value>(&raw).unwrap());
        }

        // Shut down client writer & drop reader half so DuplexStream sends clean EOF!
        client_write.shutdown().await.unwrap();
        drop(client_write);
        drop(lines);
        tokio::time::timeout(Duration::from_secs(5), server_task)
            .await
            .expect("stdio server should exit on EOF")
            .unwrap();

        let by_id = |id: i64| {
            replies
                .iter()
                .find(|v| v["id"].as_i64() == Some(id))
                .expect("missing reply id")
                .clone()
        };

        let r1 = by_id(1);
        assert!(r1["result"]["capabilities"]["tools"].is_object());
        assert!(r1["result"]["capabilities"]["resources"].is_object());

        let r2 = by_id(2);
        let tools = r2["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 6);
        for tool in tools {
            assert!(
                find_forbidden_schema_keywords(&tool["inputSchema"]).is_empty(),
                "stdio tools/list emitted forbidden schema keywords: {tool}"
            );
        }

        let r3 = by_id(3);
        assert_eq!(r3["result"]["isError"], false);
        let r3_text = r3["result"]["content"][0]["text"].as_str().unwrap();
        assert!(r3_text.contains("wiki/stdio-public.md"), "got: {r3_text}");

        let r4 = by_id(4);
        let r4_text = r4["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!r4_text.contains("STDIO_FORBIDDEN_CANARY_999"));
        assert!(!r4_text.contains("secrets/stdio-secret.md"));
    }

    /// Child harness executed via `std::env::current_exe()` over real OS pipes to exercise
    /// `rmcp::transport::io::stdio_pipes()` end-to-end without blocking the parent test runner.
    #[tokio::test]
    async fn stdio_pipes_child_harness() {
        let Ok(vault_dir) = std::env::var("KB_MCP_STDIO_PIPES_VAULT") else {
            return;
        };
        let mut cfg = kb_core::KbConfig::load_or_default(std::path::Path::new(&vault_dir)).unwrap();
        cfg.cloud.enabled = false;
        let engine = BrainEngine::open(cfg, true).unwrap();
        serve_stdio_pipes(engine).await.unwrap();
    }

    #[test]
    fn stdio_proxy_infers_protocol_version_and_sep2243_headers() {
        let call = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "_meta": { "io.modelcontextprotocol/protocolVersion": "2026-07-28" },
                "name": "kb_query"
            }
        });
        assert_eq!(
            infer_protocol_version(Some(&call)).as_deref(),
            Some("2026-07-28")
        );
        assert_eq!(
            extract_sep2243_name("tools/call", call.get("params")).as_deref(),
            Some("kb_query")
        );

        let task_get = json!({ "taskId": "job_123" });
        assert_eq!(
            extract_sep2243_name("tasks/get", Some(&task_get)).as_deref(),
            Some("job_123")
        );

        let init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-11-25" }
        });
        assert_eq!(
            infer_protocol_version(Some(&init)).as_deref(),
            Some("2025-11-25")
        );
    }

    #[tokio::test]
    async fn stdio_transport_over_real_stdio_pipes() {
        let (dir, _engine) = create_stdio_test_vault().await;
        let exe = std::env::current_exe().expect("current test executable");

        let mut child = Command::new(exe)
            .args([
                "--exact",
                "stdio::tests::stdio_pipes_child_harness",
                "--nocapture",
            ])
            .env("KB_MCP_STDIO_PIPES_VAULT", dir.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child test harness over OS pipes");

        {
            let stdin = child.stdin.as_mut().expect("child stdin pipe");
            // Standard 2025-11-25 initialize -> notifications/initialized -> tools/list -> tools/call
            writeln!(
                stdin,
                "{}",
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": { "name": "stdio-pipes-test", "version": "0.1.0" }
                    }
                })
            )
            .unwrap();
            writeln!(
                stdin,
                "{}",
                json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized"
                })
            )
            .unwrap();
            writeln!(
                stdin,
                "{}",
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {}
                })
            )
            .unwrap();
            writeln!(
                stdin,
                "{}",
                json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "kb_query",
                        "arguments": { "query": "rmcp stdio transport", "mode": "lexical" }
                    }
                })
            )
            .unwrap();
            stdin.flush().unwrap();
        }
        // Close stdin so `stdio_pipes()` observes EOF and exits cleanly.
        drop(child.stdin.take());

        let output = tokio::task::spawn_blocking(move || child.wait_with_output())
            .await
            .unwrap()
            .expect("wait for child harness");
        assert!(
            output.status.success(),
            "stdio_pipes child failed: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout_str = String::from_utf8_lossy(&output.stdout);
        let rpc_replies: Vec<Value> = stdout_str
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.starts_with('{') {
                    serde_json::from_str::<Value>(trimmed)
                        .ok()
                        .filter(|v| v.get("jsonrpc").and_then(Value::as_str) == Some("2.0"))
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(
            rpc_replies.len(),
            3,
            "expected 3 JSON-RPC responses over stdio_pipes(), got stdout:\n{stdout_str}"
        );

        let init_resp = rpc_replies.iter().find(|v| v["id"] == 1).unwrap();
        assert_eq!(init_resp["result"]["protocolVersion"], "2025-11-25");

        let tools_resp = rpc_replies.iter().find(|v| v["id"] == 2).unwrap();
        let tools = tools_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 6);
        for tool in tools {
            assert!(
                find_forbidden_schema_keywords(&tool["inputSchema"]).is_empty(),
                "stdio_pipes tools/list contained forbidden union keyword: {tool}"
            );
        }

        let query_resp = rpc_replies.iter().find(|v| v["id"] == 3).unwrap();
        assert_eq!(query_resp["result"]["isError"], false);
        let query_text = query_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(query_text.contains("wiki/stdio-public.md"));
        assert!(!query_text.contains("STDIO_FORBIDDEN_CANARY_999"));
    }
}
