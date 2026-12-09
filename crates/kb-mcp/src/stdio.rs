//! Stdio MCP transport (both direct standalone mode and thin HTTP proxy to a running `127.0.0.1` daemon).

use std::sync::Arc;

use kb_core::{KbError, KbResult};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio_util::sync::CancellationToken;

use crate::protocol::{JsonRpcRequest, JsonRpcResponse, McpDispatcher, PROTOCOL_2026_07_28};

/// Run newline-delimited JSON-RPC 2.0 MCP server directly over stdin/stdout.
pub async fn serve_stdio(dispatcher: Arc<McpDispatcher>) -> KbResult<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    serve_stdio_streams(stdin, stdout, dispatcher).await
}

/// Generic stdio stream runner (exercised directly in integration tests via `tokio::io::duplex`).
pub async fn serve_stdio_streams<R, W>(
    mut reader: R,
    mut writer: W,
    dispatcher: Arc<McpDispatcher>,
) -> KbResult<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<JsonRpcRequest>(trimmed) {
            Ok(req) => {
                dispatcher
                    .dispatch(req, Some(PROTOCOL_2026_07_28), CancellationToken::new())
                    .await
            }
            Err(e) => Some(JsonRpcResponse::err(
                serde_json::Value::Null,
                -32700,
                format!("parse error: {e}"),
                None,
            )),
        };
        if let Some(r) = resp {
            let mut out =
                serde_json::to_string(&r).map_err(|e| KbError::Internal(e.to_string()))?;
            out.push('\n');
            writer.write_all(out.as_bytes()).await?;
            writer.flush().await?;
        }
    }
    Ok(())
}

/// Thin stdio -> HTTP proxy forwarding CLI agent stdio messages to a running `127.0.0.1` `kb serve` daemon.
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
        let req_id = serde_json::from_str::<serde_json::Value>(trimmed)
            .ok()
            .and_then(|v| v.get("id").cloned())
            .unwrap_or(serde_json::Value::Null);
        let mut req = client
            .post(&endpoint)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .header("Mcp-Protocol-Version", PROTOCOL_2026_07_28)
            .body(trimmed.to_string());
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
                let err =
                    JsonRpcResponse::err(req_id, -32000, format!("daemon proxy error: {e}"), None);
                let s = serde_json::to_string(&err).unwrap_or_default();
                stdout.write_all(s.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kb_engine::BrainEngine;
    use tempfile::TempDir;

    #[tokio::test]
    async fn stdio_roundtrip_tools_list_and_query() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        std::fs::write(dir.path().join("wiki/t.md"), "# Test\nHello stdio MCP.\n").unwrap();
        let engine = BrainEngine::open(cfg, true).unwrap();
        engine.reindex_all().await.unwrap();
        let dispatcher = Arc::new(McpDispatcher::new(engine));

        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"kb_query\",\"arguments\":{\"query\":\"stdio MCP\",\"mode\":\"lexical\"}}}\n"
        );
        let reader = BufReader::new(input.as_bytes());
        let mut output = Vec::new();
        serve_stdio_streams(reader, &mut output, dispatcher)
            .await
            .unwrap();
        let text = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("kb_query"));
        assert!(lines[1].contains("wiki/t.md"));
    }
}
