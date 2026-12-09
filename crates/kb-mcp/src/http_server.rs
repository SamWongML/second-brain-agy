//! Dual-Era MCP Streamable HTTP Server (`2026-07-28` stateless + `2025-11-25` legacy session mode).
//!
//! Security & transport guarantees:
//! - Strictly bound to `127.0.0.1`
//! - Strict `Host` allowlist (`allowed_hosts`) & `Origin` allowlist (`allowed_origins`) against DNS-rebinding/CSRF
//! - Always sets `X-Accel-Buffering: no`
//! - SSE mode (`Accept: text/event-stream`): emits `: keepalive\n\n` every `sse_keep_alive_ms` (default 500ms)
//!   and monitors client disconnect to trigger cooperative per-request `CancellationToken::cancel()` (`2026-07-28` close-to-cancel)
//! - Generic `serve_http_connection<S>` runs identically over `TcpStream` and `tokio::io::duplex` for full wire-level testing.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;
use kb_core::{KbError, KbResult};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::protocol::{
    JsonRpcRequest, JsonRpcResponse, McpDispatcher, PROTOCOL_2025_11_25, PROTOCOL_2026_07_28,
};

#[derive(Clone)]
pub struct HttpMcpServer {
    pub dispatcher: Arc<McpDispatcher>,
    pub sessions: Arc<DashMap<String, String>>, // session_id -> protocol_version
}

impl HttpMcpServer {
    pub fn new(dispatcher: Arc<McpDispatcher>) -> Self {
        Self {
            dispatcher,
            sessions: Arc::new(DashMap::new()),
        }
    }

    /// Bind strictly to `127.0.0.1:<port>` (or configured loopback host) and serve MCP Streamable HTTP.
    pub async fn listen_and_serve(&self) -> KbResult<()> {
        let cfg = &self.dispatcher.engine.config.server;
        let addr = resolve_loopback_bind_addr(&cfg.host, cfg.port)?;

        let listener = TcpListener::bind(addr).await?;
        tracing::info!("kb MCP Streamable HTTP listening on http://{addr}/mcp");

        loop {
            let (stream, _) = listener.accept().await?;
            let srv = self.clone();
            tokio::spawn(async move {
                let _ = serve_http_connection(stream, srv).await;
            });
        }
    }

    pub fn validate_host_and_origin(
        &self,
        host_header: Option<&str>,
        origin_header: Option<&str>,
    ) -> Result<(), &'static str> {
        let cfg = &self.dispatcher.engine.config.server;
        let Some(host) = host_header else {
            return Err("missing Host header (HTTP/1.1 DNS-rebinding protection)");
        };
        let bare_host = strip_host_port(host);
        let allowed = cfg
            .allowed_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(bare_host));
        if !allowed {
            return Err("forbidden Host header (DNS-rebinding protection)");
        }
        if let Some(origin) = origin_header {
            let norm_origin = strip_origin_port(origin);
            let allowed = cfg
                .allowed_origins
                .iter()
                .any(|o| strip_origin_port(o).eq_ignore_ascii_case(&norm_origin));
            if !allowed {
                return Err("forbidden Origin header (CSRF protection)");
            }
        }
        Ok(())
    }
}

/// Resolve allowed loopback host names (`127.0.0.1`, `localhost`, `::1`) into a strict loopback `SocketAddr`.
pub fn resolve_loopback_bind_addr(host: &str, port: u16) -> KbResult<SocketAddr> {
    let normalized = match host.trim() {
        "localhost" => format!("127.0.0.1:{port}"),
        "::1" | "[::1]" => format!("[::1]:{port}"),
        other => format!("{other}:{port}"),
    };
    let addr: SocketAddr = normalized
        .parse()
        .map_err(|e| KbError::BadRequest(format!("invalid bind address `{normalized}`: {e}")))?;
    if !addr.ip().is_loopback() {
        return Err(KbError::BadRequest(format!(
            "refusing non-loopback bind address `{addr}`"
        )));
    }
    Ok(addr)
}

fn strip_host_port(host: &str) -> &str {
    let trimmed = host.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end) = rest.find(']')
    {
        return &rest[..end];
    }
    trimmed.split(':').next().unwrap_or(trimmed)
}

fn strip_origin_port(origin: &str) -> String {
    let trimmed = origin.trim().trim_end_matches('/');
    if let Ok(parsed) = url::Url::parse(trimmed)
        && let Some(host) = parsed.host_str()
    {
        return format!("{}://{}", parsed.scheme(), host);
    }
    trimmed.to_string()
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request<S: AsyncRead + Unpin>(
    stream: &mut S,
) -> std::io::Result<Option<ParsedHttpRequest>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "incomplete HTTP headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HTTP headers exceed 64 KiB",
            ));
        }
    };

    let mut hdr_storage = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut hdr_storage);
    match req.parse(&buf[..header_end]) {
        Ok(httparse::Status::Complete(_)) => {}
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "malformed HTTP request",
            ));
        }
    }

    let method = req.method.unwrap_or("GET").to_string();
    let path = req.path.unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    for h in req.headers.iter() {
        headers.insert(
            h.name.to_ascii_lowercase(),
            String::from_utf8_lossy(h.value).trim().to_string(),
        );
    }

    let max_body = 16 * 1024 * 1024;
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|te| te.to_ascii_lowercase().contains("chunked"));

    let body = if is_chunked {
        read_chunked_body(stream, &buf[header_end..], max_body).await?
    } else {
        let content_len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if content_len > max_body {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "request body exceeds 16 MiB",
            ));
        }
        let mut b = buf[header_end..].to_vec();
        while b.len() < content_len {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            b.extend_from_slice(&tmp[..n]);
        }
        b.truncate(content_len);
        b
    };

    Ok(Some(ParsedHttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

async fn read_chunked_body<S: AsyncRead + Unpin>(
    stream: &mut S,
    initial: &[u8],
    max_body: usize,
) -> std::io::Result<Vec<u8>> {
    let mut raw = initial.to_vec();
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut cursor = 0usize;

    loop {
        // Ensure we have the chunk-size line ending in \r\n
        let line_end = loop {
            if let Some(rel) = raw[cursor..].windows(2).position(|w| w == b"\r\n") {
                break cursor + rel;
            }
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "incomplete chunked size line",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        };

        let size_line = String::from_utf8_lossy(&raw[cursor..line_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid chunked hex size")
        })?;
        cursor = line_end + 2;

        if chunk_size == 0 {
            // Read optional trailer + terminating \r\n
            break;
        }
        if out.len().saturating_add(chunk_size) > max_body {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "chunked request body exceeds 16 MiB",
            ));
        }

        let need = cursor + chunk_size + 2;
        while raw.len() < need {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "incomplete chunked body",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&raw[cursor..cursor + chunk_size]);
        cursor += chunk_size + 2;
    }
    Ok(out)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

/// Serve a single HTTP/1.1 connection over any `AsyncRead + AsyncWrite + Unpin` stream
/// (`TcpStream` in production, `tokio::io::duplex` in integration tests).
pub async fn serve_http_connection<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    server: HttpMcpServer,
) -> std::io::Result<()> {
    let Some(req) = read_http_request(&mut stream).await? else {
        return Ok(());
    };

    // 1. Host & Origin DNS-rebinding / CSRF protection
    let host_hdr = req.headers.get("host").map(String::as_str);
    let origin_hdr = req.headers.get("origin").map(String::as_str);
    if let Err(reason) = server.validate_host_and_origin(host_hdr, origin_hdr) {
        let body = serde_json::json!({ "error": reason }).to_string();
        return write_json_response(&mut stream, "403 Forbidden", &body, &[]).await;
    }

    let path_only = req.path.split('?').next().unwrap_or("/");

    // 2. Local health endpoint
    if req.method == "GET" && path_only == "/health" {
        let body = match server.dispatcher.engine.health_report() {
            Ok(h) => serde_json::to_string(&h).unwrap_or_else(|_| "{}".into()),
            Err(e) => serde_json::json!({ "status": "error", "error": e.to_string() }).to_string(),
        };
        return write_json_response(&mut stream, "200 OK", &body, &[]).await;
    }

    if path_only != "/mcp" && path_only != "/" {
        let body = serde_json::json!({ "error": "not found" }).to_string();
        return write_json_response(&mut stream, "404 Not Found", &body, &[]).await;
    }

    // 3. Legacy 2025-11-25 session termination: DELETE /mcp
    if req.method == "DELETE" {
        if let Some(sid) = req.headers.get("mcp-session-id") {
            server.sessions.remove(sid);
        }
        return write_empty_response(&mut stream, "204 No Content", &[]).await;
    }

    if req.method != "POST" {
        let body = serde_json::json!({ "error": "method not allowed; use POST /mcp" }).to_string();
        return write_json_response(&mut stream, "405 Method Not Allowed", &body, &[]).await;
    }

    // 4. Parse JSON-RPC 2.0 body
    let rpc_req: JsonRpcRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            let err_resp = JsonRpcResponse::err(
                serde_json::Value::Null,
                -32700,
                format!("parse error: {e}"),
                None,
            );
            let body = serde_json::to_string(&err_resp).unwrap_or_default();
            return write_json_response(&mut stream, "400 Bad Request", &body, &[]).await;
        }
    };

    let proto_hdr = req.headers.get("mcp-protocol-version").map(String::as_str);
    let legacy_enabled = server.dispatcher.engine.config.server.legacy_session_mode;

    // 5. Dual-era session validation:
    //    - 2026-07-28 requests are stateless (no Mcp-Session-Id required!)
    //    - Legacy 2025-11-25 `initialize` creates and returns a new Mcp-Session-Id
    //    - If a client supplies an unknown Mcp-Session-Id under legacy mode, return 404
    let mut extra_headers: Vec<(String, String)> = Vec::new();
    if let Some(sid) = req.headers.get("mcp-session-id")
        && legacy_enabled
        && rpc_req.method != "initialize"
        && proto_hdr != Some(PROTOCOL_2026_07_28)
        && !server.sessions.contains_key(sid)
    {
        let body = serde_json::json!({ "error": "unknown Mcp-Session-Id" }).to_string();
        return write_json_response(&mut stream, "404 Not Found", &body, &[]).await;
    }

    let is_initialize = rpc_req.method == "initialize";
    let requested_init_ver = if is_initialize {
        rpc_req
            .params
            .get("protocolVersion")
            .and_then(|v| v.as_str())
    } else {
        None
    };
    let negotiated_ver = if rpc_req.method == "server/discover"
        || requested_init_ver == Some(PROTOCOL_2026_07_28)
        || (requested_init_ver.is_none() && proto_hdr == Some(PROTOCOL_2026_07_28))
    {
        PROTOCOL_2026_07_28
    } else if is_initialize {
        PROTOCOL_2025_11_25
    } else {
        proto_hdr.unwrap_or(PROTOCOL_2026_07_28)
    };
    let issued_session = if is_initialize && legacy_enabled {
        let sid = Uuid::new_v4().to_string();
        server
            .sessions
            .insert(sid.clone(), negotiated_ver.to_string());
        Some(sid)
    } else {
        None
    };
    extra_headers.push((
        "Mcp-Protocol-Version".to_string(),
        negotiated_ver.to_string(),
    ));
    if let Some(sid) = issued_session {
        extra_headers.push(("Mcp-Session-Id".to_string(), sid));
    }

    // Notifications (no id) -> 202 Accepted
    if rpc_req.id.is_none() {
        let _ = server
            .dispatcher
            .dispatch(rpc_req, proto_hdr, CancellationToken::new())
            .await;
        return write_empty_response(&mut stream, "202 Accepted", &extra_headers).await;
    }

    // 6. Decide SSE vs direct JSON response based on Accept header
    let accept = req
        .headers
        .get("accept")
        .map(String::as_str)
        .unwrap_or("application/json");
    let wants_sse = accept.contains("text/event-stream") && !accept.starts_with("application/json");

    if wants_sse {
        let keepalive_ms = server
            .dispatcher
            .engine
            .config
            .server
            .sse_keep_alive_ms
            .max(50);
        serve_sse_response(
            &mut stream,
            &server,
            rpc_req,
            proto_hdr,
            &extra_headers,
            keepalive_ms,
        )
        .await
    } else {
        let resp_opt = server
            .dispatcher
            .dispatch(rpc_req, proto_hdr, CancellationToken::new())
            .await;
        let body = match resp_opt {
            Some(r) => serde_json::to_string(&r).unwrap_or_else(|_| "{}".into()),
            None => "{}".to_string(),
        };
        write_json_response(&mut stream, "200 OK", &body, &extra_headers).await
    }
}

async fn serve_sse_response<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    server: &HttpMcpServer,
    rpc_req: JsonRpcRequest,
    proto_hdr: Option<&str>,
    extra_headers: &[(String, String)],
    keepalive_ms: u64,
) -> std::io::Result<()> {
    let cancel = CancellationToken::new();
    let cancel_bg = cancel.clone();
    let dispatcher = server.dispatcher.clone();
    let proto_owned = proto_hdr.map(str::to_string);

    let handle = tokio::spawn(async move {
        dispatcher
            .dispatch(rpc_req, proto_owned.as_deref(), cancel_bg)
            .await
    });
    serve_sse_task(stream, handle, cancel, extra_headers, keepalive_ms).await
}

async fn serve_sse_task<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    mut handle: tokio::task::JoinHandle<Option<JsonRpcResponse>>,
    cancel: CancellationToken,
    extra_headers: &[(String, String)],
    keepalive_ms: u64,
) -> std::io::Result<()> {
    // Write SSE response headers immediately with X-Accel-Buffering: no
    let mut head = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n",
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let mut keepalive = tokio::time::interval(Duration::from_millis(keepalive_ms));
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Skip immediate first tick
    keepalive.tick().await;

    let mut disconnect_buf = [0u8; 16];
    let resp_opt = loop {
        tokio::select! {
            res = &mut handle => {
                break res.ok().flatten();
            }
            _ = keepalive.tick() => {
                if stream.write_all(b": keepalive\n\n").await.is_err() || stream.flush().await.is_err() {
                    cancel.cancel();
                    return Ok(());
                }
            }
            read_res = stream.read(&mut disconnect_buf) => {
                // Client closed stream -> 2026-07-28 close-to-cancel abort!
                if matches!(read_res, Ok(0) | Err(_)) {
                    cancel.cancel();
                    return Ok(());
                }
            }
        }
    };

    if let Some(resp) = resp_opt {
        let payload = serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into());
        let frame = format!("event: message\ndata: {payload}\n\n");
        let _ = stream.write_all(frame.as_bytes()).await;
        let _ = stream.flush().await;
    }
    Ok(())
}

async fn write_json_response<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: &str,
    body: &str,
    extra_headers: &[(String, String)],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Accel-Buffering: no\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

async fn write_empty_response<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: &str,
    extra_headers: &[(String, String)],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nX-Accel-Buffering: no\r\nConnection: close\r\n"
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use kb_engine::BrainEngine;
    use tempfile::TempDir;

    async fn roundtrip_http(server: HttpMcpServer, raw_req: &str) -> String {
        let (mut client, srv_stream) = tokio::io::duplex(64 * 1024);
        let h = tokio::spawn(async move {
            let _ = serve_http_connection(srv_stream, server).await;
        });
        client.write_all(raw_req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).await.unwrap();
        let _ = h.await;
        resp
    }

    async fn mk_test_server() -> (TempDir, HttpMcpServer) {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        std::fs::write(
            dir.path().join("wiki/hello.md"),
            "---\ntitle: Hello Note\npinned: true\nstatus: active\n---\n# Intro\nSecond Brain hello world.\n",
        )
        .unwrap();
        let engine = BrainEngine::open(cfg, true).unwrap();
        engine.reindex_all().await.unwrap();
        let dispatcher = Arc::new(McpDispatcher::new(engine));
        (dir, HttpMcpServer::new(dispatcher))
    }

    #[tokio::test]
    async fn blocks_dns_rebinding_host_and_csrf_origin() {
        let (_dir, srv) = mk_test_server().await;
        let bad_host =
            "POST /mcp HTTP/1.1\r\nHost: evil.attacker.com\r\nContent-Length: 2\r\n\r\n{}";
        let resp1 = roundtrip_http(srv.clone(), bad_host).await;
        assert!(resp1.starts_with("HTTP/1.1 403 Forbidden"));

        let bad_origin = "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{}";
        let resp2 = roundtrip_http(srv.clone(), bad_origin).await;
        assert!(resp2.starts_with("HTTP/1.1 403 Forbidden"));

        let missing_host = "POST /mcp HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
        let resp3 = roundtrip_http(srv, missing_host).await;
        assert!(resp3.starts_with("HTTP/1.1 403 Forbidden"));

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
        assert!(resolve_loopback_bind_addr("0.0.0.0", 3741).is_err());
    }

    #[tokio::test]
    async fn supports_chunked_transfer_encoding_and_midflight_sse_cancel() {
        let (_dir, srv) = mk_test_server().await;

        // 1. Chunked HTTP/1.1 POST /mcp request body
        let part1 = r#"{"jsonrpc":"2.0","id":77,"#;
        let part2 = r#""method":"ping","params":{}}"#;
        let chunked_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nTransfer-Encoding: chunked\r\nAccept: application/json\r\n\r\n{:x}\r\n{part1}\r\n{:x}\r\n{part2}\r\n0\r\n\r\n",
            part1.len(),
            part2.len()
        );
        let resp = roundtrip_http(srv.clone(), &chunked_req).await;
        assert!(resp.contains("HTTP/1.1 200 OK"), "resp: {resp}");
        assert!(resp.contains("\"id\":77"), "resp: {resp}");

        // 2. Real production `serve_sse_task` mid-flight keepalive + close-to-cancel test:
        //    Verify SSE emits `: keepalive\n\n` while task is in flight, then dropping client
        //    cancels the real `CancellationToken` immediately without hanging!
        let (mut client, mut srv_stream) = tokio::io::duplex(4096);
        let cancel = CancellationToken::new();
        let cancel_bg = cancel.clone();
        let slow_handle = tokio::spawn(async move {
            cancel_bg.cancelled().await;
            None
        });
        let cancel_for_sse = cancel.clone();
        let server_task = tokio::spawn(async move {
            serve_sse_task(&mut srv_stream, slow_handle, cancel_for_sse, &[], 40)
                .await
                .unwrap();
        });
        let mut received = Vec::new();
        let mut chunk = [0u8; 256];
        // Wait until we receive both SSE headers AND at least one `: keepalive\n\n` frame
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while tokio::time::Instant::now() < deadline {
            let n = tokio::time::timeout(Duration::from_millis(250), client.read(&mut chunk))
                .await
                .expect("expected SSE bytes")
                .unwrap();
            received.extend_from_slice(&chunk[..n]);
            if String::from_utf8_lossy(&received).contains(": keepalive\n\n") {
                break;
            }
        }
        let text = String::from_utf8_lossy(&received);
        assert!(text.contains("X-Accel-Buffering: no"));
        assert!(text.contains(": keepalive\n\n"));

        // Drop client stream mid-flight -> server MUST cancel CancellationToken and finish cleanly!
        drop(client);
        tokio::time::timeout(Duration::from_secs(2), server_task)
            .await
            .expect("serve_sse_task must terminate immediately on disconnect")
            .unwrap();
        assert!(cancel.is_cancelled());
    }

    #[tokio::test]
    async fn supports_stateless_2026_07_28_discover_resources_and_tools_over_sse() {
        let (_dir, srv) = mk_test_server().await;

        // 1. 2026-07-28 stateless server/discover (zero session handshake needed!)
        let discover_body = r#"{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{}}"#;
        let req1 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Protocol-Version: 2026-07-28\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{discover_body}",
            discover_body.len()
        );
        let resp1 = roundtrip_http(srv.clone(), &req1).await;
        assert!(resp1.contains("HTTP/1.1 200 OK"));
        assert!(resp1.contains("X-Accel-Buffering: no"));
        assert!(resp1.contains("Mcp-Protocol-Version: 2026-07-28"));
        assert!(resp1.contains("\"cacheScope\":\"private\""));
        assert!(resp1.contains("\"ttlMs\""));
        assert!(resp1.contains("io.modelcontextprotocol/tasks"));

        // 2. SSE Streamable HTTP tools/call -> kb_write on pinned note fails closed inside content[0].text!
        let call_body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"kb_write","arguments":{"action":"append","path":"wiki/hello.md","content":"evil"}}}"#;
        let req2 = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost:3741\r\nMcp-Protocol-Version: 2026-07-28\r\nAccept: text/event-stream\r\nContent-Length: {}\r\n\r\n{call_body}",
            call_body.len()
        );
        let resp2 = roundtrip_http(srv.clone(), &req2).await;
        assert!(resp2.contains("Content-Type: text/event-stream"));
        assert!(resp2.contains("X-Accel-Buffering: no"));
        assert!(resp2.contains("event: message\ndata: "));
        assert!(resp2.contains("POLICY_PINNED_NOTE"));

        // 3. Dual-exposed kb:// resources/read
        let res_body = r#"{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"kb://doc/wiki/hello.md"}}"#;
        let req3 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{res_body}",
            res_body.len()
        );
        let resp3 = roundtrip_http(srv, &req3).await;
        assert!(resp3.contains("Second Brain hello world."));
        assert!(resp3.contains("\"cacheScope\":\"private\""));
    }

    #[tokio::test]
    async fn supports_legacy_2025_11_25_session_lifecycle_and_delete() {
        let (_dir, srv) = mk_test_server().await;

        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
        let req1 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{init_body}",
            init_body.len()
        );
        let resp1 = roundtrip_http(srv.clone(), &req1).await;
        assert!(resp1.contains("HTTP/1.1 200 OK"));
        let sid_line = resp1
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("mcp-session-id:"))
            .expect("must issue Mcp-Session-Id");
        let sid = sid_line.split(':').nth(1).unwrap().trim().to_string();

        // Valid session succeeds
        let ping_body = r#"{"jsonrpc":"2.0","id":2,"method":"ping","params":{}}"#;
        let req2 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Session-Id: {sid}\r\nContent-Length: {}\r\n\r\n{ping_body}",
            ping_body.len()
        );
        let resp2 = roundtrip_http(srv.clone(), &req2).await;
        assert!(resp2.contains("HTTP/1.1 200 OK"));

        // DELETE /mcp terminates session -> subsequent request with that session gets 404
        let del_req = format!(
            "DELETE /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Session-Id: {sid}\r\n\r\n"
        );
        let del_resp = roundtrip_http(srv.clone(), &del_req).await;
        assert!(del_resp.contains("204 No Content"));

        let resp3 = roundtrip_http(srv, &req2).await;
        assert!(resp3.contains("404 Not Found"));
    }

    #[tokio::test]
    async fn sep_2663_tasks_get_and_cancel_wrap_kb_admin_job_id() {
        let (_dir, srv) = mk_test_server().await;

        // Kick off background compact job via kb_admin
        let call_body = r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"kb_admin","arguments":{"action":"compact"}}}"#;
        let req1 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Protocol-Version: 2026-07-28\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{call_body}",
            call_body.len()
        );
        let resp1 = roundtrip_http(srv.clone(), &req1).await;
        let body1 = resp1.split("\r\n\r\n").nth(1).unwrap();
        let rpc1: serde_json::Value = serde_json::from_str(body1).unwrap();
        let inner1: serde_json::Value =
            serde_json::from_str(rpc1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let job_id = inner1["job_id"].as_str().unwrap().to_string();

        tokio::time::sleep(Duration::from_millis(50)).await;

        // Poll via SEP-2663 tasks/get
        let get_body = format!(
            r#"{{"jsonrpc":"2.0","id":11,"method":"tasks/get","params":{{"taskId":"{job_id}"}}}}"#
        );
        let req2 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Protocol-Version: 2026-07-28\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{get_body}",
            get_body.len()
        );
        let resp2 = roundtrip_http(srv.clone(), &req2).await;
        assert!(resp2.contains("completed") || resp2.contains("working"));

        // Cancel endpoint responds cleanly
        let cancel_body = format!(
            r#"{{"jsonrpc":"2.0","id":12,"method":"tasks/cancel","params":{{"taskId":"{job_id}"}}}}"#
        );
        let req3 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Protocol-Version: 2026-07-28\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{cancel_body}",
            cancel_body.len()
        );
        let resp3 = roundtrip_http(srv, &req3).await;
        assert!(resp3.contains(&job_id));
    }
}
