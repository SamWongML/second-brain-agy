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
use std::time::{Duration, Instant};

use dashmap::DashMap;
use kb_core::{KbError, KbResult};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::protocol::{
    JsonRpcRequest, JsonRpcResponse, McpDispatcher, PROTOCOL_2025_11_25, PROTOCOL_2026_07_28,
};

pub const DEFAULT_SESSION_TTL_SECS: u64 = 3600;
pub const MAX_HTTP_SESSIONS: usize = 1024;

#[derive(Debug, Clone)]
pub struct SessionEntry {
    pub protocol_version: String,
    pub last_seen: Instant,
}

#[derive(Clone)]
pub struct HttpMcpServer {
    pub dispatcher: Arc<McpDispatcher>,
    pub sessions: Arc<DashMap<String, SessionEntry>>,
    pub session_ttl: Duration,
    pub max_sessions: usize,
}

impl HttpMcpServer {
    pub fn new(dispatcher: Arc<McpDispatcher>) -> Self {
        Self {
            dispatcher,
            sessions: Arc::new(DashMap::new()),
            session_ttl: Duration::from_secs(DEFAULT_SESSION_TTL_SECS),
            max_sessions: MAX_HTTP_SESSIONS,
        }
    }

    pub fn with_session_limits(mut self, ttl: Duration, max_sessions: usize) -> Self {
        self.session_ttl = ttl;
        self.max_sessions = max_sessions.max(1);
        self
    }

    fn lookup_and_touch_session(&self, sid: &str) -> bool {
        let mut expired = false;
        let found = if let Some(mut entry) = self.sessions.get_mut(sid) {
            if entry.last_seen.elapsed() > self.session_ttl {
                expired = true;
                false
            } else {
                entry.last_seen = Instant::now();
                true
            }
        } else {
            false
        };
        if expired {
            self.sessions.remove(sid);
        }
        found
    }

    fn register_session(&self, sid: String, protocol_version: String) {
        let ttl = self.session_ttl;
        let cap = self.max_sessions.max(1);
        self.sessions.retain(|_, v| v.last_seen.elapsed() <= ttl);
        while self.sessions.len() >= cap {
            let oldest_key = self
                .sessions
                .iter()
                .min_by_key(|entry| entry.value().last_seen)
                .map(|entry| entry.key().clone());
            let Some(oldest) = oldest_key else {
                break;
            };
            self.sessions.remove(&oldest);
        }
        self.sessions.insert(
            sid,
            SessionEntry {
                protocol_version,
                last_seen: Instant::now(),
            },
        );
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
        let name = h.name.to_ascii_lowercase();
        let val = String::from_utf8_lossy(h.value).trim().to_string();
        if name == "content-length"
            && let Some(prev) = headers.get(&name)
            && prev != &val
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "conflicting Content-Length headers",
            ));
        }
        headers.insert(name, val);
    }

    let max_body = 16 * 1024 * 1024;
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|te| te.to_ascii_lowercase().contains("chunked"));

    let body = if is_chunked {
        read_chunked_body(stream, &buf[header_end..], max_body).await?
    } else {
        let content_len: usize = match headers.get("content-length") {
            Some(raw_len) => raw_len.parse::<usize>().map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid Content-Length header",
                )
            })?,
            None => 0,
        };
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
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "premature EOF in HTTP request body",
                ));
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

    const MAX_CHUNK_LINE_BYTES: usize = 4096;
    loop {
        // Ensure we have the chunk-size line ending in \r\n (bounded to prevent OOM DoS)
        let line_end = loop {
            if let Some(rel) = raw[cursor..].windows(2).position(|w| w == b"\r\n") {
                if rel > MAX_CHUNK_LINE_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "chunked size line exceeds 4 KiB",
                    ));
                }
                break cursor + rel;
            }
            if raw.len().saturating_sub(cursor) > MAX_CHUNK_LINE_BYTES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "chunked size line exceeds 4 KiB",
                ));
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
        if &raw[cursor + chunk_size..cursor + chunk_size + 2] != b"\r\n" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "malformed chunked terminator",
            ));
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
        && !server.lookup_and_touch_session(sid)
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
        server.register_session(sid.clone(), negotiated_ver.to_string());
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

    #[tokio::test]
    async fn rejects_premature_eof_truncated_bodies_and_malformed_content_length() {
        let (_dir, srv) = mk_test_server().await;

        // 1. Valid JSON prefix with Content-Length larger than transmitted bytes -> MUST fail UnexpectedEof, NOT 200 OK!
        let valid_prefix = r#"{"jsonrpc":"2.0","id":9,"method":"ping","params":{}}"#;
        let truncated_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{valid_prefix}",
            valid_prefix.len() + 25
        );
        let (mut client, srv_stream) = tokio::io::duplex(64 * 1024);
        let srv_clone = srv.clone();
        let h = tokio::spawn(async move { serve_http_connection(srv_stream, srv_clone).await });
        client.write_all(truncated_req.as_bytes()).await.unwrap();
        drop(client); // Close write half prematurely before Content-Length bytes arrive!
        let err = h
            .await
            .unwrap()
            .expect_err("truncated body must fail with UnexpectedEof");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

        // 2. Malformed Content-Length header -> MUST fail InvalidData, NOT default to 0!
        let bad_cl_req =
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nContent-Length: abc\r\n\r\n{}";
        let (mut client2, srv_stream2) = tokio::io::duplex(64 * 1024);
        let srv_clone2 = srv.clone();
        let h2 = tokio::spawn(async move { serve_http_connection(srv_stream2, srv_clone2).await });
        client2.write_all(bad_cl_req.as_bytes()).await.unwrap();
        drop(client2);
        let err2 = h2
            .await
            .unwrap()
            .expect_err("malformed Content-Length must fail with InvalidData");
        assert_eq!(err2.kind(), std::io::ErrorKind::InvalidData);

        // 3. Premature EOF mid-chunk in Transfer-Encoding: chunked -> MUST fail UnexpectedEof!
        let bad_chunked = "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nTransfer-Encoding: chunked\r\n\r\n20\r\n{\"jsonrpc\":\"2.0\"";
        let (mut client3, srv_stream3) = tokio::io::duplex(64 * 1024);
        let h3 = tokio::spawn(async move { serve_http_connection(srv_stream3, srv).await });
        client3.write_all(bad_chunked.as_bytes()).await.unwrap();
        drop(client3);
        let err3 = h3
            .await
            .unwrap()
            .expect_err("truncated chunked body must fail with UnexpectedEof");
        assert_eq!(err3.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn evicts_expired_sessions_after_ttl_and_caps_total_sessions() {
        let (_dir, base_srv) = mk_test_server().await;
        let srv = base_srv.with_session_limits(Duration::from_millis(80), 2);

        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
        let init_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nAccept: application/json\r\nContent-Length: {}\r\n\r\n{init_body}",
            init_body.len()
        );
        let extract_sid = |resp: &str| -> String {
            resp.lines()
                .find(|l| l.to_ascii_lowercase().starts_with("mcp-session-id:"))
                .expect("must issue Mcp-Session-Id")
                .split(':')
                .nth(1)
                .unwrap()
                .trim()
                .to_string()
        };

        let sid1 = extract_sid(&roundtrip_http(srv.clone(), &init_req).await);
        tokio::time::sleep(Duration::from_millis(12)).await;
        let sid2 = extract_sid(&roundtrip_http(srv.clone(), &init_req).await);
        tokio::time::sleep(Duration::from_millis(12)).await;
        let sid3 = extract_sid(&roundtrip_http(srv.clone(), &init_req).await);

        // Max sessions cap = 2 -> oldest session (sid1) MUST have been evicted!
        assert_eq!(srv.sessions.len(), 2);

        let ping_body = r#"{"jsonrpc":"2.0","id":2,"method":"ping","params":{}}"#;
        let mk_ping = |sid: &str| {
            format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nMcp-Session-Id: {sid}\r\nContent-Length: {}\r\n\r\n{ping_body}",
                ping_body.len()
            )
        };
        assert!(
            roundtrip_http(srv.clone(), &mk_ping(&sid1))
                .await
                .contains("404 Not Found")
        );
        assert!(
            roundtrip_http(srv.clone(), &mk_ping(&sid2))
                .await
                .contains("200 OK")
        );
        assert!(
            roundtrip_http(srv.clone(), &mk_ping(&sid3))
                .await
                .contains("200 OK")
        );

        // Wait past TTL -> remaining sessions MUST expire and return 404 (and be removed)!
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            roundtrip_http(srv.clone(), &mk_ping(&sid2))
                .await
                .contains("404 Not Found")
        );
        assert!(
            roundtrip_http(srv.clone(), &mk_ping(&sid3))
                .await
                .contains("404 Not Found")
        );
        assert_eq!(srv.sessions.len(), 0);
    }

    #[tokio::test]
    async fn mcp_resources_read_blocks_config_secrets_and_percent_encoded_uris() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::write(
            dir.path().join("secrets/api-notes.md"),
            "---\ntitle: Secret\n---\n# Secret\nTOP_SECRET_VALUE\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/public.md"),
            "---\ntitle: Public\n---\n# Public\nHello world.\n",
        )
        .unwrap();
        let engine = BrainEngine::open(cfg, true).unwrap();
        engine.reindex_all().await.unwrap();
        let srv = HttpMcpServer::new(Arc::new(McpDispatcher::new(engine)));

        for blocked_uri in [
            "kb://doc/kb.toml",
            "kb://doc/kb%2Etoml",
            "kb://doc/secrets/api-notes.md",
            "kb://doc/secrets%2Fapi-notes.md",
            "kb://toc/secrets/api-notes.md",
            "kb://claims/secrets/api-notes.md",
        ] {
            let body = serde_json::json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "resources/read",
                "params": { "uri": blocked_uri }
            })
            .to_string();
            let raw_req = format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let resp = roundtrip_http(srv.clone(), &raw_req).await;
            assert!(
                resp.contains("\"error\"") && !resp.contains("TOP_SECRET_VALUE"),
                "resources/read MUST reject `{blocked_uri}`, got: {resp}"
            );
        }

        // Public resource still reads cleanly
        let ok_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "resources/read",
            "params": { "uri": "kb://doc/wiki/public.md" }
        })
        .to_string();
        let ok_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:3741\r\nContent-Length: {}\r\n\r\n{ok_body}",
            ok_body.len()
        );
        let ok_resp = roundtrip_http(srv, &ok_req).await;
        assert!(ok_resp.contains("Hello world."));
    }
}
