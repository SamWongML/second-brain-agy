//! Single-writer `.kb/daemon.lock` management and automatic loopback HTTP proxy for read-only CLI commands.
//!
//! Architecture (ADR-003, Phase 1):
//! - Exclusive advisory file lock (`flock(LOCK_EX | LOCK_NB)`) on `<vault>/.kb/daemon.lock`
//!   enforces single-writer ownership across `kb serve`, `kb stdio`, `kb reindex`, `kb write`, etc.
//! - When `kb serve` binds its loopback HTTP server (`rmcp 3.13.0` + `/health` + `/daemon/proxy`),
//!   it updates `.kb/daemon.lock` in-place (while continuously holding the `flock`) with its exact
//!   loopback `url`, `host`, and `port` (including ephemeral `--port 0` binds) right after
//!   `kb-mcp` has atomically written `.kb/daemon.token` (`0600` perms).
//! - Read-only CLI commands (`kb search`, `kb outline`, `kb read`, `kb traverse`, `kb hot-core`,
//!   `kb gaps`, `kb query`, `kb status`, `kb spend`, `kb conflicts`) probe `.kb/daemon.lock` via
//!   non-blocking `flock`:
//!   - If an active `kb serve` daemon holds the lock, commands proxy transparently over loopback
//!     HTTP (`POST /daemon/proxy`) with `Authorization: Bearer <token>` and NO browser `Origin`
//!     header—avoiding LanceDB snapshot skew and preventing double-loading Candle models into RAM.
//!   - If no daemon holds `.kb/daemon.lock` (missing or unlocked/stale lock file), commands fall
//!     back cleanly to direct embedded open.
//!   - If a non-HTTP writer (e.g. `kb stdio`) holds `.kb/daemon.lock` with no HTTP proxy endpoint,
//!     read-only commands fall back to direct embedded open against WAL/snapshot storage.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use kb_core::KbConfig;
use kb_mcp::{
    DAEMON_TOKEN_FILENAME, DaemonProxyRequest, DaemonProxyResponse, HealthEndpointResponse,
    read_daemon_token, resolve_loopback_bind_addr,
};
use serde_json::Value;

const DEFAULT_STARTUP_WAIT: Duration = Duration::from_secs(3);
const STARTUP_POLL_INTERVAL: Duration = Duration::from_millis(25);
const TORN_READ_RETRIES: usize = 5;
const TORN_READ_RETRY_DELAY: Duration = Duration::from_millis(5);
const PROXY_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const PROXY_REQUEST_TIMEOUT: Duration = Duration::from_secs(45);

/// Exclusive advisory lock guard on `<vault>/.kb/daemon.lock`.
///
/// The underlying file descriptor stays open for the lifetime of the guard so the OS releases
/// the lock automatically on graceful exit or unexpected process termination.
pub struct DaemonLock {
    file: File,
    command: String,
}

impl DaemonLock {
    /// Acquire exclusive non-blocking `flock` on `<vault>/.kb/daemon.lock`.
    pub fn acquire(cfg: &KbConfig, command: &str) -> Result<Self> {
        let kb_dir = cfg.kb_dir();
        std::fs::create_dir_all(&kb_dir)?;
        let lock_path = cfg.daemon_lock_path();
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("failed to open daemon lock `{}`", lock_path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;

            // SAFETY: `file` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if is_would_block(&err) {
                    let holder_raw = std::fs::read_to_string(&lock_path).unwrap_or_default();
                    let holder_info = DaemonLockInfo::parse(&holder_raw);
                    let holder_summary = holder_raw
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let holder_display = if holder_summary.is_empty() {
                        "unknown holder".to_string()
                    } else {
                        holder_summary
                    };
                    let suggested_url = holder_info
                        .resolve_base_url(cfg)
                        .unwrap_or_else(|_| format_loopback_url(&cfg.server.host, cfg.server.port));
                    bail!(
                        "vault lock `{}` is already held ({holder_display}); only one writer/daemon process may access this vault at a time. If `kb serve` is running, connect via `kb stdio --proxy-url {suggested_url}`",
                        lock_path.display(),
                    );
                }
                return Err(err.into());
            }
        }

        write_lock_metadata(&mut file, command, None)?;
        Ok(Self {
            file,
            command: command.to_string(),
        })
    }

    /// Record the active loopback HTTP endpoint inside `.kb/daemon.lock` in-place while keeping
    /// the exclusive `flock` held continuously (safe for ephemeral `--port 0` binds).
    pub fn set_http_endpoint(&mut self, addr: SocketAddr) -> Result<()> {
        if !addr.ip().is_loopback() {
            bail!("refusing to advertise non-loopback daemon endpoint `{addr}`");
        }
        write_lock_metadata(&mut self.file, &self.command, Some(addr))
    }
}

fn write_lock_metadata(file: &mut File, command: &str, addr: Option<SocketAddr>) -> Result<()> {
    use std::fmt::Write as _;

    let mut buf = String::with_capacity(128);
    let _ = writeln!(buf, "pid={}", std::process::id());
    let _ = writeln!(buf, "command={command}");
    if let Some(bound) = addr {
        let base_url = format_socket_addr_url(bound);
        let _ = writeln!(buf, "url={base_url}");
        let _ = writeln!(buf, "host={}", bound.ip());
        let _ = writeln!(buf, "port={}", bound.port());
    }
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(buf.as_bytes())?;
    file.flush()?;
    Ok(())
}

/// Parsed key=value metadata stored inside `.kb/daemon.lock`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DaemonLockInfo {
    pub pid: Option<u32>,
    pub command: Option<String>,
    pub url: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
}

impl DaemonLockInfo {
    pub fn parse(raw: &str) -> Self {
        let mut info = Self::default();
        for line in raw.lines() {
            let trimmed = line.trim();
            let Some((key, val)) = trimmed.split_once('=') else {
                continue;
            };
            let v = val.trim();
            if v.is_empty() {
                continue;
            }
            match key.trim() {
                "pid" => info.pid = v.parse().ok(),
                "command" => info.command = Some(v.to_string()),
                "url" => info.url = Some(v.to_string()),
                "host" => info.host = Some(v.to_string()),
                "port" => info.port = v.parse().ok(),
                _ => {}
            }
        }
        info
    }

    /// True when the lock metadata advertises an HTTP `kb serve` daemon.
    pub fn is_http_daemon(&self) -> bool {
        self.command.as_deref() == Some("serve") || self.url.is_some()
    }

    /// Resolve and fail-closed validate the loopback HTTP base URL for this lock holder.
    pub fn resolve_base_url(&self, cfg: &KbConfig) -> Result<String> {
        if let Some(ref explicit_url) = self.url {
            return validate_loopback_base_url(explicit_url);
        }
        let host = self.host.as_deref().unwrap_or(cfg.server.host.as_str());
        let port = self.port.unwrap_or(cfg.server.port);
        if port == 0 {
            bail!(
                "active daemon lock does not advertise a bound port yet and server.port is 0 (ephemeral)"
            );
        }
        let addr = resolve_loopback_bind_addr(host, port)
            .map_err(|e| anyhow::anyhow!("invalid daemon loopback address `{host}:{port}`: {e}"))?;
        Ok(format_socket_addr_url(addr))
    }
}

/// Result of probing `<vault>/.kb/daemon.lock` via non-blocking `flock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonProbe {
    /// No active process holds `.kb/daemon.lock` (missing file or stale/unlocked leftover).
    NotRunning,
    /// An active `kb serve` HTTP daemon holds `.kb/daemon.lock` and published `.kb/daemon.token`.
    ActiveHttpDaemon {
        base_url: String,
        token: String,
        info: DaemonLockInfo,
    },
    /// A non-HTTP process (e.g. `kb stdio`, `kb reindex`) holds `.kb/daemon.lock`.
    ActiveNonHttpHolder { info: DaemonLockInfo },
}

/// Outcome of attempting to route a read-only CLI command through an active `kb serve` daemon.
#[derive(Debug)]
pub enum ProxyAttempt {
    /// Request was executed by the active `kb serve` daemon under `CallerContext::LocalCli`.
    Proxied(Value),
    /// No active HTTP daemon holds `.kb/daemon.lock`; caller should execute via direct embedded open.
    FallbackDirect,
}

/// Probe `.kb/daemon.lock` (waiting briefly only if `kb serve` is mid-startup) to determine
/// whether an active HTTP daemon owns the vault.
pub async fn probe_active_daemon(cfg: &KbConfig) -> Result<DaemonProbe> {
    probe_active_daemon_with_wait(cfg, DEFAULT_STARTUP_WAIT).await
}

/// Probe `.kb/daemon.lock` with an explicit bounded startup wait (useful in unit tests).
pub async fn probe_active_daemon_with_wait(
    cfg: &KbConfig,
    startup_wait: Duration,
) -> Result<DaemonProbe> {
    let lock_path = cfg.daemon_lock_path();
    let Some(mut info) = probe_lock_holder_once(&lock_path)? else {
        return Ok(DaemonProbe::NotRunning);
    };

    let token_path = cfg.kb_dir().join(DAEMON_TOKEN_FILENAME);
    let treat_as_http = info.is_http_daemon() || (info.command.is_none() && token_path.is_file());
    if !treat_as_http {
        return Ok(DaemonProbe::ActiveNonHttpHolder { info });
    }

    // `kb serve` acquires `.kb/daemon.lock` before opening `BrainEngine`, writing `.kb/daemon.token`,
    // and updating `.kb/daemon.lock` with `url=...`. If we catch it mid-startup, wait briefly
    // until both the bearer token and bound endpoint are ready.
    let deadline = Instant::now() + startup_wait;
    loop {
        let token_res = read_daemon_token(&cfg.kb_dir());
        let url_res = info.resolve_base_url(cfg);

        let url_ready =
            info.url.is_some() || (info.command.as_deref() != Some("serve") && url_res.is_ok());
        if let (Ok(token), Ok(base_url)) = (&token_res, &url_res)
            && (url_ready || Instant::now() >= deadline)
        {
            return Ok(DaemonProbe::ActiveHttpDaemon {
                base_url: base_url.clone(),
                token: token.clone(),
                info,
            });
        }

        if Instant::now() >= deadline {
            let token_detail = match token_res {
                Ok(_) => "present".to_string(),
                Err(e) => e.to_string(),
            };
            let url_detail = match url_res {
                Ok(u) => u,
                Err(e) => e.to_string(),
            };
            bail!(
                "active `kb serve` holds `{}` (pid={:?}) but daemon proxy is not ready (url={url_detail}, token={token_detail}); refusing to open a second embedded engine",
                lock_path.display(),
                info.pid,
            );
        }

        tokio::time::sleep(STARTUP_POLL_INTERVAL).await;
        match probe_lock_holder_once(&lock_path)? {
            Some(refreshed) => info = refreshed,
            None => return Ok(DaemonProbe::NotRunning),
        }
    }
}

/// Perform a single non-blocking `flock(LOCK_EX | LOCK_NB)` probe on `lock_path`.
///
/// - Returns `Ok(None)` if the file does not exist OR if the exclusive probe lock succeeds
///   (meaning the file is a stale/unlocked leftover from a dead process; probe fd is dropped
///   immediately so the file stays unlocked).
/// - Returns `Ok(Some(DaemonLockInfo))` if another live process currently holds the `flock`.
pub fn probe_lock_holder_once(lock_path: &Path) -> Result<Option<DaemonLockInfo>> {
    if !lock_path.exists() {
        return Ok(None);
    }

    let file = match OpenOptions::new().read(true).write(false).open(lock_path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "failed to open daemon lock `{}` for probing",
                    lock_path.display()
                )
            });
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;

        // SAFETY: `file` is a valid open file descriptor for the duration of this call.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            // Lock is NOT held by any live process -> stale lock file! Release immediately.
            drop(file);
            return Ok(None);
        }
        let err = std::io::Error::last_os_error();
        if !is_would_block(&err) {
            return Err(err.into());
        }
    }

    let mut raw = std::fs::read_to_string(lock_path).unwrap_or_default();
    if raw.trim().is_empty() {
        // Brief retry in case the holder is mid-rewrite of `.kb/daemon.lock` metadata.
        for _ in 0..TORN_READ_RETRIES {
            std::thread::sleep(TORN_READ_RETRY_DELAY);
            raw = std::fs::read_to_string(lock_path).unwrap_or_default();
            if !raw.trim().is_empty() {
                break;
            }
        }
    }
    Ok(Some(DaemonLockInfo::parse(&raw)))
}

#[cfg(unix)]
fn is_would_block(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::WouldBlock || err.raw_os_error() == Some(libc::EWOULDBLOCK)
}

/// Validate that a daemon base URL uses `http://` and resolves strictly to a loopback address
/// (`127.0.0.1`, `localhost`, or `::1`), normalizing away trailing slashes.
///
/// Prevents ever transmitting `.kb/daemon.token` to any non-loopback host.
pub fn validate_loopback_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid daemon proxy URL `{raw}`"))?;
    if parsed.scheme() != "http" {
        bail!(
            "refusing non-http daemon proxy URL `{raw}` (only local loopback http:// is permitted)"
        );
    }
    let Some(host) = parsed.host_str() else {
        bail!("daemon proxy URL `{raw}` is missing a host");
    };
    let host_unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    let is_loopback = host_unbracketed.eq_ignore_ascii_case("localhost")
        || host_unbracketed
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if !is_loopback {
        bail!(
            "refusing non-loopback daemon proxy URL `{raw}` (will not transmit bearer token off-host)"
        );
    }
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| anyhow::anyhow!("daemon proxy URL `{raw}` is missing a port"))?;
    if host_unbracketed.contains(':') {
        Ok(format!("http://[{host_unbracketed}]:{port}"))
    } else {
        Ok(format!("http://{host_unbracketed}:{port}"))
    }
}

fn format_socket_addr_url(addr: SocketAddr) -> String {
    if addr.is_ipv6() {
        format!("http://[{}]:{}", addr.ip(), addr.port())
    } else {
        format!("http://{}:{}", addr.ip(), addr.port())
    }
}

fn format_loopback_url(host: &str, port: u16) -> String {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    if h.contains(':') {
        format!("http://[{h}]:{port}")
    } else {
        format!("http://{h}:{port}")
    }
}

/// Loopback HTTP client speaking `GET /health` and bearer-authenticated `POST /daemon/proxy`.
#[derive(Debug, Clone)]
pub struct DaemonProxyClient {
    base_url: String,
    token: String,
    http: reqwest::Client,
}

impl DaemonProxyClient {
    pub fn new(base_url: impl AsRef<str>, token: impl Into<String>) -> Result<Self> {
        let normalized_url = validate_loopback_base_url(base_url.as_ref())?;
        let token = token.into().trim().to_string();
        if token.is_empty() {
            bail!("daemon bearer token must not be empty");
        }
        // `no_proxy()` ensures corporate HTTP_PROXY/ALL_PROXY env vars never hijack loopback IPC.
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(PROXY_CONNECT_TIMEOUT)
            .timeout(PROXY_REQUEST_TIMEOUT)
            .build()
            .context("failed to build loopback daemon proxy HTTP client")?;
        Ok(Self {
            base_url: normalized_url,
            token,
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Query `GET /health` on the active loopback daemon.
    pub async fn health(&self) -> Result<HealthEndpointResponse> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed to reach daemon health endpoint `{url}`"))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("daemon health endpoint `{url}` returned HTTP {status}: {body}");
        }
        resp.json::<HealthEndpointResponse>()
            .await
            .with_context(|| format!("invalid JSON from daemon health endpoint `{url}`"))
    }

    /// Execute a read-only CLI command via `POST /daemon/proxy` with `Authorization: Bearer <token>`
    /// and NO browser `Origin` header.
    pub async fn call(&self, req: &DaemonProxyRequest) -> Result<Value> {
        let url = format!("{}/daemon/proxy", self.base_url);
        let resp = self
            .http
            .post(&url)
            .header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", self.token),
            )
            .json(req)
            .send()
            .await
            .with_context(|| format!("failed to reach active daemon at `{url}`"))?;

        let status = resp.status();
        let body_bytes = resp
            .bytes()
            .await
            .with_context(|| format!("failed reading daemon proxy response body from `{url}`"))?;

        if let Ok(envelope) = serde_json::from_slice::<DaemonProxyResponse>(&body_bytes) {
            if envelope.ok {
                return Ok(envelope.data.unwrap_or(Value::Null));
            }
            let code = envelope
                .error_code
                .unwrap_or_else(|| format!("HTTP_{}", status.as_u16()));
            let msg = envelope
                .error
                .unwrap_or_else(|| "daemon returned error without message".to_string());
            bail!("daemon proxy error [{code}]: {msg}");
        }

        let body_text = String::from_utf8_lossy(&body_bytes);
        bail!(
            "unexpected response from daemon proxy `{url}` (HTTP {}): {}",
            status.as_u16(),
            body_text.trim()
        );
    }
}

/// Automatically route a read-only CLI command through the active `kb serve` daemon when
/// `.kb/daemon.lock` is held, or signal `FallbackDirect` when no HTTP daemon is active.
///
/// Errors returned by an active `kb serve` daemon (auth failure, 400/404/403/500, or transport
/// error while `kb serve` holds the lock) propagate fail-closed—never silently opening a second
/// embedded LanceDB / Candle instance in the same process.
pub async fn try_proxy_read_only(cfg: &KbConfig, req: &DaemonProxyRequest) -> Result<ProxyAttempt> {
    try_proxy_read_only_with_wait(cfg, req, DEFAULT_STARTUP_WAIT).await
}

pub async fn try_proxy_read_only_with_wait(
    cfg: &KbConfig,
    req: &DaemonProxyRequest,
    startup_wait: Duration,
) -> Result<ProxyAttempt> {
    match probe_active_daemon_with_wait(cfg, startup_wait).await? {
        DaemonProbe::NotRunning => Ok(ProxyAttempt::FallbackDirect),
        DaemonProbe::ActiveNonHttpHolder { info } => {
            tracing::debug!(
                pid = ?info.pid,
                command = ?info.command,
                "non-HTTP process holds daemon.lock; executing read-only command directly"
            );
            Ok(ProxyAttempt::FallbackDirect)
        }
        DaemonProbe::ActiveHttpDaemon {
            base_url,
            token,
            info,
        } => {
            let client = DaemonProxyClient::new(&base_url, token)?;
            tracing::debug!(
                pid = ?info.pid,
                base_url = %client.base_url(),
                "routing read-only CLI command via active kb serve daemon proxy"
            );
            let data = client.call(req).await?;
            Ok(ProxyAttempt::Proxied(data))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::Arc;

    use kb_core::ReadView;
    use kb_engine::{OutlineRequest, QueryRequest, ReadRequest, SearchRequest, TraverseRequest};
    use kb_mcp::DaemonTokenGuard;
    use serde_json::json;
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Mutex;

    use super::*;

    fn test_cfg(dir: &TempDir) -> KbConfig {
        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        std::fs::create_dir_all(cfg.kb_dir()).unwrap();
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = 3741;
        cfg
    }

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method_path: String,
        authorization: Option<String>,
        origin: Option<String>,
        host: Option<String>,
        body: String,
    }

    /// Minimal HTTP/1.1 mock server for unit-testing `DaemonProxyClient` & `try_proxy_read_only`
    /// without spinning up a full `BrainEngine` or extra HTTP server dependencies.
    async fn spawn_mock_daemon_http(
        expected_token: String,
        responder: impl Fn(&RecordedRequest) -> (u16, Value) + Send + Sync + 'static,
    ) -> (
        SocketAddr,
        Arc<Mutex<Vec<RecordedRequest>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);
        let responder = Arc::new(responder);

        let handle = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let expected = expected_token.clone();
                let rec = Arc::clone(&recorded_bg);
                let resp_fn = Arc::clone(&responder);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let header_text = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let mut lines = header_text.lines();
                    let req_line = lines.next().unwrap_or_default().to_string();
                    let mut content_len: usize = 0;
                    let mut authorization = None;
                    let mut origin = None;
                    let mut host = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            let kl = k.trim().to_ascii_lowercase();
                            let vt = v.trim().to_string();
                            match kl.as_str() {
                                "content-length" => content_len = vt.parse().unwrap_or(0),
                                "authorization" => authorization = Some(vt),
                                "origin" => origin = Some(vt),
                                "host" => host = Some(vt),
                                _ => {}
                            }
                        }
                    }
                    while buf.len() < header_end + content_len {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let body = String::from_utf8_lossy(
                        &buf[header_end..buf.len().min(header_end + content_len)],
                    )
                    .to_string();

                    let entry = RecordedRequest {
                        method_path: req_line,
                        authorization,
                        origin,
                        host,
                        body,
                    };
                    rec.lock().await.push(entry.clone());

                    let (status, payload) = if entry.method_path.starts_with("POST /daemon/proxy") {
                        if entry.origin.is_some() {
                            (
                                403,
                                json!({
                                    "ok": false,
                                    "error_code": "FORBIDDEN_ORIGIN",
                                    "error": "browser Origin header is forbidden on /daemon/proxy"
                                }),
                            )
                        } else if entry.authorization.as_deref()
                            != Some(format!("Bearer {expected}").as_str())
                        {
                            (
                                401,
                                json!({
                                    "ok": false,
                                    "error_code": "UNAUTHORIZED",
                                    "error": "missing or invalid daemon bearer token"
                                }),
                            )
                        } else {
                            resp_fn(&entry)
                        }
                    } else {
                        resp_fn(&entry)
                    };

                    let payload_str = serde_json::to_string(&payload).unwrap();
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        403 => "Forbidden",
                        404 => "Not Found",
                        _ => "Internal Server Error",
                    };
                    let http_resp = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload_str}",
                        payload_str.len()
                    );
                    let _ = stream.write_all(http_resp.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });

        (addr, recorded, handle)
    }

    #[test]
    fn daemon_lock_blocks_second_holder_updates_endpoint_and_releases_on_drop() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        let mut first = DaemonLock::acquire(&cfg, "serve").expect("first lock should succeed");
        let bound = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 41999);
        first
            .set_http_endpoint(bound)
            .expect("set_http_endpoint should update lock in-place");

        let lock_raw = std::fs::read_to_string(cfg.daemon_lock_path()).unwrap();
        let parsed = DaemonLockInfo::parse(&lock_raw);
        assert_eq!(parsed.pid, Some(std::process::id()));
        assert_eq!(parsed.command.as_deref(), Some("serve"));
        assert_eq!(parsed.url.as_deref(), Some("http://127.0.0.1:41999"));
        assert_eq!(parsed.port, Some(41999));

        // Second exclusive acquire MUST fail while first guard is alive.
        let err = match DaemonLock::acquire(&cfg, "reindex") {
            Ok(_) => panic!("second lock must fail while first lock is held"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("daemon.lock")
                && msg.contains(&format!("pid={}", std::process::id()))
                && msg.contains("--proxy-url http://127.0.0.1:41999"),
            "unexpected lock contention message: {msg}"
        );

        drop(first);

        let third = DaemonLock::acquire(&cfg, "reindex")
            .expect("lock acquisition must succeed after first guard drops");
        drop(third);
    }

    #[tokio::test]
    async fn probe_returns_not_running_when_lock_missing_or_stale_unlocked() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        // 1. Missing lock file -> NotRunning
        assert_eq!(
            probe_active_daemon_with_wait(&cfg, Duration::from_millis(50))
                .await
                .unwrap(),
            DaemonProbe::NotRunning
        );

        // 2. Stale unlocked lock file + stale daemon.token (simulating crashed daemon) -> NotRunning!
        std::fs::write(
            cfg.daemon_lock_path(),
            "pid=999999\ncommand=serve\nurl=http://127.0.0.1:49999\n",
        )
        .unwrap();
        let _stale_token =
            DaemonTokenGuard::create_in_dir(&cfg.kb_dir(), Some("stale-token-abc".into())).unwrap();

        assert_eq!(
            probe_active_daemon_with_wait(&cfg, Duration::from_millis(50))
                .await
                .unwrap(),
            DaemonProbe::NotRunning,
            "unlocked stale daemon.lock must fall back to NotRunning even if daemon.token exists"
        );

        // try_proxy_read_only falls back cleanly to Direct mode!
        let attempt = try_proxy_read_only_with_wait(
            &cfg,
            &DaemonProxyRequest::Status,
            Duration::from_millis(50),
        )
        .await
        .unwrap();
        assert!(matches!(attempt, ProxyAttempt::FallbackDirect));
    }

    #[tokio::test]
    async fn probe_detects_non_http_holder_and_falls_back_to_direct_for_reads() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        let _stdio_lock = DaemonLock::acquire(&cfg, "stdio").unwrap();
        let probe = probe_active_daemon_with_wait(&cfg, Duration::from_millis(50))
            .await
            .unwrap();
        match probe {
            DaemonProbe::ActiveNonHttpHolder { info } => {
                assert_eq!(info.command.as_deref(), Some("stdio"));
                assert_eq!(info.pid, Some(std::process::id()));
            }
            other => panic!("expected ActiveNonHttpHolder, got {other:?}"),
        }

        let attempt = try_proxy_read_only_with_wait(
            &cfg,
            &DaemonProxyRequest::Status,
            Duration::from_millis(50),
        )
        .await
        .unwrap();
        assert!(matches!(attempt, ProxyAttempt::FallbackDirect));
    }

    #[test]
    fn validate_loopback_base_url_rejects_non_loopback_and_non_http() {
        assert_eq!(
            validate_loopback_base_url("http://127.0.0.1:3741/").unwrap(),
            "http://127.0.0.1:3741"
        );
        assert_eq!(
            validate_loopback_base_url("http://localhost:8080").unwrap(),
            "http://localhost:8080"
        );
        assert_eq!(
            validate_loopback_base_url("http://[::1]:3741").unwrap(),
            "http://[::1]:3741"
        );

        for bad in [
            "http://192.168.1.10:3741",
            "http://0.0.0.0:3741",
            "http://evil.example.com:3741",
            "https://127.0.0.1:3741",
            "file:///etc/passwd",
        ] {
            assert!(
                validate_loopback_base_url(bad).is_err(),
                "must reject unsafe daemon URL `{bad}`"
            );
        }
    }

    #[tokio::test]
    async fn proxy_routes_all_read_only_commands_with_bearer_auth_and_no_origin() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        let token_guard =
            DaemonTokenGuard::create_in_dir(&cfg.kb_dir(), Some("secret-bearer-token-64".into()))
                .unwrap();
        let (addr, recorded, server_task) =
            spawn_mock_daemon_http(token_guard.token().to_string(), |req| {
                if req.method_path.starts_with("GET /health") {
                    return (
                        200,
                        json!({
                            "status": "ok",
                            "pid": std::process::id(),
                            "version": "0.1.0",
                            "vault_root": "/tmp/vault",
                            "daemon_proxy": true
                        }),
                    );
                }
                let parsed: Value = serde_json::from_str(&req.body).unwrap();
                let cmd = parsed["command"].as_str().unwrap_or("unknown");
                (
                    200,
                    json!({
                        "ok": true,
                        "data": {
                            "echo_command": cmd,
                            "payload": parsed
                        }
                    }),
                )
            })
            .await;

        let mut lock = DaemonLock::acquire(&cfg, "serve").unwrap();
        lock.set_http_endpoint(addr).unwrap();

        // 1. Health probe works via detected daemon
        let probe = probe_active_daemon_with_wait(&cfg, Duration::from_millis(200))
            .await
            .unwrap();
        let DaemonProbe::ActiveHttpDaemon {
            base_url,
            token,
            info,
        } = probe
        else {
            panic!("expected ActiveHttpDaemon");
        };
        assert_eq!(token, "secret-bearer-token-64");
        assert_eq!(info.port, Some(addr.port()));

        let client = DaemonProxyClient::new(&base_url, &token).unwrap();
        let health = client.health().await.unwrap();
        assert_eq!(health.status, "ok");
        assert!(health.daemon_proxy);

        // 2. Every read-only Phase 1 & Phase 2 DaemonProxyRequest variant proxies cleanly with Bearer token & no Origin
        let requests = vec![
            (
                "query",
                DaemonProxyRequest::Query(QueryRequest {
                    query: "phase1 lancedb".to_string(),
                    local_only: true,
                    ..Default::default()
                }),
            ),
            (
                "search",
                DaemonProxyRequest::Search(SearchRequest {
                    query: "phase2 compact cards".to_string(),
                    limit: 8,
                    expand_top: 0,
                    ..Default::default()
                }),
            ),
            (
                "outline",
                DaemonProxyRequest::Outline(OutlineRequest {
                    target: "wiki/adr-001.md".to_string(),
                    session_id: None,
                }),
            ),
            (
                "read",
                DaemonProxyRequest::Read(ReadRequest {
                    target: "wiki/adr-001.md".to_string(),
                    view: ReadView::Section,
                    section: None,
                    section_id: Some("doc1#overview".to_string()),
                    include_parent: true,
                    line_start: None,
                    line_end: None,
                    page_num: None,
                    view_override: None,
                    session_id: None,
                }),
            ),
            (
                "traverse",
                DaemonProxyRequest::Traverse(TraverseRequest {
                    seed_ids: vec!["doc:wiki/adr-001.md".to_string()],
                    direction: "both".to_string(),
                    edge_types: vec!["markdown_link".to_string(), "cites".to_string()],
                    hops: 2,
                    as_of: None,
                }),
            ),
            ("hot_core", DaemonProxyRequest::HotCore),
            (
                "gaps",
                DaemonProxyRequest::Gaps {
                    window_days: Some(30),
                },
            ),
            ("status", DaemonProxyRequest::Status),
            ("spend", DaemonProxyRequest::Spend),
            (
                "conflicts",
                DaemonProxyRequest::Conflicts {
                    as_of: Some("2026-06-01".to_string()),
                },
            ),
        ];

        let expected_calls = requests.len();
        for (expected_cmd, req) in requests {
            let attempt = try_proxy_read_only_with_wait(&cfg, &req, Duration::from_millis(200))
                .await
                .unwrap();
            let ProxyAttempt::Proxied(data) = attempt else {
                panic!("expected Proxied for `{expected_cmd}` while kb serve holds daemon.lock");
            };
            assert_eq!(data["echo_command"], expected_cmd);
        }

        // Verify all /daemon/proxy calls sent Bearer token and NEVER sent a browser Origin header
        let seen = recorded.lock().await;
        let proxy_calls: Vec<&RecordedRequest> = seen
            .iter()
            .filter(|r| r.method_path.starts_with("POST /daemon/proxy"))
            .collect();
        assert_eq!(proxy_calls.len(), expected_calls);
        for call in proxy_calls {
            assert_eq!(
                call.authorization.as_deref(),
                Some("Bearer secret-bearer-token-64")
            );
            assert!(
                call.origin.is_none(),
                "CLI proxy must never send browser Origin header"
            );
            assert!(
                call.host
                    .as_deref()
                    .is_some_and(|h| h.starts_with("127.0.0.1:")),
                "unexpected Host header: {:?}",
                call.host
            );
        }

        drop(lock);
        server_task.abort();
    }

    #[tokio::test]
    async fn proxy_fails_closed_on_wrong_token_or_missing_token_when_serve_holds_lock() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        // Case A: `kb serve` holds lock, but `.kb/daemon.token` is missing -> MUST error (no silent fallback)
        let mut lock = DaemonLock::acquire(&cfg, "serve").unwrap();
        let (addr, _rec, server_task) =
            spawn_mock_daemon_http("expected-server-token".to_string(), |_| {
                (200, json!({ "ok": true, "data": {} }))
            })
            .await;
        lock.set_http_endpoint(addr).unwrap();

        let missing_tok_err = try_proxy_read_only_with_wait(
            &cfg,
            &DaemonProxyRequest::Status,
            Duration::from_millis(60),
        )
        .await
        .expect_err("missing daemon.token while serve holds lock must fail closed");
        assert!(
            missing_tok_err
                .to_string()
                .contains("daemon proxy is not ready"),
            "unexpected error: {missing_tok_err}"
        );

        // Case B: wrong token on disk -> HTTP 401 UNAUTHORIZED propagated fail-closed
        let _wrong_tok =
            DaemonTokenGuard::create_in_dir(&cfg.kb_dir(), Some("wrong-client-token".into()))
                .unwrap();
        let unauth_err = try_proxy_read_only_with_wait(
            &cfg,
            &DaemonProxyRequest::Status,
            Duration::from_millis(60),
        )
        .await
        .expect_err("HTTP 401 must propagate fail-closed");
        assert!(
            unauth_err.to_string().contains("UNAUTHORIZED"),
            "unexpected 401 error: {unauth_err}"
        );

        drop(lock);
        server_task.abort();
    }

    #[tokio::test]
    async fn proxy_propagates_structured_daemon_application_errors() {
        let dir = TempDir::new().unwrap();
        let cfg = test_cfg(&dir);

        let token_guard =
            DaemonTokenGuard::create_in_dir(&cfg.kb_dir(), Some("valid-app-err-token".into()))
                .unwrap();
        let (addr, _rec, server_task) =
            spawn_mock_daemon_http(token_guard.token().to_string(), |_| {
                (
                    404,
                    json!({
                        "ok": false,
                        "error_code": "NOT_FOUND",
                        "error": "document `wiki/missing.md` not found"
                    }),
                )
            })
            .await;

        let mut lock = DaemonLock::acquire(&cfg, "serve").unwrap();
        lock.set_http_endpoint(addr).unwrap();

        let err = try_proxy_read_only_with_wait(
            &cfg,
            &DaemonProxyRequest::Read(ReadRequest {
                target: "wiki/missing.md".to_string(),
                view: ReadView::Full,
                section: None,
                section_id: None,
                include_parent: false,
                line_start: None,
                line_end: None,
                page_num: None,
                view_override: None,
                session_id: None,
            }),
            Duration::from_millis(100),
        )
        .await
        .expect_err("daemon 404 error must propagate cleanly");
        let msg = err.to_string();
        assert!(
            msg.contains("NOT_FOUND") && msg.contains("wiki/missing.md"),
            "unexpected propagated error: {msg}"
        );

        drop(lock);
        server_task.abort();
    }
}
