//! Loopback bind validation, Tower DNS-rebinding (`Host`/`Origin`) middleware,
//! and `.kb/daemon.token` (`0600`) bearer authentication helpers for local daemon endpoints.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::response::{IntoResponse, Response};
use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HOST, HeaderName, HeaderValue, ORIGIN};
use http::{HeaderMap, Request, StatusCode, Uri};
use kb_core::{KbError, KbResult};
use tower::Layer;
use tower_service::Service;
use url::Url;
use uuid::Uuid;

/// Filename inside `.kb/` storing the active daemon's per-process bearer token (`0600` perms).
pub const DAEMON_TOKEN_FILENAME: &str = "daemon.token";

const X_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");

/// Resolve allowed loopback host names (`127.0.0.1`, `localhost`, `::1`) into a strict loopback
/// [`SocketAddr`]. Refuses non-loopback bind addresses (`0.0.0.0`, `::`, LAN IPs, hostnames)
/// fail-closed.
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

/// Normalize portless origin allowlist entries (such as `"http://127.0.0.1"`, `"http://localhost"`,
/// `"app://obsidian.md"`) into explicit wildcard-port syntax (`":*"`) for `rmcp`'s
/// `StreamableHttpServerConfig::with_allowed_origins` while preserving explicit-port entries and `"null"`.
pub fn normalize_rmcp_allowed_origins(origins: &[String]) -> Vec<String> {
    origins
        .iter()
        .map(|raw| {
            let trimmed = raw.trim().trim_end_matches('/');
            if trimmed.eq_ignore_ascii_case("null") || trimmed.ends_with(":*") {
                return trimmed.to_string();
            }
            if let Ok(uri) = Uri::try_from(trimmed)
                && uri.scheme_str().is_some()
                && let Some(auth) = uri.authority()
                && auth.port_u16().is_none()
            {
                return format!("{trimmed}:*");
            }
            trimmed.to_string()
        })
        .collect()
}

/// Validate inbound `Host` (DNS-rebinding defense) and `Origin` (CSRF defense) headers fail-closed.
pub fn validate_host_and_origin(
    uri: &Uri,
    headers: &HeaderMap,
    allowed_hosts: &[String],
    allowed_origins: &[String],
) -> Result<(), &'static str> {
    if allowed_hosts.is_empty() {
        return Err("empty Host allowlist (fail-closed DNS-rebinding protection)");
    }

    let mut host_values = headers.get_all(HOST).iter();
    let (req_host, req_port) = if let Some(first_host) = host_values.next() {
        if host_values.next().is_some() {
            return Err("duplicate Host headers (DNS-rebinding protection)");
        }
        let host_str = first_host
            .to_str()
            .map_err(|_| "invalid non-UTF-8 Host header")?
            .trim();
        let authority = http::uri::Authority::try_from(host_str)
            .map_err(|_| "malformed Host header (DNS-rebinding protection)")?;
        (normalize_host_str(authority.host()), authority.port_u16())
    } else if let Some(authority) = uri.authority() {
        // HTTP/2 carries authority in the `:authority` pseudo-header.
        (normalize_host_str(authority.host()), authority.port_u16())
    } else {
        return Err("missing Host header (DNS-rebinding protection)");
    };

    let host_allowed = allowed_hosts.iter().any(|entry| {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Ok(auth) = http::uri::Authority::try_from(trimmed) {
            let allowed_h = normalize_host_str(auth.host());
            allowed_h == req_host && auth.port_u16().is_none_or(|p| Some(p) == req_port)
        } else {
            normalize_host_str(trimmed) == req_host
        }
    });
    if !host_allowed {
        return Err("forbidden Host header (DNS-rebinding protection)");
    }

    let mut origin_values = headers.get_all(ORIGIN).iter();
    if let Some(first_origin) = origin_values.next() {
        if origin_values.next().is_some() {
            return Err("duplicate Origin headers (CSRF protection)");
        }
        if allowed_origins.is_empty() {
            return Err("forbidden Origin header (empty Origin allowlist)");
        }
        let origin_str = first_origin
            .to_str()
            .map_err(|_| "invalid non-UTF-8 Origin header")?
            .trim();
        if !origin_matches_allowlist(origin_str, allowed_origins) {
            return Err("forbidden Origin header (CSRF protection)");
        }
    }

    Ok(())
}

fn normalize_host_str(host: &str) -> String {
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase()
}

fn default_scheme_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

fn origin_matches_allowlist(origin: &str, allowed_origins: &[String]) -> bool {
    if origin.is_empty() {
        return false;
    }
    if origin.eq_ignore_ascii_case("null") {
        return allowed_origins
            .iter()
            .any(|a| a.trim().eq_ignore_ascii_case("null"));
    }
    let Ok(parsed_origin) = Url::parse(origin) else {
        return false;
    };
    let Some(o_host) = parsed_origin.host_str() else {
        return false;
    };
    let o_scheme = parsed_origin.scheme().to_ascii_lowercase();
    let o_host_norm = normalize_host_str(o_host);
    let o_port = parsed_origin
        .port()
        .or_else(|| default_scheme_port(&o_scheme));

    allowed_origins.iter().any(|allowed_raw| {
        let trimmed = allowed_raw.trim().trim_end_matches('/');
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
            return false;
        }
        let (base, wildcard_port) = match trimmed.strip_suffix(":*") {
            Some(prefix) => (prefix, true),
            None => (trimmed, false),
        };
        let Ok(parsed_allowed) = Url::parse(base) else {
            return false;
        };
        let Some(a_host) = parsed_allowed.host_str() else {
            return false;
        };
        let a_scheme = parsed_allowed.scheme().to_ascii_lowercase();
        let a_host_norm = normalize_host_str(a_host);
        if a_scheme != o_scheme || a_host_norm != o_host_norm {
            return false;
        }
        if wildcard_port {
            return true;
        }
        match parsed_allowed.port() {
            Some(explicit_port) => o_port == Some(explicit_port),
            // Portless allowlist entry (e.g. `http://127.0.0.1` or `app://obsidian.md`)
            // matches any port on that loopback scheme+host.
            None => true,
        }
    })
}

/// Tower [`Layer`] enforcing strict loopback DNS-rebinding (`Host`) and CSRF (`Origin`) checks
/// across EVERY HTTP route (`/mcp`, `/health`, `/daemon/proxy`) plus `X-Accel-Buffering: no`.
#[derive(Debug, Clone)]
pub struct LoopbackSecurityLayer {
    allowed_hosts: Arc<Vec<String>>,
    allowed_origins: Arc<Vec<String>>,
}

impl LoopbackSecurityLayer {
    pub fn new(allowed_hosts: Vec<String>, allowed_origins: Vec<String>) -> Self {
        Self {
            allowed_hosts: Arc::new(allowed_hosts),
            allowed_origins: Arc::new(allowed_origins),
        }
    }
}

impl<S> Layer<S> for LoopbackSecurityLayer {
    type Service = LoopbackSecurityService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        LoopbackSecurityService {
            inner,
            allowed_hosts: self.allowed_hosts.clone(),
            allowed_origins: self.allowed_origins.clone(),
        }
    }
}

/// Tower [`Service`] created by [`LoopbackSecurityLayer`].
#[derive(Debug, Clone)]
pub struct LoopbackSecurityService<S> {
    inner: S,
    allowed_hosts: Arc<Vec<String>>,
    allowed_origins: Arc<Vec<String>>,
}

impl<S> Service<Request<Body>> for LoopbackSecurityService<S>
where
    S: Service<Request<Body>, Response = Response> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = S::Error;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request<Body>) -> Self::Future {
        if let Err(reason) = validate_host_and_origin(
            req.uri(),
            req.headers(),
            &self.allowed_hosts,
            &self.allowed_origins,
        ) {
            tracing::warn!(reason, uri = %req.uri(), "rejected inbound HTTP request at loopback security boundary");
            let mut resp = (StatusCode::FORBIDDEN, reason).into_response();
            resp.headers_mut()
                .insert(X_ACCEL_BUFFERING, HeaderValue::from_static("no"));
            return Box::pin(async move { Ok(resp) });
        }

        let fut = self.inner.call(req);
        Box::pin(async move {
            let mut resp = fut.await?;
            resp.headers_mut()
                .entry(X_ACCEL_BUFFERING)
                .or_insert_with(|| HeaderValue::from_static("no"));
            Ok(resp)
        })
    }
}

// =============================================================================
// Per-Daemon Bearer Token (`.kb/daemon.token`, 0600 permissions)
// =============================================================================

/// RAII guard managing the active daemon's per-process bearer token file (`.kb/daemon.token`, `0600`).
///
/// The token authenticates loopback `POST /daemon/proxy` requests from local CLI commands so
/// hostile browser scripts running on `localhost` cannot invoke `CallerContext::LocalCli` reads.
#[derive(Debug)]
pub struct DaemonTokenGuard {
    path: PathBuf,
    token: Arc<String>,
    cleanup_on_drop: bool,
}

impl DaemonTokenGuard {
    /// Generate (or apply an explicit test override) a high-entropy bearer token and persist it
    /// atomically to `<kb_dir>/daemon.token` with `0600` Unix permissions.
    pub fn create_in_dir(kb_dir: &Path, token_override: Option<String>) -> KbResult<Self> {
        std::fs::create_dir_all(kb_dir)?;
        let token_path = kb_dir.join(DAEMON_TOKEN_FILENAME);
        let token = match token_override {
            Some(t) if !t.trim().is_empty() => t.trim().to_string(),
            _ => generate_daemon_token(),
        };
        write_token_file_0600(&token_path, &token)?;
        Ok(Self {
            path: token_path,
            token: Arc::new(token),
            cleanup_on_drop: true,
        })
    }

    /// Create an in-memory-only token guard (does not write or delete disk files).
    pub fn in_memory(token: impl Into<String>) -> Self {
        Self {
            path: PathBuf::new(),
            token: Arc::new(token.into()),
            cleanup_on_drop: false,
        }
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn token_arc(&self) -> Arc<String> {
        self.token.clone()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for DaemonTokenGuard {
    fn drop(&mut self) {
        if !self.cleanup_on_drop || self.path.as_os_str().is_empty() {
            return;
        }
        // Only remove the file if it still holds OUR token (avoids deleting a newer daemon's token).
        if let Ok(current) = std::fs::read_to_string(&self.path)
            && constant_time_eq(current.trim().as_bytes(), self.token.as_bytes())
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Generate a 256-bit (64 hex char) random bearer token backed by OS CSPRNG (`Uuid::new_v4`).
pub fn generate_daemon_token() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

/// Read the active daemon bearer token from `<kb_dir>/daemon.token`.
pub fn read_daemon_token(kb_dir: &Path) -> KbResult<String> {
    let token_path = kb_dir.join(DAEMON_TOKEN_FILENAME);
    let raw = std::fs::read_to_string(&token_path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            KbError::NotFound(format!("daemon token `{}` not found", token_path.display()))
        } else {
            KbError::Io(e)
        }
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(KbError::BadRequest(format!(
            "daemon token `{}` is empty",
            token_path.display()
        )));
    }
    Ok(trimmed.to_string())
}

/// Verify an `Authorization: Bearer <token>` header using constant-time comparison.
pub fn verify_bearer_token(headers: &HeaderMap, expected_token: &str) -> bool {
    if expected_token.is_empty() {
        return false;
    }
    let mut auth_headers = headers.get_all(AUTHORIZATION).iter();
    let Some(first) = auth_headers.next() else {
        return false;
    };
    if auth_headers.next().is_some() {
        return false;
    }
    let Ok(raw) = first.to_str() else {
        return false;
    };
    let Some((scheme, candidate)) = raw.trim().split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    let candidate = candidate.trim();
    if candidate.is_empty() {
        return false;
    }
    constant_time_eq(candidate.as_bytes(), expected_token.as_bytes())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn write_token_file_0600(token_path: &Path, token: &str) -> KbResult<()> {
    use std::io::Write;

    let parent = token_path
        .parent()
        .ok_or_else(|| KbError::Internal("daemon token path has no parent directory".into()))?;
    let tmp_path = parent.join(format!(".daemon.token.tmp.{}", Uuid::new_v4().simple()));

    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp_path)?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        file.write_all(token.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, token_path)?;
        std::fs::set_permissions(token_path, std::fs::Permissions::from_mode(0o600))?;
    }

    #[cfg(not(unix))]
    {
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(token.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, token_path)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ipv6_hosts_duplicates_and_bearer_tokens() {
        let uri: Uri = "/mcp".parse().unwrap();
        let hosts = vec!["127.0.0.1".into(), "localhost".into(), "::1".into()];
        let origins = vec![
            "http://127.0.0.1".into(),
            "http://localhost".into(),
            "app://obsidian.md".into(),
        ];

        // IPv6 loopback Host passes
        let mut h_v6 = HeaderMap::new();
        h_v6.insert(HOST, HeaderValue::from_static("[::1]:3741"));
        assert!(validate_host_and_origin(&uri, &h_v6, &hosts, &origins).is_ok());

        // Duplicate Host header rejected fail-closed
        let mut h_dup = HeaderMap::new();
        h_dup.append(HOST, HeaderValue::from_static("127.0.0.1:3741"));
        h_dup.append(HOST, HeaderValue::from_static("evil.example.com"));
        assert!(validate_host_and_origin(&uri, &h_dup, &hosts, &origins).is_err());

        // Empty allowed_hosts fails closed
        assert!(validate_host_and_origin(&uri, &h_v6, &[], &origins).is_err());

        // Empty allowed_origins fails closed whenever Origin is present
        let mut h_orig = HeaderMap::new();
        h_orig.insert(HOST, HeaderValue::from_static("127.0.0.1:3741"));
        h_orig.insert(ORIGIN, HeaderValue::from_static("http://127.0.0.1:3000"));
        assert!(validate_host_and_origin(&uri, &h_orig, &hosts, &[]).is_err());

        // Origin normalization appends wildcard port for rmcp
        assert_eq!(
            normalize_rmcp_allowed_origins(&origins),
            vec![
                "http://127.0.0.1:*",
                "http://localhost:*",
                "app://obsidian.md:*"
            ]
        );

        // Bearer token checks
        let mut h_tok = HeaderMap::new();
        h_tok.insert(AUTHORIZATION, HeaderValue::from_static("Bearer secret_123"));
        assert!(verify_bearer_token(&h_tok, "secret_123"));
        assert!(!verify_bearer_token(&h_tok, "secret_124"));
        assert!(!verify_bearer_token(&h_tok, ""));
        assert!(!verify_bearer_token(&HeaderMap::new(), "secret_123"));
    }
}
