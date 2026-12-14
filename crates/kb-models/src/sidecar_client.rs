//! Optional lazy-reaped `uv` Python sidecar Unix Domain Socket JSON-RPC 2.0 client.
//!
//! Matches `sidecar/kb_sidecar/server.py` byte-for-byte:
//! - Transport: `AF_UNIX` `SOCK_STREAM` (`.kb/sidecar.sock`, mode `0600`), newline-delimited (`\n`)
//!   UTF-8 JSON-RPC 2.0 objects, max frame `32 MiB`.
//! - Lazy spawn via `uv run --project <sidecar_dir> python -m kb_sidecar.server --socket <sock> --idle-timeout <secs>`
//!   with bounded exponential backoff and transparent single respawn if the sidecar idle-reaped.
//! - Fail-closed `PolicyConfig` license checks BEFORE sending any embed/rerank/ETL request.
//! - Security invariant: [`SidecarClient::crawl_url`] ALWAYS forces `allow_localhost = false` so
//!   MCP `kb_ingest` can NEVER bypass SSRF loopback protection; localhost crawling is exposed ONLY
//!   via [`SidecarClient::crawl_url_allow_localhost`] for local CLI / integration tests.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use kb_core::{KbError, KbResult, PolicyConfig, SidecarConfig};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::process::Command;
use tokio::sync::Mutex as AsyncMutex;

use crate::common::finalize_mrl_vector;

/// 32 MiB maximum JSON-RPC frame size (matching `sidecar/kb_sidecar/server.py`).
pub const MAX_SIDECAR_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// macOS `sockaddr_un.sun_path` limit (104 bytes including NUL terminator).
const MAX_UNIX_SOCKET_PATH_LEN: usize = 103;
const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarCapabilities {
    pub mlx: bool,
    pub docling: bool,
    pub crawl4ai: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarHealth {
    pub status: String,
    pub pid: u32,
    pub idle_timeout_secs: u64,
    pub capabilities: SidecarCapabilities,
    pub loaded_models: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarShutdownResponse {
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarEvictResponse {
    pub evicted: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarEmbedResponse {
    pub vectors: Vec<Vec<f32>>,
    pub dimensions: usize,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SidecarRerankScore {
    pub index: usize,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SidecarRerankResponse {
    pub scores: Vec<SidecarRerankScore>,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct ParseDocumentRequest {
    pub path: PathBuf,
    pub format: Option<String>,
    pub engine: String,
    pub ocr: bool,
}

impl ParseDocumentRequest {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            format: None,
            engine: "docling".to_string(),
            ocr: false,
        }
    }

    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    pub fn with_engine(mut self, engine: impl Into<String>) -> Self {
        self.engine = engine.into();
        self
    }

    pub fn with_ocr(mut self, ocr: bool) -> Self {
        self.ocr = ocr;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedDocumentMetadata {
    pub source_path: String,
    pub format: String,
    pub char_count: usize,
    pub table_count: usize,
    pub heading_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedDocumentResult {
    pub markdown: String,
    pub title: Option<String>,
    pub page_count: Option<usize>,
    pub engine: String,
    pub metadata: ParsedDocumentMetadata,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CrawlUrlMetadata {
    pub requested_url: String,
    pub final_url: String,
    pub status_code: Option<u16>,
    pub redirects_followed: usize,
    pub char_count: usize,
    pub truncated: bool,
    pub trust_tier: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CrawlUrlResult {
    pub markdown: String,
    pub title: Option<String>,
    pub url: String,
    pub engine: String,
    pub metadata: CrawlUrlMetadata,
}

#[derive(Serialize)]
struct JsonRpcRequest<'a> {
    jsonrpc: &'static str,
    id: u64,
    method: &'a str,
    params: serde_json::Value,
}

#[derive(Deserialize)]
struct JsonRpcResponse {
    #[allow(dead_code)]
    jsonrpc: String,
    id: Option<serde_json::Value>,
    result: Option<serde_json::Value>,
    error: Option<JsonRpcError>,
}

#[derive(Deserialize)]
struct JsonRpcError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<serde_json::Value>,
}

/// Lazy-spawning Unix Domain Socket JSON-RPC 2.0 client for `kb-sidecar`.
#[derive(Clone)]
pub struct SidecarClient {
    inner: Arc<SidecarClientInner>,
}

struct SidecarClientInner {
    config: SidecarConfig,
    policy: PolicyConfig,
    vault_root: PathBuf,
    socket_path: PathBuf,
    auto_spawn: bool,
    startup_timeout: Duration,
    rpc_timeout: Duration,
    next_id: AtomicU64,
    spawn_gate: AsyncMutex<()>,
    last_stderr: Arc<Mutex<String>>,
}

impl fmt::Debug for SidecarClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SidecarClient")
            .field("socket_path", &self.inner.socket_path)
            .field("enabled", &self.inner.config.enabled)
            .field("idle_timeout_secs", &self.inner.config.idle_timeout_secs)
            .field("auto_spawn", &self.inner.auto_spawn)
            .finish()
    }
}

impl SidecarClient {
    /// Construct a new sidecar client resolved against `vault_root`.
    pub fn new(config: SidecarConfig, policy: PolicyConfig, vault_root: PathBuf) -> KbResult<Self> {
        let socket_path = if config.socket_path.is_absolute() {
            config.socket_path.clone()
        } else {
            vault_root.join(&config.socket_path)
        };
        #[cfg(target_os = "macos")]
        {
            let byte_len = socket_path.as_os_str().as_encoded_bytes().len();
            if byte_len > MAX_UNIX_SOCKET_PATH_LEN {
                return Err(KbError::BadRequest(format!(
                    "sidecar Unix socket path `{}` exceeds macOS AF_UNIX sun_path limit ({byte_len} > {MAX_UNIX_SOCKET_PATH_LEN} bytes)",
                    socket_path.display()
                )));
            }
        }
        Ok(Self {
            inner: Arc::new(SidecarClientInner {
                config,
                policy,
                vault_root,
                socket_path,
                auto_spawn: true,
                startup_timeout: DEFAULT_STARTUP_TIMEOUT,
                rpc_timeout: DEFAULT_RPC_TIMEOUT,
                next_id: AtomicU64::new(1),
                spawn_gate: AsyncMutex::new(()),
                last_stderr: Arc::new(Mutex::new(String::new())),
            }),
        })
    }

    pub fn with_auto_spawn(self, auto_spawn: bool) -> Self {
        Self {
            inner: Arc::new(SidecarClientInner {
                config: self.inner.config.clone(),
                policy: self.inner.policy.clone(),
                vault_root: self.inner.vault_root.clone(),
                socket_path: self.inner.socket_path.clone(),
                auto_spawn,
                startup_timeout: self.inner.startup_timeout,
                rpc_timeout: self.inner.rpc_timeout,
                next_id: AtomicU64::new(self.inner.next_id.load(Ordering::Relaxed)),
                spawn_gate: AsyncMutex::new(()),
                last_stderr: Arc::clone(&self.inner.last_stderr),
            }),
        }
    }

    pub fn with_timeouts(self, startup_timeout: Duration, rpc_timeout: Duration) -> Self {
        Self {
            inner: Arc::new(SidecarClientInner {
                config: self.inner.config.clone(),
                policy: self.inner.policy.clone(),
                vault_root: self.inner.vault_root.clone(),
                socket_path: self.inner.socket_path.clone(),
                auto_spawn: self.inner.auto_spawn,
                startup_timeout,
                rpc_timeout,
                next_id: AtomicU64::new(self.inner.next_id.load(Ordering::Relaxed)),
                spawn_gate: AsyncMutex::new(()),
                last_stderr: Arc::clone(&self.inner.last_stderr),
            }),
        }
    }

    pub fn config(&self) -> &SidecarConfig {
        &self.inner.config
    }

    pub fn policy(&self) -> &PolicyConfig {
        &self.inner.policy
    }

    pub fn socket_path(&self) -> &Path {
        &self.inner.socket_path
    }

    pub fn is_enabled(&self) -> bool {
        self.inner.config.enabled
    }

    /// Check sidecar health, capabilities, PID, and currently loaded MLX models.
    pub async fn health(&self) -> KbResult<SidecarHealth> {
        self.call_rpc("health", serde_json::json!({})).await
    }

    /// Ask the running sidecar to evict models, unlink its socket, and exit cleanly.
    /// Does NOT spawn the sidecar if it is already stopped.
    pub async fn shutdown(&self) -> KbResult<SidecarShutdownResponse> {
        match self
            .send_single_request("shutdown", serde_json::json!({}))
            .await
        {
            Ok(val) => serde_json::from_value(val)
                .map_err(|e| KbError::Internal(format!("invalid sidecar shutdown response: {e}"))),
            Err(SendError::Transport(_)) => Ok(SidecarShutdownResponse {
                status: "already_stopped".to_string(),
            }),
            Err(SendError::Fatal(e)) => Err(e),
        }
    }

    /// Evict all loaded MLX models and cached Docling converters inside the sidecar.
    pub async fn evict_models(&self) -> KbResult<SidecarEvictResponse> {
        self.call_rpc("evict_models", serde_json::json!({})).await
    }

    /// Run Tier B MLX embedding inside the sidecar.
    /// Enforces `PolicyConfig::validate_model_license` fail-closed before sending any RPC.
    pub async fn embed(
        &self,
        model: &str,
        texts: &[String],
        dimensions: Option<usize>,
        is_query: bool,
    ) -> KbResult<SidecarEmbedResponse> {
        self.inner.policy.validate_model_license(model)?;
        if texts.is_empty() {
            return Ok(SidecarEmbedResponse {
                vectors: Vec::new(),
                dimensions: dimensions.unwrap_or(0),
                model: model.to_string(),
            });
        }
        let params = serde_json::json!({
            "model": model,
            "texts": texts,
            "dimensions": dimensions,
            "is_query": is_query,
            "allow_non_commercial": self.inner.policy.allows_non_commercial_models(),
        });
        let mut resp: SidecarEmbedResponse = self.call_rpc("embed", params).await?;
        if resp.vectors.len() != texts.len() {
            return Err(KbError::Internal(format!(
                "sidecar embed returned {} vectors for {} texts",
                resp.vectors.len(),
                texts.len()
            )));
        }
        let target_dim = dimensions.unwrap_or(resp.dimensions.max(1));
        for vec in &mut resp.vectors {
            *vec = finalize_mrl_vector(vec, target_dim)?;
        }
        if let Some(first) = resp.vectors.first() {
            resp.dimensions = first.len();
        }
        Ok(resp)
    }

    /// Run Tier B MLX reranking inside the sidecar.
    /// Enforces `PolicyConfig::validate_model_license` fail-closed before sending any RPC.
    pub async fn rerank(
        &self,
        model: &str,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> KbResult<SidecarRerankResponse> {
        self.inner.policy.validate_model_license(model)?;
        if documents.is_empty() {
            return Ok(SidecarRerankResponse {
                scores: Vec::new(),
                model: model.to_string(),
            });
        }
        let params = serde_json::json!({
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "allow_non_commercial": self.inner.policy.allows_non_commercial_models(),
        });
        let resp: SidecarRerankResponse = self.call_rpc("rerank", params).await?;
        for item in &resp.scores {
            if !item.score.is_finite() {
                return Err(KbError::Internal(
                    "sidecar rerank returned non-finite score".into(),
                ));
            }
        }
        Ok(resp)
    }

    /// Parse a local PDF, DOCX, or PPTX file into Markdown using MIT Docling.
    /// Enforces `PolicyConfig::validate_etl_license` fail-closed before sending any RPC.
    pub async fn parse_document(
        &self,
        path: &Path,
        format: Option<&str>,
    ) -> KbResult<ParsedDocumentResult> {
        let mut req = ParseDocumentRequest::new(path);
        if let Some(fmt) = format {
            req = req.with_format(fmt);
        }
        self.parse_document_with_options(&req).await
    }

    /// Parse a local document with explicit ETL engine / OCR / format options.
    /// Enforces `PolicyConfig::validate_etl_license` fail-closed BEFORE sending any RPC.
    pub async fn parse_document_with_options(
        &self,
        req: &ParseDocumentRequest,
    ) -> KbResult<ParsedDocumentResult> {
        self.inner.policy.validate_etl_license(&req.engine)?;
        let params = serde_json::json!({
            "path": req.path.to_string_lossy(),
            "format": req.format.as_deref().unwrap_or("auto"),
            "engine": req.engine,
            "ocr": req.ocr,
            "allow_non_commercial": self.inner.policy.allow_restricted_etl_weights,
        });
        self.call_rpc("parse_document", params).await
    }

    /// Crawl a web URL into clean Markdown via Apache-2.0 Crawl4AI.
    ///
    /// **SECURITY INVARIANT:** Always sends `allow_localhost: false` so MCP `kb_ingest`
    /// can NEVER bypass the sidecar's SSRF loopback guard.
    pub async fn crawl_url(&self, url: &str, max_chars: Option<usize>) -> KbResult<CrawlUrlResult> {
        self.crawl_url_internal(url, max_chars, "crawl4ai", false)
            .await
    }

    /// Crawl a web URL with an explicit ETL engine check (still forces `allow_localhost = false`).
    pub async fn crawl_url_with_engine(
        &self,
        url: &str,
        max_chars: Option<usize>,
        engine: &str,
    ) -> KbResult<CrawlUrlResult> {
        self.crawl_url_internal(url, max_chars, engine, false).await
    }

    /// Local CLI / integration-test ONLY opt-in for crawling `127.0.0.1` / `localhost`.
    ///
    /// **NEVER invoke from MCP `kb_ingest` handlers.**
    pub async fn crawl_url_allow_localhost(
        &self,
        url: &str,
        max_chars: Option<usize>,
        allow_localhost: bool,
    ) -> KbResult<CrawlUrlResult> {
        self.crawl_url_internal(url, max_chars, "crawl4ai", allow_localhost)
            .await
    }

    async fn crawl_url_internal(
        &self,
        url: &str,
        max_chars: Option<usize>,
        engine: &str,
        allow_localhost: bool,
    ) -> KbResult<CrawlUrlResult> {
        self.inner.policy.validate_etl_license(engine)?;
        let params = serde_json::json!({
            "url": url,
            "max_chars": max_chars,
            "engine": engine,
            "allow_localhost": allow_localhost,
            "allow_non_commercial": self.inner.policy.allow_restricted_etl_weights,
        });
        self.call_rpc("crawl_url", params).await
    }

    async fn call_rpc<T: for<'de> Deserialize<'de>>(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> KbResult<T> {
        match self.send_single_request(method, params.clone()).await {
            Ok(val) => serde_json::from_value(val).map_err(|e| {
                KbError::Internal(format!("invalid sidecar `{method}` response json: {e}"))
            }),
            Err(SendError::Fatal(e)) => Err(e),
            Err(SendError::Transport(first_err)) => {
                if !self.inner.auto_spawn {
                    return Err(KbError::Internal(format!(
                        "sidecar socket `{}` unavailable ({first_err}) and auto_spawn is disabled",
                        self.inner.socket_path.display()
                    )));
                }
                // Lazy spawn or transparent respawn after idle reap, then retry once.
                self.ensure_spawned().await?;
                match self.send_single_request(method, params).await {
                    Ok(val) => serde_json::from_value(val).map_err(|e| {
                        KbError::Internal(format!("invalid sidecar `{method}` response json: {e}"))
                    }),
                    Err(SendError::Fatal(e)) => Err(e),
                    Err(SendError::Transport(second_err)) => Err(KbError::Internal(format!(
                        "sidecar `{method}` failed after spawn retry: {second_err}"
                    ))),
                }
            }
        }
    }

    async fn ensure_spawned(&self) -> KbResult<()> {
        let _gate = self.inner.spawn_gate.lock().await;
        // Another caller may have finished spawning while we waited on `spawn_gate`.
        if UnixStream::connect(&self.inner.socket_path).await.is_ok() {
            return Ok(());
        }

        let sidecar_dir = self.resolve_sidecar_dir()?;
        if let Some(parent) = self.inner.socket_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        self.inner.last_stderr.lock().clear();

        let mut cmd = Command::new(&self.inner.config.uv_path);
        cmd.arg("run")
            .arg("--project")
            .arg(&sidecar_dir)
            .arg("python")
            .arg("-m")
            .arg("kb_sidecar.server")
            .arg("--socket")
            .arg(&self.inner.socket_path)
            .arg("--idle-timeout")
            .arg(self.inner.config.idle_timeout_secs.to_string())
            .env_remove("KB_SIDECAR_ALLOW_LOCALHOST")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(false);

        tracing::info!(
            uv = %self.inner.config.uv_path,
            sidecar_dir = %sidecar_dir.display(),
            socket = %self.inner.socket_path.display(),
            idle_timeout_secs = self.inner.config.idle_timeout_secs,
            "lazy-spawning kb-sidecar process"
        );

        let mut child = cmd.spawn().map_err(|e| {
            KbError::Internal(format!(
                "failed to spawn sidecar via `{}`: {e}",
                self.inner.config.uv_path
            ))
        })?;

        // Drain child stderr asynchronously so the pipe never fills and errors are captured.
        if let Some(stderr) = child.stderr.take() {
            let buf = Arc::clone(&self.inner.last_stderr);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    let mut guard = buf.lock();
                    guard.push_str(&line);
                    if guard.len() > 4096 {
                        let excess = guard.len() - 4096;
                        let cut = guard
                            .char_indices()
                            .find(|(idx, _)| *idx >= excess)
                            .map(|(idx, _)| idx)
                            .unwrap_or(guard.len());
                        guard.drain(..cut);
                    }
                    line.clear();
                }
            });
        }

        // Wait for Unix socket readiness with bounded backoff.
        let deadline = Instant::now() + self.inner.startup_timeout;
        let mut backoff = Duration::from_millis(20);
        loop {
            if UnixStream::connect(&self.inner.socket_path).await.is_ok() {
                // Reap the child in the background once it eventually exits (idle reap / shutdown).
                tokio::spawn(async move {
                    let _ = child.wait().await;
                });
                return Ok(());
            }

            if let Ok(Some(status)) = child.try_wait() {
                let stderr_tail = self.inner.last_stderr.lock().trim().to_string();
                return Err(KbError::Internal(format!(
                    "kb-sidecar exited prematurely with {status} before socket `{}` became ready{}",
                    self.inner.socket_path.display(),
                    if stderr_tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {stderr_tail}")
                    }
                )));
            }

            if Instant::now() >= deadline {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let stderr_tail = self.inner.last_stderr.lock().trim().to_string();
                return Err(KbError::Internal(format!(
                    "timed out after {:?} waiting for sidecar socket `{}`{}",
                    self.inner.startup_timeout,
                    self.inner.socket_path.display(),
                    if stderr_tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {stderr_tail}")
                    }
                )));
            }

            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(Duration::from_millis(150));
        }
    }

    fn resolve_sidecar_dir(&self) -> KbResult<PathBuf> {
        if let Some(ref explicit) = self.inner.config.sidecar_dir {
            let resolved = if explicit.is_absolute() {
                explicit.clone()
            } else {
                self.inner.vault_root.join(explicit)
            };
            if resolved.join("pyproject.toml").is_file() {
                return Ok(resolved);
            }
            return Err(KbError::BadRequest(format!(
                "configured sidecar.sidecar_dir `{}` does not contain pyproject.toml",
                resolved.display()
            )));
        }

        let vault_candidate = self.inner.vault_root.join("sidecar");
        if vault_candidate.join("pyproject.toml").is_file() {
            return Ok(vault_candidate);
        }

        if let Ok(cwd) = std::env::current_dir() {
            let cwd_candidate = cwd.join("sidecar");
            if cwd_candidate.join("pyproject.toml").is_file() {
                return Ok(cwd_candidate);
            }
        }

        let workspace_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("sidecar");
        if workspace_candidate.join("pyproject.toml").is_file() {
            return Ok(workspace_candidate);
        }

        Err(KbError::BadRequest(
            "could not locate `sidecar/` project directory; set `sidecar.sidecar_dir` in kb.toml"
                .to_string(),
        ))
    }

    async fn send_single_request(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, SendError> {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let req = JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method,
            params,
        };
        let mut encoded = serde_json::to_vec(&req)
            .map_err(|e| SendError::Fatal(KbError::Internal(format!("json encode failed: {e}"))))?;
        encoded.push(b'\n');
        if encoded.len() > MAX_SIDECAR_FRAME_BYTES {
            return Err(SendError::Fatal(KbError::BadRequest(format!(
                "sidecar request exceeds {MAX_SIDECAR_FRAME_BYTES}-byte frame limit"
            ))));
        }

        let fut = async {
            let mut stream = UnixStream::connect(&self.inner.socket_path)
                .await
                .map_err(|e| SendError::Transport(e.to_string()))?;

            stream
                .write_all(&encoded)
                .await
                .map_err(|e| SendError::Transport(e.to_string()))?;
            stream
                .flush()
                .await
                .map_err(|e| SendError::Transport(e.to_string()))?;

            let mut limited = BufReader::new(stream).take((MAX_SIDECAR_FRAME_BYTES + 1) as u64);
            let mut line = String::new();
            let bytes = limited
                .read_line(&mut line)
                .await
                .map_err(|e| SendError::Transport(e.to_string()))?;
            if bytes == 0 {
                return Err(SendError::Transport(
                    "sidecar closed connection before sending response".to_string(),
                ));
            }
            if bytes > MAX_SIDECAR_FRAME_BYTES {
                return Err(SendError::Fatal(KbError::Internal(format!(
                    "sidecar response exceeded {MAX_SIDECAR_FRAME_BYTES}-byte frame limit"
                ))));
            }

            let resp: JsonRpcResponse = serde_json::from_str(line.trim()).map_err(|e| {
                SendError::Fatal(KbError::Internal(format!(
                    "invalid JSON-RPC 2.0 response from sidecar: {e}"
                )))
            })?;

            if let Some(ref resp_id) = resp.id
                && resp_id.as_u64() != Some(id)
            {
                return Err(SendError::Fatal(KbError::Internal(format!(
                    "sidecar JSON-RPC id mismatch: expected {id}, got {resp_id}"
                ))));
            }

            if let Some(err) = resp.error {
                return Err(SendError::Fatal(map_sidecar_rpc_error(err)));
            }

            resp.result.ok_or_else(|| {
                SendError::Fatal(KbError::Internal(
                    "sidecar JSON-RPC response missing both `result` and `error`".to_string(),
                ))
            })
        };

        match tokio::time::timeout(self.inner.rpc_timeout, fut).await {
            Ok(res) => res,
            Err(_) => Err(SendError::Fatal(KbError::Internal(format!(
                "sidecar `{method}` timed out after {:?}",
                self.inner.rpc_timeout
            )))),
        }
    }
}

enum SendError {
    Transport(String),
    Fatal(KbError),
}

fn map_sidecar_rpc_error(err: JsonRpcError) -> KbError {
    let kind = err
        .data
        .as_ref()
        .and_then(|d| d.get("kind"))
        .and_then(|k| k.as_str())
        .unwrap_or("unknown");

    match err.code {
        -32001 => {
            let target = err
                .data
                .as_ref()
                .and_then(|d| d.get("target"))
                .and_then(|t| t.as_str())
                .unwrap_or(&err.message);
            KbError::LicenseBlocked {
                model: target.to_string(),
            }
        }
        -32003 => KbError::PrivacyBlocked {
            reason: err.message,
        },
        -32602 => KbError::BadRequest(err.message),
        -32002 => KbError::BadRequest(format!("SIDECAR_CAPABILITY_UNAVAILABLE: {}", err.message)),
        _ => KbError::Internal(format!(
            "sidecar RPC error (code={}, kind={kind}): {}",
            err.code, err.message
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use axum::Router;
    use axum::response::Html;
    use axum::routing::get;
    use kb_core::LicensePolicy;

    use super::*;

    fn workspace_sidecar_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("sidecar")
            .canonicalize()
            .expect("workspace sidecar/ directory must exist")
    }

    #[tokio::test]
    async fn sidecar_client_blocks_restricted_models_and_etl_before_socket_io() {
        let dir = tempfile::Builder::new()
            .prefix("kbsc_lic")
            .tempdir_in("/tmp")
            .unwrap();
        let cfg = SidecarConfig {
            enabled: true,
            socket_path: dir.path().join("nonexistent.sock"),
            idle_timeout_secs: 30,
            uv_path: "uv".into(),
            sidecar_dir: Some(workspace_sidecar_dir()),
        };
        let client = SidecarClient::new(cfg, PolicyConfig::default(), dir.path().to_path_buf())
            .unwrap()
            .with_auto_spawn(false);

        assert_eq!(
            client
                .embed("jinaai/jina-embeddings-v4", &["hi".into()], Some(64), false)
                .await
                .unwrap_err()
                .code(),
            "POLICY_LICENSE_BLOCKED"
        );
        assert_eq!(
            client
                .embed("vidore/colqwen2.5-v0.2", &["hi".into()], Some(64), false)
                .await
                .unwrap_err()
                .code(),
            "POLICY_LICENSE_BLOCKED"
        );
        assert_eq!(
            client
                .rerank("jina-reranker-v3.5", "q", &["doc".into()], None)
                .await
                .unwrap_err()
                .code(),
            "POLICY_LICENSE_BLOCKED"
        );
        assert_eq!(
            client
                .parse_document_with_options(
                    &ParseDocumentRequest::new("/tmp/fake.pdf").with_engine("marker")
                )
                .await
                .unwrap_err()
                .code(),
            "POLICY_LICENSE_BLOCKED"
        );
        assert_eq!(
            client
                .parse_document_with_options(
                    &ParseDocumentRequest::new("/tmp/fake.pdf").with_engine("mineru")
                )
                .await
                .unwrap_err()
                .code(),
            "POLICY_LICENSE_BLOCKED"
        );
    }

    #[tokio::test]
    async fn live_sidecar_e2e_health_docling_pdf_crawl4ai_ssrf_license_and_respawn() {
        let sidecar_dir = workspace_sidecar_dir();
        let sock_dir = tempfile::Builder::new()
            .prefix("kbsc")
            .tempdir_in("/tmp")
            .unwrap();
        let socket_path = sock_dir.path().join("s.sock");

        // 1. Generate a real multi-section PDF with heading + table using fpdf2 in sidecar venv.
        let pdf_path = sock_dir.path().join("sample_adr.pdf");
        let pdf_script = r#"
import sys
from fpdf import FPDF
pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
pdf.cell(0, 10, "ADR-042: Hybrid Dual-Plane Storage", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 6, "SQLite WAL provides ACID outbox durability while LanceDB executes IVF_RQ vector search and BM25F lexical search.")
pdf.ln(3)
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 8, "Component Matrix", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 10)
with pdf.table() as table:
    row = table.row()
    row.cell("Plane")
    row.cell("Engine")
    row = table.row()
    row.cell("Control")
    row.cell("SQLite WAL")
    row = table.row()
    row.cell("Search")
    row.cell("LanceDB IVF_RQ")
pdf.output(sys.argv[1])
"#;
        let gen_status = Command::new("uv")
            .arg("run")
            .arg("--project")
            .arg(&sidecar_dir)
            .arg("python")
            .arg("-c")
            .arg(pdf_script)
            .arg(&pdf_path)
            .status()
            .await
            .expect("uv python fpdf2 fixture generator should run");
        assert!(gen_status.success(), "fpdf2 sample PDF generation failed");
        assert!(pdf_path.is_file());

        // 2. Start a real local HTTP server serving HTML documentation with nav boilerplate + code.
        let html_body = r#"<!DOCTYPE html>
<html>
<head><title>Second Brain Architecture</title></head>
<body>
  <nav>GLOBAL_NAV_BOILERPLATE_SKIP_ME</nav>
  <main>
    <h1>Second Brain Cutover Guide</h1>
    <p>Embedded LanceDB provides IVF_RQ quantization and CombinedFieldsQuery BM25F search.</p>
    <pre><code class="language-rust">let bits = storage_cfg.ivf_rq_bits_for_count(100_000);</code></pre>
  </main>
  <footer>FOOTER_BOILERPLATE_SKIP_ME</footer>
</body>
</html>"#;
        let app = Router::new().route("/docs/cutover", get(move || async move { Html(html_body) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let http_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let local_url = format!("http://{addr}/docs/cutover");

        // 3. Create SidecarClient pointing to nonexistent socket -> lazy spawn on first call.
        let cfg = SidecarConfig {
            enabled: true,
            socket_path: socket_path.clone(),
            idle_timeout_secs: 60,
            uv_path: "uv".into(),
            sidecar_dir: Some(sidecar_dir.clone()),
        };
        let client = SidecarClient::new(
            cfg.clone(),
            PolicyConfig::default(),
            sock_dir.path().to_path_buf(),
        )
        .unwrap()
        .with_timeouts(Duration::from_secs(30), Duration::from_secs(120));

        assert!(!socket_path.exists());

        // 4. health() lazy-spawns the real Python sidecar & binds mode 0600 AF_UNIX socket.
        let h1 = client.health().await.expect("live sidecar health failed");
        assert_eq!(h1.status, "ok");
        assert!(h1.pid > 0);
        assert!(h1.capabilities.docling, "docling extra should be installed");
        assert!(
            h1.capabilities.crawl4ai,
            "crawl4ai extra should be installed"
        );
        let mode = std::fs::metadata(&socket_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "sidecar socket must have mode 0600");

        // 5. Real PDF parse_document via Docling over AF_UNIX!
        let parsed = client
            .parse_document(&pdf_path, Some("pdf"))
            .await
            .expect("live Docling PDF parse failed");
        assert_eq!(parsed.engine, "docling");
        assert_eq!(parsed.metadata.format, "pdf");
        assert!(parsed.metadata.char_count > 50);
        assert!(
            parsed.markdown.contains("ADR-042") || parsed.markdown.contains("Dual-Plane"),
            "parsed markdown missing PDF heading: {}",
            parsed.markdown
        );
        assert!(
            parsed.markdown.contains("LanceDB") && parsed.markdown.contains("SQLite"),
            "parsed markdown missing PDF body/table content: {}",
            parsed.markdown
        );

        // 6. Security requirement: default `crawl_url` ALWAYS sends `allow_localhost: false` -> BLOCKED!
        let ssrf_err = client
            .crawl_url(&local_url, None)
            .await
            .expect_err("default crawl_url MUST block 127.0.0.1 loopback");
        assert_eq!(ssrf_err.code(), "POLICY_PRIVACY_BLOCKED");

        // 7. Explicit local-test opt-in `crawl_url_allow_localhost(..., true)` -> real Crawl4AI crawl!
        let crawled = client
            .crawl_url_allow_localhost(&local_url, Some(4000), true)
            .await
            .expect("live Crawl4AI local crawl failed");
        assert_eq!(crawled.engine, "crawl4ai");
        assert_eq!(crawled.metadata.trust_tier, "untrusted_external");
        assert_eq!(crawled.metadata.status_code, Some(200));
        assert!(
            crawled.markdown.contains("Second Brain Cutover Guide")
                || crawled.markdown.contains("IVF_RQ"),
            "crawled markdown missing main content: {}",
            crawled.markdown
        );
        assert!(
            !crawled.markdown.contains("GLOBAL_NAV_BOILERPLATE_SKIP_ME"),
            "nav boilerplate should be stripped: {}",
            crawled.markdown
        );

        // 8. Verify live server-side JSON-RPC -32001 license policy mapping over the wire too!
        let permissive_client = SidecarClient::new(
            cfg.clone(),
            PolicyConfig {
                license_policy: LicensePolicy::PersonalNonCommercial,
                vault_profile: "personal_non_commercial".into(),
                allow_non_commercial_models: false, // client blocks unless true, so test via raw RPC
                allow_restricted_etl_weights: false,
                ..Default::default()
            },
            sock_dir.path().to_path_buf(),
        )
        .unwrap();
        let raw_lic_err = permissive_client
            .send_single_request(
                "embed",
                serde_json::json!({
                    "model": "vidore/colqwen2.5-v0.2",
                    "texts": ["test"],
                    "allow_non_commercial": false
                }),
            )
            .await;
        match raw_lic_err {
            Err(SendError::Fatal(err)) => assert_eq!(err.code(), "POLICY_LICENSE_BLOCKED"),
            _ => panic!("expected Fatal(POLICY_LICENSE_BLOCKED) from live sidecar"),
        }

        // 9. evict_models() succeeds cleanly.
        let evict = client.evict_models().await.unwrap();
        assert!(evict.evicted.is_empty());

        // 10. shutdown() cleanly stops sidecar & unlinks socket.
        let shut = client.shutdown().await.unwrap();
        assert_eq!(shut.status, "shutting_down");

        let deadline = Instant::now() + Duration::from_secs(5);
        while socket_path.exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            !socket_path.exists(),
            "sidecar should remove socket on shutdown"
        );

        // 11. Transparent respawn after shutdown/reap spawns a fresh process with a new PID!
        let h2 = client
            .health()
            .await
            .expect("sidecar should transparently respawn");
        assert_eq!(h2.status, "ok");
        assert_ne!(h2.pid, h1.pid, "respawned sidecar should have a new PID");

        // 12. Clean final shutdown so zero orphan processes remain.
        let shut2 = client.shutdown().await.unwrap();
        assert_eq!(shut2.status, "shutting_down");
        http_task.abort();
    }
}
