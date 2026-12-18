//! Official `rmcp 3.13.0` MCP Server (`ServerHandler`) + Streamable HTTP transport (`axum` +
//! `StreamableHttpService`) + loopback `/health` and token-authenticated `/daemon/proxy` endpoints.
//!
//! Replaces the hand-rolled `http_server.rs` (1,073 LOC) and `protocol.rs` (489 LOC) completely.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header::ORIGIN};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kb_core::{CallerContext, KbConfig, KbError, KbResult};
use kb_engine::{
    AdminRequest, BrainEngine, JobRecord, JobState, OutlineRequest, QueryRequest, ReadRequest,
    SearchRequest, TraverseRequest,
};
use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CancelTaskParams, DetailedTask,
    DiscoverResult, GetTaskParams, GetTaskResult, Implementation, InitializeRequestParams,
    InitializeResult, JsonObject, ListResourceTemplatesResult, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ReadResourceRequestParams,
    ReadResourceResponse, ResultType, ServerCapabilities, ServerConfig, Task, TaskPayload,
    TaskStatus, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::tower::{
    StreamableHttpServerConfig, StreamableHttpService,
};
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::resources;
use crate::security_middleware::{
    DaemonTokenGuard, LoopbackSecurityLayer, normalize_rmcp_allowed_origins,
    resolve_loopback_bind_addr, verify_bearer_token,
};
use crate::tools::{build_mcp_tools, dispatch_tool_call};

pub const PROTOCOL_2026_07_28: &str = "2026-07-28";
pub const PROTOCOL_2025_11_25: &str = "2025-11-25";

// =============================================================================
// Official `rmcp 3.13.0` ServerHandler Backed by `Arc<BrainEngine>`
// =============================================================================

/// Second Brain MCP Server implementing official [`rmcp::ServerHandler`].
///
/// - Advertises `tools`, `resources`, and SEP-2663 `io.modelcontextprotocol/tasks` capabilities.
/// - Validates all 7 Phase 2 tool schemas at construction via [`crate::schema_flat`] (**0 union keywords**).
/// - Strictly enforces `CallerContext::McpAgent` on `kb_search`/`kb_outline`/`kb_traverse` and
///   `is_mcp_agent = true` on `kb_propose` / `kb_ingest` / `kb_read` / `resources/read`.
#[derive(Clone)]
pub struct KbMcpServer {
    engine: Arc<BrainEngine>,
    tools: Arc<Vec<Tool>>,
}

impl KbMcpServer {
    /// Construct a [`KbMcpServer`], building and asserting union-free schemas for all 7 MCP tools.
    pub fn try_new(engine: Arc<BrainEngine>) -> KbResult<Self> {
        let tools = build_mcp_tools()?;
        Ok(Self {
            engine,
            tools: Arc::new(tools),
        })
    }

    /// Construct a [`KbMcpServer`], panicking only if compile-time tool schemas ever violate the
    /// union-free JSON Schema invariant.
    pub fn new(engine: Arc<BrainEngine>) -> Self {
        Self::try_new(engine).expect("KB MCP tool schemas must be strictly union-free")
    }

    pub fn engine(&self) -> &Arc<BrainEngine> {
        &self.engine
    }

    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }
}

impl From<Arc<BrainEngine>> for KbMcpServer {
    fn from(engine: Arc<BrainEngine>) -> Self {
        Self::new(engine)
    }
}

impl ServerHandler for KbMcpServer {
    fn get_info(&self) -> ServerConfig {
        let capabilities = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .enable_tasks()
            .build();
        ServerConfig::new(capabilities)
            .with_protocol_version(ProtocolVersion::V_2026_07_28)
            .with_server_info(Implementation::new(
                "kb-second-brain",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(
                "Second Brain KB (4-Tier Progressive Disclosure): read kb://standards/hot-core for Tier-0 pinned invariants & KB TOC, use kb_search for Tier-1 compact decision cards (<=1,100 tokens), kb_outline for Tier-2 PageIndex heading trees & links, kb_read for Tier-3 exact intact sections/visual pages + BLAKE3 CAS hashes, kb_traverse for Tier-4 typed link walks, kb_propose for CAS-guarded edits/proposals, kb_ingest for external/local sources, and kb_admin for health/spend/doc_gaps/eval_summary/reindex.",
            )
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, ErrorData> {
        self.engine.warmup_embedder_detached();
        context.peer.set_peer_info(request.clone());
        self.negotiate_initialize(&request)
    }

    async fn discover(
        &self,
        _context: RequestContext<RoleServer>,
    ) -> Result<DiscoverResult, ErrorData> {
        self.engine.warmup_embedder_detached();
        let mut result = DiscoverResult::from_server_info(
            self.supported_protocol_versions().into_owned(),
            self.get_info(),
        );
        result.ttl_ms = self.engine.config.server.resource_ttl_ms;
        result.cache_scope = CacheScope::Private;
        Ok(result)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        self.engine.warmup_embedder_detached();
        Ok(ListToolsResult {
            result_type: Some(ResultType::COMPLETE),
            meta: None,
            next_cursor: None,
            ttl_ms: Some(self.engine.config.server.resource_ttl_ms),
            cache_scope: Some(CacheScope::Private),
            tools: (*self.tools).clone(),
        })
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tools.iter().find(|t| t.name == name).cloned()
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let session_id = extract_session_id(&context);
        dispatch_tool_call(&self.engine, request, context.ct, &session_id).await
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        resources::list_resources(&self.engine)
    }

    async fn list_resource_templates(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, ErrorData> {
        Ok(resources::list_resource_templates(&self.engine))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, ErrorData> {
        resources::read_resource(&self.engine, &request.uri).map(Into::into)
    }

    async fn get_task(
        &self,
        request: GetTaskParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<GetTaskResult, ErrorData> {
        let Some(rec) = self.engine.get_job(&request.task_id) else {
            return Err(ErrorData::invalid_params(
                format!("task `{}` not found", request.task_id),
                None,
            ));
        };
        Ok(GetTaskResult::new(job_record_to_detailed_task(&rec)))
    }

    async fn cancel_task(
        &self,
        request: CancelTaskParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<(), ErrorData> {
        let Some(_rec) = self.engine.cancel_job(&request.task_id) else {
            return Err(ErrorData::invalid_params(
                format!("task `{}` not found", request.task_id),
                None,
            ));
        };
        Ok(())
    }
}

fn extract_session_id(context: &RequestContext<RoleServer>) -> String {
    if let Some(parts) = context.extensions.get::<http::request::Parts>()
        && let Some(sid) = parts
            .headers
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        return sid.to_string();
    }
    if let Some(sid) = context
        .meta
        .get("sessionId")
        .or_else(|| context.meta.get("session_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return sid.to_string();
    }
    "default".to_string()
}

fn job_record_to_detailed_task(rec: &JobRecord) -> DetailedTask {
    let status = match rec.state {
        JobState::Working => TaskStatus::Working,
        JobState::Completed => TaskStatus::Completed,
        JobState::Failed => TaskStatus::Failed,
        JobState::Cancelled => TaskStatus::Cancelled,
    };

    let mut task = Task::new(
        rec.job_id.clone(),
        status,
        rec.created_at.to_rfc3339(),
        rec.updated_at.to_rfc3339(),
    )
    .with_status_message(rec.message.clone());

    if status == TaskStatus::Working {
        task = task.with_poll_interval_ms(500);
    }

    let payload = match rec.state {
        JobState::Working => TaskPayload::Working,
        JobState::Cancelled => TaskPayload::Cancelled,
        JobState::Completed => {
            let result_obj: JsonObject = match &rec.result {
                Some(Value::Object(map)) => map.clone(),
                Some(other) => {
                    let mut map = JsonObject::new();
                    map.insert("result".to_string(), other.clone());
                    map.insert("progressPct".to_string(), json!(rec.progress_pct));
                    map
                }
                None => {
                    let mut map = JsonObject::new();
                    map.insert("status".to_string(), json!("completed"));
                    map.insert("progressPct".to_string(), json!(rec.progress_pct));
                    map
                }
            };
            TaskPayload::Completed { result: result_obj }
        }
        JobState::Failed => {
            let mut err_obj = JsonObject::new();
            err_obj.insert("code".to_string(), json!(-32000));
            err_obj.insert("message".to_string(), json!(rec.message));
            TaskPayload::Failed { error: err_obj }
        }
    };

    DetailedTask::new(task, payload)
}

// =============================================================================
// Loopback `/health` & Token-Authenticated `/daemon/proxy` Contracts (Wave 3 CLI)
// =============================================================================

/// Response payload returned by `GET /health` (loopback-only, Host/Origin guarded).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthEndpointResponse {
    pub status: String,
    pub pid: u32,
    pub version: String,
    pub vault_root: String,
    pub daemon_proxy: bool,
}

/// Typed read-only CLI command envelope accepted by `POST /daemon/proxy`.
///
/// Requires `Authorization: Bearer <token>` matching `.kb/daemon.token` (`0600` permissions)
/// and strictly rejects any request carrying a browser `Origin` header. Executes under
/// `CallerContext::LocalCli` (distinct from `CallerContext::McpAgent` on `/mcp`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum DaemonProxyRequest {
    Search(SearchRequest),
    Outline(OutlineRequest),
    Read(ReadRequest),
    Traverse(TraverseRequest),
    HotCore,
    Gaps {
        #[serde(default)]
        window_days: Option<u32>,
    },
    Query(QueryRequest),
    Status,
    Spend,
    Conflicts {
        #[serde(default)]
        as_of: Option<String>,
    },
}

/// Uniform JSON envelope returned by `POST /daemon/proxy`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonProxyResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl DaemonProxyResponse {
    fn success(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            error_code: None,
            error: None,
        }
    }

    fn failure(code: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            error_code: Some(code.into()),
            error: Some(error.into()),
        }
    }
}

#[derive(Clone)]
struct DaemonHttpState {
    engine: Arc<BrainEngine>,
    daemon_token: Arc<String>,
}

async fn health_handler(State(state): State<DaemonHttpState>) -> Response {
    let payload = HealthEndpointResponse {
        status: "ok".to_string(),
        pid: std::process::id(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        vault_root: state.engine.config.vault_root.display().to_string(),
        daemon_proxy: true,
    };
    let mut resp = (StatusCode::OK, Json(payload)).into_response();
    resp.headers_mut().insert(
        http::header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-store"),
    );
    resp
}

async fn daemon_proxy_handler(
    State(state): State<DaemonHttpState>,
    headers: HeaderMap,
    Json(req): Json<DaemonProxyRequest>,
) -> Response {
    // Defense-in-depth: local CLI processes never send a browser `Origin` header.
    if headers.contains_key(ORIGIN) {
        return (
            StatusCode::FORBIDDEN,
            Json(DaemonProxyResponse::failure(
                "FORBIDDEN_ORIGIN",
                "browser Origin header is forbidden on /daemon/proxy",
            )),
        )
            .into_response();
    }

    if !verify_bearer_token(&headers, &state.daemon_token) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(DaemonProxyResponse::failure(
                "UNAUTHORIZED",
                "missing or invalid daemon bearer token (.kb/daemon.token)",
            )),
        )
            .into_response();
    }

    let outcome: KbResult<Value> = match req {
        DaemonProxyRequest::Search(s) => state
            .engine
            .kb_search(&s, CallerContext::LocalCli)
            .await
            .and_then(|r| serde_json::to_value(r).map_err(|e| KbError::Internal(e.to_string()))),
        DaemonProxyRequest::Outline(o) => state
            .engine
            .kb_outline(&o, CallerContext::LocalCli)
            .and_then(|r| serde_json::to_value(r).map_err(|e| KbError::Internal(e.to_string()))),
        DaemonProxyRequest::Read(r) => state.engine.kb_read_local(&r).and_then(|resp| {
            serde_json::to_value(resp).map_err(|e| KbError::Internal(e.to_string()))
        }),
        DaemonProxyRequest::Traverse(t) => state
            .engine
            .kb_traverse(&t, CallerContext::LocalCli)
            .and_then(|r| serde_json::to_value(r).map_err(|e| KbError::Internal(e.to_string()))),
        DaemonProxyRequest::HotCore => state
            .engine
            .compile_hot_core(CallerContext::LocalCli)
            .and_then(|r| serde_json::to_value(r).map_err(|e| KbError::Internal(e.to_string()))),
        DaemonProxyRequest::Gaps { window_days } => {
            state
                .engine
                .kb_admin(&AdminRequest {
                    action: "doc_gaps".to_string(),
                    window_days,
                    ..Default::default()
                })
                .await
        }
        DaemonProxyRequest::Query(q) => state
            .engine
            .kb_query(&q, CallerContext::LocalCli)
            .await
            .and_then(|r| serde_json::to_value(r).map_err(|e| KbError::Internal(e.to_string()))),
        DaemonProxyRequest::Status => {
            state
                .engine
                .kb_admin(&AdminRequest {
                    action: "status".to_string(),
                    ..Default::default()
                })
                .await
        }
        DaemonProxyRequest::Spend => {
            state
                .engine
                .kb_admin(&AdminRequest {
                    action: "spend".to_string(),
                    ..Default::default()
                })
                .await
        }
        DaemonProxyRequest::Conflicts { as_of } => {
            state
                .engine
                .kb_admin(&AdminRequest {
                    action: "conflicts".to_string(),
                    as_of,
                    ..Default::default()
                })
                .await
        }
    };

    let mut resp = match outcome {
        Ok(data) => (StatusCode::OK, Json(DaemonProxyResponse::success(data))).into_response(),
        Err(err) => {
            let status = match &err {
                KbError::NotFound(_) | KbError::SectionNotFound { .. } => StatusCode::NOT_FOUND,
                KbError::BadRequest(_) | KbError::InvalidPath { .. } => StatusCode::BAD_REQUEST,
                KbError::PrivacyBlocked { .. }
                | KbError::PinnedNoteProtected { .. }
                | KbError::TrustElevationBlocked { .. }
                | KbError::LicenseBlocked { .. } => StatusCode::FORBIDDEN,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (
                status,
                Json(DaemonProxyResponse::failure(err.code(), err.to_string())),
            )
                .into_response()
        }
    };
    resp.headers_mut().insert(
        http::header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-store"),
    );
    resp
}

// =============================================================================
// HTTP Server Config, Axum Router Builder & Lifecycle Helpers
// =============================================================================

/// Configuration for the loopback `rmcp 3.13.0` Streamable HTTP server (`/mcp`, `/health`, `/daemon/proxy`).
#[derive(Debug, Clone)]
pub struct HttpServerConfig {
    pub host: String,
    pub port: u16,
    pub allowed_hosts: Vec<String>,
    pub allowed_origins: Vec<String>,
    pub legacy_session_mode: bool,
    pub json_response: bool,
    pub sse_keep_alive: Option<Duration>,
    pub cancellation_token: CancellationToken,
    /// Optional explicit directory where `daemon.token` (`0600`) is written (defaults to `engine.config.kb_dir()`).
    pub daemon_token_dir: Option<PathBuf>,
    /// Optional explicit bearer token override (defaults to cryptographically random 256-bit token).
    pub daemon_token_override: Option<String>,
}

impl HttpServerConfig {
    pub fn from_kb_config(cfg: &KbConfig) -> Self {
        let keep_alive = if cfg.server.sse_keep_alive_ms > 0 {
            Some(Duration::from_millis(cfg.server.sse_keep_alive_ms))
        } else {
            None
        };
        Self {
            host: cfg.server.host.clone(),
            port: cfg.server.port,
            allowed_hosts: cfg.server.allowed_hosts.clone(),
            allowed_origins: cfg.server.allowed_origins.clone(),
            legacy_session_mode: cfg.server.legacy_session_mode,
            json_response: true,
            sse_keep_alive: keep_alive,
            cancellation_token: CancellationToken::new(),
            daemon_token_dir: Some(cfg.kb_dir()),
            daemon_token_override: None,
        }
    }

    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }

    pub fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    pub fn with_allowed_hosts(mut self, hosts: Vec<String>) -> Self {
        self.allowed_hosts = hosts;
        self
    }

    pub fn with_allowed_origins(mut self, origins: Vec<String>) -> Self {
        self.allowed_origins = origins;
        self
    }

    pub fn with_legacy_session_mode(mut self, enabled: bool) -> Self {
        self.legacy_session_mode = enabled;
        self
    }

    pub fn with_json_response(mut self, enabled: bool) -> Self {
        self.json_response = enabled;
        self
    }

    pub fn with_cancellation_token(mut self, ct: CancellationToken) -> Self {
        self.cancellation_token = ct;
        self
    }

    pub fn with_daemon_token(mut self, token: impl Into<String>) -> Self {
        self.daemon_token_override = Some(token.into());
        self
    }

    /// Fail-closed validation that `host:port` resolves strictly to a loopback interface.
    pub fn validate_bind_addr(&self) -> KbResult<SocketAddr> {
        resolve_loopback_bind_addr(&self.host, self.port)
    }
}

/// Build the full `axum::Router` mounting:
/// - `/mcp` — official `rmcp 3.13.0` [`StreamableHttpService`] (`2026-07-28` stateless + `2025-11-25` legacy session)
/// - `GET /health` — loopback-only daemon health check
/// - `POST /daemon/proxy` — loopback-only, bearer-token-authenticated read-only CLI proxy
///
/// Wrapped globally in [`LoopbackSecurityLayer`] for DNS-rebinding `Host` + CSRF `Origin` defense.
pub fn build_http_router(
    engine: Arc<BrainEngine>,
    config: &HttpServerConfig,
    daemon_token: Arc<String>,
) -> KbResult<Router> {
    // Validate and pre-build all 7 union-free tool schemas at router construction!
    let base_server = KbMcpServer::try_new(engine.clone())?;

    let mut rmcp_cfg = StreamableHttpServerConfig::default()
        .with_allowed_hosts(config.allowed_hosts.clone())
        .with_allowed_origins(normalize_rmcp_allowed_origins(&config.allowed_origins))
        .with_legacy_session_mode(config.legacy_session_mode)
        .with_json_response(config.json_response)
        .with_sse_keep_alive(config.sse_keep_alive)
        .with_cancellation_token(config.cancellation_token.clone());
    if config.allowed_origins.is_empty() {
        rmcp_cfg = rmcp_cfg.enforce_origin_validation();
    }

    let session_manager = Arc::new(LocalSessionManager::default());
    let factory_server = base_server.clone();
    let mcp_service = StreamableHttpService::<KbMcpServer, LocalSessionManager>::new(
        move || Ok(factory_server.clone()),
        session_manager,
        rmcp_cfg,
    );

    let daemon_state = DaemonHttpState {
        engine,
        daemon_token,
    };

    let router = Router::new()
        .route_service("/mcp", mcp_service)
        .route("/health", get(health_handler))
        .route("/daemon/proxy", post(daemon_proxy_handler))
        .with_state(daemon_state)
        .layer(LoopbackSecurityLayer::new(
            config.allowed_hosts.clone(),
            config.allowed_origins.clone(),
        ));

    Ok(router)
}

/// Handle to a background-spawned Streamable HTTP server (bound to an explicit or ephemeral port).
pub struct RunningHttpServer {
    pub addr: SocketAddr,
    pub cancellation_token: CancellationToken,
    token_guard: DaemonTokenGuard,
    join_handle: Option<tokio::task::JoinHandle<KbResult<()>>>,
}

impl RunningHttpServer {
    pub fn base_url(&self) -> String {
        if self.addr.is_ipv6() {
            format!("http://[{}]:{}", self.addr.ip(), self.addr.port())
        } else {
            format!("http://{}:{}", self.addr.ip(), self.addr.port())
        }
    }

    pub fn mcp_url(&self) -> String {
        format!("{}/mcp", self.base_url())
    }

    pub fn daemon_token(&self) -> &str {
        self.token_guard.token()
    }

    pub fn daemon_token_path(&self) -> &std::path::Path {
        self.token_guard.path()
    }

    /// Gracefully shut down the HTTP server and await task exit.
    pub async fn shutdown(mut self) -> KbResult<()> {
        self.cancellation_token.cancel();
        if let Some(handle) = self.join_handle.take() {
            handle
                .await
                .map_err(|e| KbError::Internal(format!("HTTP server task panicked: {e}")))??;
        }
        Ok(())
    }
}

impl Drop for RunningHttpServer {
    fn drop(&mut self) {
        self.cancellation_token.cancel();
    }
}

/// Validate loopback binding, persist `.kb/daemon.token` (`0600`), bind TCP listener, and spawn
/// the `axum` + `rmcp 3.13.0` server in the background (ideal for tests and embedded daemons).
pub async fn spawn_http_server(
    engine: Arc<BrainEngine>,
    config: HttpServerConfig,
) -> KbResult<RunningHttpServer> {
    let bind_addr = config.validate_bind_addr()?;
    let token_dir = config
        .daemon_token_dir
        .clone()
        .unwrap_or_else(|| engine.config.kb_dir());
    let token_guard =
        DaemonTokenGuard::create_in_dir(&token_dir, config.daemon_token_override.clone())?;

    let router = build_http_router(engine, &config, token_guard.token_arc())?;
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let ct = config.cancellation_token.clone();
    let shutdown_ct = ct.clone();

    tracing::info!(
        "kb MCP Streamable HTTP (rmcp 3.x) listening on http://{local_addr}/mcp (health: /health, proxy: /daemon/proxy)"
    );

    let join_handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                shutdown_ct.cancelled().await;
            })
            .await
            .map_err(KbError::Io)
    });

    Ok(RunningHttpServer {
        addr: local_addr,
        cancellation_token: ct,
        token_guard,
        join_handle: Some(join_handle),
    })
}

/// Bind strictly to loopback and serve `rmcp 3.13.0` Streamable HTTP (`/mcp`), `/health`, and
/// `/daemon/proxy` until `config.cancellation_token` is cancelled (or process termination).
pub async fn serve_http(engine: Arc<BrainEngine>, config: HttpServerConfig) -> KbResult<()> {
    let mut running = spawn_http_server(engine, config).await?;
    if let Some(handle) = running.join_handle.take() {
        handle
            .await
            .map_err(|e| KbError::Internal(format!("HTTP server task panicked: {e}")))??;
    }
    Ok(())
}
