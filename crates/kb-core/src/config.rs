#[cfg(any(target_os = "macos", all(unix, test)))]
use std::io::Read;
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", all(unix, test)))]
use std::process::{Command, Stdio};
#[cfg(any(target_os = "macos", all(unix, test)))]
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{KbError, KbResult};
use crate::privacy::LocalOnlyPrivacyFence;
use crate::types::CragVerdict;

/// Minimum allowed LanceDB compaction retention window (10 minutes) so concurrent readers
/// never lose active table snapshots during idle optimization.
pub const MIN_LANCE_COMPACTION_RETENTION_SECS: u64 = 600;

/// Default token budget for the deterministic `kb://standards/hot-core` CAG constitution.
pub const DEFAULT_HOT_CORE_MAX_TOKENS: usize = 8_192;

/// Hard upper token cap for `kb://standards/hot-core` (prevents AGENTS.md context bloat).
pub const HARD_CAP_HOT_CORE_MAX_TOKENS: usize = 12_000;

/// Default window (in seconds) used to classify rapid consecutive `kb_search` calls with zero
/// intervening `kb_read`/`kb_outline` opens as re-query reformulations.
pub const DEFAULT_REQUERY_WINDOW_SECS: u64 = 15;

/// Default OpenTelemetry service name emitted on structured spans.
pub const DEFAULT_OTEL_SERVICE_NAME: &str = "second-brain-kb";

/// OpenTelemetry & implicit MCP behavioral telemetry configuration (Phase 2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    /// Optional OTLP HTTP/gRPC collector endpoint (e.g. Langfuse or Arize Phoenix).
    /// When `None` (and `OTEL_EXPORTER_OTLP_ENDPOINT` is unset), OTel export is a zero-overhead no-op.
    pub otlp_endpoint: Option<String>,
    /// OpenTelemetry `service.name` resource attribute (default `"second-brain-kb"`).
    pub service_name: String,
    /// Opt-in recording of normalized redacted query strings in `mcp_trajectories` for gap clustering.
    /// Defaults to `false` (fail-closed privacy: only `query_hash` is persisted unless opted in).
    pub record_redacted_queries: bool,
    /// Window in seconds for detecting rapid `kb_search` re-query reformulation loops (default `15`).
    pub requery_window_secs: u64,
}

/// Alias for [`TelemetryConfig`] when referenced as OTel configuration.
pub type OtelConfig = TelemetryConfig;

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            otlp_endpoint: None,
            service_name: DEFAULT_OTEL_SERVICE_NAME.to_string(),
            record_redacted_queries: false,
            requery_window_secs: DEFAULT_REQUERY_WINDOW_SECS,
        }
    }
}

impl TelemetryConfig {
    /// Resolve the active OTLP endpoint from explicit config first, falling back to the standard
    /// `OTEL_EXPORTER_OTLP_ENDPOINT` environment variable.
    pub fn effective_otlp_endpoint(&self) -> Option<String> {
        if let Some(ref ep) = self.otlp_endpoint {
            let trimmed = ep.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Ok(env_ep) = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT") {
            let trimmed = env_ep.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        None
    }
}

/// Full configuration for the `kb` daemon, retrieval engine, models, and security policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KbConfig {
    pub vault_root: PathBuf,
    pub hot_core_max_tokens: usize,
    pub server: ServerConfig,
    pub embedder: EmbedderConfig,
    pub cloud: CloudConfig,
    pub local_reranker: LocalRerankerConfig,
    pub inference: InferenceConfig,
    pub sidecar: SidecarConfig,
    pub ranking: RankingConfig,
    pub writer: WriterConfig,
    pub policy: PolicyConfig,
    pub storage: StorageConfig,
    pub telemetry: TelemetryConfig,
}

impl Default for KbConfig {
    fn default() -> Self {
        Self {
            vault_root: PathBuf::from("."),
            hot_core_max_tokens: DEFAULT_HOT_CORE_MAX_TOKENS,
            server: ServerConfig::default(),
            embedder: EmbedderConfig::default(),
            cloud: CloudConfig::default(),
            local_reranker: LocalRerankerConfig::default(),
            inference: InferenceConfig::default(),
            sidecar: SidecarConfig::default(),
            ranking: RankingConfig::default(),
            writer: WriterConfig::default(),
            policy: PolicyConfig::default(),
            storage: StorageConfig::default(),
            telemetry: TelemetryConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub allowed_hosts: Vec<String>,
    pub allowed_origins: Vec<String>,
    pub legacy_session_mode: bool,
    pub sse_keep_alive_ms: u64,
    pub wakeup_budget_ms: u64,
    pub resource_ttl_ms: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 3741,
            allowed_hosts: vec!["127.0.0.1".to_string(), "localhost".to_string()],
            allowed_origins: vec![
                "http://127.0.0.1".to_string(),
                "http://localhost".to_string(),
                "app://obsidian.md".to_string(),
            ],
            legacy_session_mode: true,
            sse_keep_alive_ms: 500,
            wakeup_budget_ms: 3000,
            resource_ttl_ms: 5000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbedderConfig {
    pub ollama_base_url: String,
    pub model: String,
    pub keep_alive: String,
    pub mrl_dim_default: usize,
    pub mrl_dim_large_vault: usize,
    pub large_vault_chunk_threshold: usize,
    pub batch_size: usize,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            ollama_base_url: "http://127.0.0.1:11434".to_string(),
            model: "embeddinggemma-2:270m-q8_0-text".to_string(),
            keep_alive: "10m".to_string(),
            mrl_dim_default: 512,
            mrl_dim_large_vault: 256,
            large_vault_chunk_threshold: 100_000,
            batch_size: 16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CloudConfig {
    pub enabled: bool,
    pub api_base_url: String,
    pub api_key_env: String,
    pub api_key_keychain_service: Option<String>,
    pub decision_model: String,
    pub extraction_model: String,
    pub paid_tier_verified: bool,
    pub prepay_balance_confirmed: bool,
    pub soft_cap_usd: f64,
    pub hard_cap_usd: f64,
    pub burst_10m_cap_usd: f64,
    pub request_timeout_ms: u64,
    pub shadow_calibration_rate: f32,
}

impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_base_url: "https://generativelanguage.googleapis.com".to_string(),
            api_key_env: "GEMINI_API_KEY".to_string(),
            api_key_keychain_service: Some("kb-gemini-api-key".to_string()),
            decision_model: "gemini-decision-1".to_string(),
            extraction_model: "gemini-3.1-flash-lite".to_string(),
            paid_tier_verified: false,
            prepay_balance_confirmed: false,
            soft_cap_usd: 8.00,
            hard_cap_usd: 9.50,
            burst_10m_cap_usd: 2.00,
            request_timeout_ms: 900,
            shadow_calibration_rate: 0.05,
        }
    }
}

/// Resolve the cloud API key from fast non-blocking sources only (`api_key_override` -> env `api_key_env`).
///
/// Async callers can check this first on the async task and only offload macOS Keychain lookup
/// (`lookup_macos_keychain_secret`) to a blocking pool thread when needed.
pub fn resolve_cloud_api_key_fast(
    config: &CloudConfig,
    api_key_override: Option<&str>,
) -> Option<String> {
    if let Some(ov) = api_key_override {
        let trimmed = ov.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let env_name = config.api_key_env.trim();
    if !env_name.is_empty()
        && let Ok(val) = std::env::var(env_name)
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// Validate a macOS Keychain service name against flag injection and control characters.
pub fn is_valid_keychain_service_name(service: &str) -> bool {
    let svc = service.trim();
    !svc.is_empty() && !svc.starts_with('-') && !svc.chars().any(|c| c.is_control() || c == '\0')
}

/// Resolve the cloud API key without storing plaintext keys in `kb.toml`.
///
/// Precedence:
/// 1. Explicit in-memory `api_key_override`
/// 2. Environment variable named by `config.api_key_env` (e.g. `GEMINI_API_KEY`)
/// 3. On macOS, if `config.api_key_keychain_service` is configured (non-empty),
///    `/usr/bin/security find-generic-password -s <service> -w`
///
/// Fails safely to `None` if unavailable, locked, timed out, or sandboxed.
///
/// **Async callers:** this function may spawn `/usr/bin/security` and block briefly on macOS
/// Keychain lookup. Async callers should check [`resolve_cloud_api_key_fast`] first and run
/// [`lookup_macos_keychain_secret`] inside `tokio::task::spawn_blocking`.
pub fn resolve_cloud_api_key(
    config: &CloudConfig,
    api_key_override: Option<&str>,
) -> Option<String> {
    resolve_cloud_api_key_with(
        config,
        api_key_override,
        |var_name| std::env::var(var_name).ok(),
        lookup_macos_keychain_secret,
    )
}

fn resolve_cloud_api_key_with<E, K>(
    config: &CloudConfig,
    api_key_override: Option<&str>,
    env_lookup: E,
    keychain_lookup: K,
) -> Option<String>
where
    E: FnOnce(&str) -> Option<String>,
    K: FnOnce(&str) -> Option<String>,
{
    if let Some(ov) = api_key_override {
        let trimmed = ov.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let env_name = config.api_key_env.trim();
    if !env_name.is_empty()
        && let Some(val) = env_lookup(env_name)
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(ref service) = config.api_key_keychain_service {
            let svc = service.trim();
            if !svc.is_empty()
                && let Some(secret) = keychain_lookup(svc)
            {
                let trimmed = secret.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = keychain_lookup;
    }
    None
}

/// Lookup a generic password from the macOS Keychain via `/usr/bin/security`.
///
/// Returns `None` safely if the service is missing, keychain is locked/sandboxed,
/// or the lookup exceeds a short non-blocking timeout.
///
/// **Async callers:** this performs blocking subprocess I/O; check [`resolve_cloud_api_key_fast`]
/// first and invoke this helper inside `tokio::task::spawn_blocking`.
#[cfg(target_os = "macos")]
pub fn lookup_macos_keychain_secret(service: &str) -> Option<String> {
    lookup_macos_keychain_secret_with_bin(
        Path::new("/usr/bin/security"),
        service,
        Duration::from_millis(1000),
    )
}

#[cfg(not(target_os = "macos"))]
pub fn lookup_macos_keychain_secret(_service: &str) -> Option<String> {
    None
}

#[cfg(any(target_os = "macos", all(unix, test)))]
fn lookup_macos_keychain_secret_with_bin(
    security_bin: &Path,
    service: &str,
    timeout: Duration,
) -> Option<String> {
    let svc = service.trim();
    if !is_valid_keychain_service_name(svc) {
        return None;
    }

    let mut child = Command::new(security_bin)
        .args(["find-generic-password", "-s", svc, "-w"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut buf = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = stdout.read_to_string(&mut buf);
                }
                let trimmed = buf.trim();
                return if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LocalRerankerProvider {
    #[default]
    LlamaServerMxbai,
    ZerankOnnx,
    LexicalFallback,
    /// Legacy CC BY-NC 4.0 variant retained temporarily until Wave 2 removes `local_reranker.rs`.
    /// Blocked fail-closed by [`PolicyConfig::validate_model_license`] unless explicit personal
    /// non-commercial opt-in is configured.
    JinaV35,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalRerankerConfig {
    pub provider: LocalRerankerProvider,
    pub llama_server_bin: String,
    pub llama_model_path: Option<PathBuf>,
    pub llama_port: u16,
    pub zerank_worker_bin: Option<PathBuf>,
    pub zerank_model_path: Option<PathBuf>,
    pub idle_timeout_secs: u64,
    pub headless_gate_model: String,
    pub headless_num_ctx: usize,
    pub headless_min_free_mem_pct: f32,
}

impl Default for LocalRerankerConfig {
    fn default() -> Self {
        Self {
            provider: LocalRerankerProvider::LlamaServerMxbai,
            llama_server_bin: "llama-server".to_string(),
            llama_model_path: None,
            llama_port: 18412,
            zerank_worker_bin: None,
            zerank_model_path: None,
            idle_timeout_secs: 105,
            headless_gate_model: "kev:4b-q4_K_M".to_string(),
            headless_num_ctx: 8192,
            headless_min_free_mem_pct: 45.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WriterConfig {
    pub obsidian_socket_path: Option<PathBuf>,
    pub obsidian_cli_bin: PathBuf,
    pub obsidian_rest_url: String,
    pub obsidian_rest_token_env: String,
    pub allow_state_c_fallback: bool,
    pub state_c_quiet_window_ms: u64,
    pub state_c_conflict_watch_ms: u64,
    pub write_loop_ttl_secs: u64,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            obsidian_socket_path: None,
            obsidian_cli_bin: PathBuf::from(
                "/Applications/Obsidian.app/Contents/MacOS/obsidian-cli",
            ),
            obsidian_rest_url: "http://127.0.0.1:27124".to_string(),
            obsidian_rest_token_env: "OBSIDIAN_REST_API_KEY".to_string(),
            allow_state_c_fallback: false,
            state_c_quiet_window_ms: 2500,
            state_c_conflict_watch_ms: 3000,
            write_loop_ttl_secs: 5,
        }
    }
}

/// Active inference execution tier (ADR-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InferenceTier {
    /// Zero-Python pure-Rust default: in-process `fastembed` v7 Candle/Metal (`Qwen3-0.6B`).
    #[default]
    TierALocalCandle,
    /// Optional Apple Silicon MLX sidecar (`Qwen3-4B` / `voyage-4-nano`).
    TierBMlxSidecar,
    /// Opt-in Voyage AI HTTP/2 cloud boost (non-`local_only` docs only).
    TierCVoyageHybrid,
}

/// Tier A: in-process `fastembed` Candle/Metal configuration (pure-Rust baseline).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TierAConfig {
    pub embed_model: String,
    pub rerank_model: String,
    pub onnx_rerank_fallback_model: String,
    pub mrl_dim: usize,
    pub max_length: usize,
    pub batch_size: usize,
    pub idle_eviction_secs: u64,
    pub prefer_metal: bool,
    pub cache_dir: Option<PathBuf>,
}

impl Default for TierAConfig {
    fn default() -> Self {
        Self {
            embed_model: "Qwen/Qwen3-Embedding-0.6B".to_string(),
            rerank_model: "Qwen/Qwen3-Reranker-0.6B".to_string(),
            onnx_rerank_fallback_model: "rozgo/bge-reranker-v2-m3".to_string(),
            mrl_dim: 512,
            max_length: 8192,
            batch_size: 16,
            idle_eviction_secs: 120,
            prefer_metal: true,
            cache_dir: None,
        }
    }
}

/// Tier B: optional Apple Silicon MLX sidecar model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TierBConfig {
    pub enabled: bool,
    pub embed_model: String,
    pub rerank_model: String,
    pub mrl_dim: usize,
    pub local_query_model: Option<String>,
}

impl Default for TierBConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            embed_model: "Qwen/Qwen3-Embedding-4B".to_string(),
            rerank_model: "Qwen/Qwen3-Reranker-4B".to_string(),
            mrl_dim: 512,
            local_query_model: None,
        }
    }
}

/// Voyage cloud embedding partition strategy (ADR-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VoyageProfile {
    /// Profile C1: Cloud `voyage-4-large` docs + local `voyage-4-nano` queries & `local_only` docs
    /// sharing ONE mathematically unified LanceDB vector space (`voyage4_mrl512`).
    #[default]
    UnifiedAsymmetric,
    /// Profile C2: Cloud `voyage-context-3` in isolated `voyage_ctx3_mrl*` table + local Tier A/B
    /// for `local_only` docs in a separate space-partitioned table.
    ContextualIsolated,
}

/// Tier C: opt-in Voyage AI HTTP/2 cloud boost (non-`local_only` chunks only; fail-closed off).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TierCConfig {
    pub enabled: bool,
    pub profile: VoyageProfile,
    pub api_base_url: String,
    pub embed_model: String,
    pub context_embed_model: String,
    pub rerank_model: String,
    pub mrl_dim: usize,
    pub api_key_env: String,
    pub api_key_keychain_service: Option<String>,
    pub request_timeout_ms: u64,
}

impl Default for TierCConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            profile: VoyageProfile::UnifiedAsymmetric,
            api_base_url: "https://api.voyageai.com/v1".to_string(),
            embed_model: "voyage-4-large".to_string(),
            context_embed_model: "voyage-context-3".to_string(),
            rerank_model: "rerank-2.5".to_string(),
            mrl_dim: 512,
            api_key_env: "VOYAGE_API_KEY".to_string(),
            api_key_keychain_service: Some("kb-voyage-api-key".to_string()),
            request_timeout_ms: 4000,
        }
    }
}

/// Resolve Voyage AI API key from fast non-blocking sources (`api_key_override` -> env `api_key_env`).
pub fn resolve_voyage_api_key_fast(
    config: &TierCConfig,
    api_key_override: Option<&str>,
) -> Option<String> {
    resolve_secret_fast(&config.api_key_env, api_key_override)
}

/// Resolve Voyage AI API key from override -> env -> macOS Keychain (never stored plaintext in `kb.toml`).
pub fn resolve_voyage_api_key(
    config: &TierCConfig,
    api_key_override: Option<&str>,
) -> Option<String> {
    resolve_secret_with(
        &config.api_key_env,
        config.api_key_keychain_service.as_deref(),
        api_key_override,
        |var_name| std::env::var(var_name).ok(),
        lookup_macos_keychain_secret,
    )
}

fn resolve_secret_fast(env_var: &str, api_key_override: Option<&str>) -> Option<String> {
    if let Some(ov) = api_key_override {
        let trimmed = ov.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let env_name = env_var.trim();
    if !env_name.is_empty()
        && let Ok(val) = std::env::var(env_name)
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn resolve_secret_with<E, K>(
    env_var: &str,
    keychain_service: Option<&str>,
    api_key_override: Option<&str>,
    env_lookup: E,
    keychain_lookup: K,
) -> Option<String>
where
    E: FnOnce(&str) -> Option<String>,
    K: FnOnce(&str) -> Option<String>,
{
    if let Some(ov) = api_key_override {
        let trimmed = ov.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let env_name = env_var.trim();
    if !env_name.is_empty()
        && let Some(val) = env_lookup(env_name)
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(service) = keychain_service {
            let svc = service.trim();
            if !svc.is_empty()
                && let Some(secret) = keychain_lookup(svc)
            {
                let trimmed = secret.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (keychain_service, keychain_lookup);
    }
    None
}

/// Three-tier commercial-safe inference & embedding-space configuration (ADR-004).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceConfig {
    pub active_tier: InferenceTier,
    /// Optional explicit override for the LanceDB dense vector table partition suffix.
    /// When `None`, derived deterministically from the active model & MRL dimension.
    pub embedding_space_id: Option<String>,
    pub tier_a: TierAConfig,
    pub tier_b: TierBConfig,
    pub tier_c: TierCConfig,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            active_tier: InferenceTier::TierALocalCandle,
            embedding_space_id: None,
            tier_a: TierAConfig::default(),
            tier_b: TierBConfig::default(),
            tier_c: TierCConfig::default(),
        }
    }
}

impl InferenceConfig {
    /// Return the active primary `embedding_space_id` used to select `chunks_vec__<space_id>`.
    pub fn effective_embedding_space_id(&self) -> String {
        if let Some(explicit) = self.embedding_space_id.as_deref() {
            let clean = sanitize_space_id(explicit);
            if !clean.is_empty() {
                return clean;
            }
        }
        match self.active_tier {
            InferenceTier::TierALocalCandle => {
                derive_embedding_space_id(&self.tier_a.embed_model, self.tier_a.mrl_dim)
            }
            InferenceTier::TierBMlxSidecar => {
                derive_embedding_space_id(&self.tier_b.embed_model, self.tier_b.mrl_dim)
            }
            InferenceTier::TierCVoyageHybrid => {
                let model = match self.tier_c.profile {
                    VoyageProfile::UnifiedAsymmetric => &self.tier_c.embed_model,
                    VoyageProfile::ContextualIsolated => &self.tier_c.context_embed_model,
                };
                derive_embedding_space_id(model, self.tier_c.mrl_dim)
            }
        }
    }

    /// Return the `embedding_space_id` used for `local_only` documents (zero cloud egress).
    pub fn local_only_embedding_space_id(&self) -> String {
        if self.active_tier == InferenceTier::TierCVoyageHybrid
            && self.tier_c.profile == VoyageProfile::UnifiedAsymmetric
            && let Some(local_q) = self.tier_b.local_query_model.as_deref()
        {
            return derive_embedding_space_id(local_q, self.tier_c.mrl_dim);
        }
        if self.tier_b.enabled {
            derive_embedding_space_id(&self.tier_b.embed_model, self.tier_b.mrl_dim)
        } else {
            derive_embedding_space_id(&self.tier_a.embed_model, self.tier_a.mrl_dim)
        }
    }
}

/// Deterministically derive a LanceDB-safe `embedding_space_id` from a model identifier and dimension.
///
/// Crucially, all Voyage-4 shared-space models (`voyage-4-large`, `voyage-4`, `voyage-4-lite`,
/// `MongoDB/voyage-4-nano`) map to the **exact same** `voyage4_mrl<dim>` space so asymmetric
/// cloud-index / local-query vectors live in a single unified LanceDB table.
pub fn derive_embedding_space_id(model_id: &str, dim: usize) -> String {
    let norm = model_id
        .trim()
        .to_ascii_lowercase()
        .replace(['_', '/'], "-");
    let effective_dim = dim.max(1);

    if norm.contains("voyage-4") {
        return format!("voyage4_mrl{effective_dim}");
    }
    if norm.contains("voyage-context-3") {
        return format!("voyage_ctx3_mrl{effective_dim}");
    }
    if norm.contains("qwen3-embedding-0.6b") {
        return format!("qwen3_06b_mrl{effective_dim}");
    }
    if norm.contains("qwen3-embedding-4b") {
        return format!("qwen3_4b_mrl{effective_dim}");
    }
    if norm.contains("qwen3-embedding-8b") {
        return format!("qwen3_8b_mrl{effective_dim}");
    }
    if norm.contains("qwen3-vl-embedding") {
        return format!("qwen3_vl_mrl{effective_dim}");
    }

    let basename = model_id
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or(model_id.trim());
    let slug = sanitize_space_id(basename);
    if slug.is_empty() {
        format!("default_d{effective_dim}")
    } else {
        let mut truncated = slug;
        truncated.truncate(48);
        let trimmed = truncated.trim_end_matches('_');
        format!("{trimmed}_d{effective_dim}")
    }
}

/// Validate and format the space-partitioned LanceDB dense vector table name (`chunks_vec__<space>`).
pub fn lance_vec_table_name(embedding_space_id: &str) -> KbResult<String> {
    let id = embedding_space_id.trim();
    if !is_valid_embedding_space_id(id) {
        return Err(KbError::BadRequest(format!(
            "invalid embedding_space_id `{embedding_space_id}`: must match `^[a-z0-9][a-z0-9_]{{0,63}}$`"
        )));
    }
    Ok(format!("chunks_vec__{id}"))
}

/// Check whether an `embedding_space_id` is safe as a LanceDB table suffix.
pub fn is_valid_embedding_space_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn sanitize_space_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_underscore = true;
    for ch in raw.trim().chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_lowercase() || lc.is_ascii_digit() {
            out.push(lc);
            last_underscore = false;
        } else if !last_underscore {
            out.push('_');
            last_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

/// Optional ephemeral `uv`-managed Python sidecar configuration (`.kb/sidecar.sock`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SidecarConfig {
    /// Disabled by default for the pure-Rust baseline; auto-opt-in for PDF/DOCX/web ETL or MLX.
    pub enabled: bool,
    /// Unix Domain Socket path (relative paths resolve against `vault_root`).
    pub socket_path: PathBuf,
    /// Idle reap timeout in seconds before sidecar evicts models and exits cleanly.
    pub idle_timeout_secs: u64,
    /// Executable name or path for `uv`.
    pub uv_path: String,
    /// Optional explicit path to the `sidecar/` Python project directory.
    pub sidecar_dir: Option<PathBuf>,
}

impl Default for SidecarConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            socket_path: PathBuf::from(".kb/sidecar.sock"),
            idle_timeout_secs: 120,
            uv_path: "uv".to_string(),
            sidecar_dir: None,
        }
    }
}

/// Hybrid score fusion mode combining dense ANN and BM25F arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FusionMode {
    /// Distribution-Based Score Fusion (`mean +/- 3*sigma`) — zero-shot day-1 default.
    #[default]
    Dbsf,
    /// Tuned convex combination (`alpha * dense + (1 - alpha) * bm25`).
    Convex,
}

/// Calibrated CRAG (Corrective RAG) score thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CragConfig {
    pub high: f32,
    pub medium: f32,
    pub low: f32,
}

impl Default for CragConfig {
    fn default() -> Self {
        Self {
            high: 0.72,
            medium: 0.45,
            low: 0.25,
        }
    }
}

impl CragConfig {
    /// Classify a calibrated top-1 reranker score into a [`CragVerdict`].
    pub fn classify(&self, top_score: f32) -> CragVerdict {
        if !top_score.is_finite() || top_score < self.low {
            CragVerdict::None
        } else if top_score < self.medium {
            CragVerdict::Low
        } else if top_score < self.high {
            CragVerdict::Medium
        } else {
            CragVerdict::High
        }
    }
}

/// Stage-2 fusion, sparse push-PPR, and CRAG confidence gate parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RankingConfig {
    pub fusion_mode: FusionMode,
    pub convex_alpha: f32,
    pub ppr_alpha: f32,
    pub ppr_epsilon: f32,
    pub ppr_boost_weight: f32,
    pub crag_high: f32,
    pub crag_medium: f32,
    pub crag_low: f32,
}

impl Default for RankingConfig {
    fn default() -> Self {
        Self {
            fusion_mode: FusionMode::Dbsf,
            convex_alpha: 0.6,
            ppr_alpha: 0.15,
            ppr_epsilon: 1e-4,
            ppr_boost_weight: 0.12,
            crag_high: 0.72,
            crag_medium: 0.45,
            crag_low: 0.25,
        }
    }
}

impl RankingConfig {
    pub fn crag_config(&self) -> CragConfig {
        CragConfig {
            high: self.crag_high,
            medium: self.crag_medium,
            low: self.crag_low,
        }
    }

    pub fn classify_crag(&self, top_score: f32) -> CragVerdict {
        self.crag_config().classify(top_score)
    }
}

/// Commercial-safety license mode governing model weights and ETL parsers (ADR-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LicensePolicy {
    /// Fail-closed commercial-safe default: only Apache-2.0 / MIT / paid commercial APIs allowed.
    #[default]
    CommercialSafe,
    /// Personal non-commercial opt-in (must be paired with `vault_profile = "personal_non_commercial"`
    /// AND `allow_non_commercial_models = true` to unlock CC BY-NC / research-only weights).
    PersonalNonCommercial,
}

impl LicensePolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CommercialSafe => "commercial_safe",
            Self::PersonalNonCommercial => "personal_non_commercial",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PolicyConfig {
    pub license_policy: LicensePolicy,
    pub vault_profile: String,
    pub allow_non_commercial_models: bool,
    pub allow_restricted_etl_weights: bool,
    pub allow_agent_trust_elevation: bool,
    #[serde(default)]
    pub mcp_ingest_allowed_roots: Vec<PathBuf>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            license_policy: LicensePolicy::CommercialSafe,
            vault_profile: "commercial".to_string(),
            allow_non_commercial_models: false,
            allow_restricted_etl_weights: false,
            allow_agent_trust_elevation: false,
            mcp_ingest_allowed_roots: Vec::new(),
        }
    }
}

impl PolicyConfig {
    /// Returns true ONLY when all three personal non-commercial opt-in guards are enabled.
    pub fn allows_non_commercial_models(&self) -> bool {
        self.license_policy == LicensePolicy::PersonalNonCommercial
            && self
                .vault_profile
                .eq_ignore_ascii_case("personal_non_commercial")
            && self.allow_non_commercial_models
    }

    /// Fail-closed commercial-safe model license gate (ADR-004).
    ///
    /// Blocks `jina-embeddings-v4`, `jina-reranker-v3`/`v3.5` (CC BY-NC 4.0), `ColQwen2.5` /
    /// `Qwen2.5-VL` (Qwen Research License), and `Marker`/`Surya`/`MinerU` unless explicitly
    /// unlocked in `PolicyConfig`, while permitting Apache-2.0 / MIT / paid commercial models
    /// (`Qwen3-*`, `voyage-4-nano`, `BGE-*`, `ColModernVBERT`, `ColSmol`, `Docling`, `Crawl4AI`,
    /// Voyage/Gemini/Cohere APIs).
    pub fn validate_model_license(&self, model_id: &str) -> KbResult<()> {
        let norm = normalize_license_token(model_id);
        if norm.is_empty() {
            return Ok(());
        }

        if let Some(label) = classify_non_commercial_model(&norm) {
            if !self.allows_non_commercial_models() {
                return Err(KbError::LicenseBlocked {
                    model: format!("{model_id} ({label})"),
                });
            }
            return Ok(());
        }

        if let Some(label) = classify_restricted_etl_engine(&norm) {
            if !self.allow_restricted_etl_weights {
                return Err(KbError::LicenseBlocked {
                    model: format!("{model_id} ({label})"),
                });
            }
            return Ok(());
        }

        Ok(())
    }

    /// Fail-closed ETL parser weight license gate (ADR-004).
    ///
    /// Permits MIT `Docling`, Apache-2.0 `Crawl4AI`, and native Markdown/llms.txt parsers by
    /// default; blocks `Marker`/`Surya` (Modified OpenRAIL-M revenue threshold) and `MinerU`
    /// (tiered commercial terms) unless `allow_restricted_etl_weights = true`.
    pub fn validate_etl_license(&self, engine: &str) -> KbResult<()> {
        let norm = normalize_license_token(engine);
        if norm.is_empty() {
            return Ok(());
        }

        if let Some(label) = classify_restricted_etl_engine(&norm) {
            if !self.allow_restricted_etl_weights {
                return Err(KbError::LicenseBlocked {
                    model: format!("{engine} ({label})"),
                });
            }
            return Ok(());
        }

        if let Some(label) = classify_non_commercial_model(&norm) {
            if !self.allows_non_commercial_models() {
                return Err(KbError::LicenseBlocked {
                    model: format!("{engine} ({label})"),
                });
            }
            return Ok(());
        }

        Ok(())
    }

    /// Validate a host `source_path` passed to MCP `kb_ingest` against
    /// `policy.mcp_ingest_allowed_roots`.
    ///
    /// Fails closed when `mcp_ingest_allowed_roots` is empty (default), when `src_path`
    /// cannot be canonicalized or is not a regular file, or when its canonical target lies
    /// outside all valid (non-filesystem-root) allowlisted directories.
    pub fn validate_mcp_ingest_source_path(&self, src_path: &Path) -> KbResult<PathBuf> {
        if self.mcp_ingest_allowed_roots.is_empty() {
            return Err(KbError::PrivacyBlocked {
                reason: "MCP kb_ingest with host source_path is disabled by default; pass inline `content` or configure `policy.mcp_ingest_allowed_roots` in kb.toml".into(),
            });
        }

        let canon_src = std::fs::canonicalize(src_path).map_err(|_| KbError::InvalidPath {
            path: src_path.display().to_string(),
        })?;
        if !canon_src.is_file() {
            return Err(KbError::InvalidPath {
                path: src_path.display().to_string(),
            });
        }

        for root in &self.mcp_ingest_allowed_roots {
            let Ok(canon_root) = std::fs::canonicalize(root) else {
                continue;
            };
            // Never permit filesystem root `/` to accidentally expose the entire host.
            if canon_root.parent().is_none() {
                continue;
            }
            if canon_src.starts_with(&canon_root) {
                return Ok(canon_src);
            }
        }

        Err(KbError::PrivacyBlocked {
            reason: format!(
                "source_path `{}` is outside configured policy.mcp_ingest_allowed_roots",
                src_path.display()
            ),
        })
    }
}

fn normalize_license_token(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('_', "-")
}

fn classify_non_commercial_model(norm: &str) -> Option<&'static str> {
    // Align with sidecar/kb_sidecar/policy.py: block all Jina CC BY-NC 4.0 weights (`jina-*` / `jinaai/*`).
    if norm.starts_with("jina-")
        || norm.contains("/jina-")
        || norm.contains("jinaai/")
        || norm.contains("jina-embeddings")
        || norm.contains("jina-embedding")
        || norm.contains("jina-reranker")
    {
        return Some("CC BY-NC 4.0");
    }
    if norm.contains("colqwen2.5")
        || norm.contains("colqwen2-5")
        || norm.contains("colqwen25")
        || norm.contains("qwen2.5-vl")
        || norm.contains("qwen2-5-vl")
    {
        return Some("Qwen Research License");
    }
    None
}

fn classify_restricted_etl_engine(norm: &str) -> Option<&'static str> {
    let segments: Vec<&str> = norm
        .split(['/', ':', '-', '.', ' '])
        .filter(|s| !s.is_empty())
        .collect();
    if segments.iter().any(|s| matches!(*s, "marker" | "surya")) {
        return Some("Modified OpenRAIL-M restricted ETL weights");
    }
    if segments.contains(&"mineru") || norm.contains("magic-pdf") {
        return Some("MinerU restricted commercial ETL weights");
    }
    None
}

/// Primary search storage backend selector (ADR-003).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StorageBackend {
    /// Embedded LanceDB search plane + slim SQLite WAL control plane (default).
    #[default]
    Lancedb,
    /// Fallback SQLite `sqlite-vec` + FTS5 backend for <250K-chunk minimal builds.
    SqliteVec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub backend: StorageBackend,
    pub sqlite_read_pool_size: u32,
    pub lance_compaction_retention_secs: u64,
    pub ivf_rq_small_bits: u32,
    pub ivf_rq_large_bits: u32,
    pub ivf_rq_large_threshold: usize,
    pub sqlite_vec_extension_path: Option<PathBuf>,
    pub delta_compaction_threshold: usize,
    pub idle_compaction_secs: u64,
    pub synonymy_cosine_threshold: f32,
    pub enable_git_cochange: bool,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            backend: StorageBackend::Lancedb,
            sqlite_read_pool_size: 6,
            lance_compaction_retention_secs: MIN_LANCE_COMPACTION_RETENTION_SECS,
            ivf_rq_small_bits: 4,
            ivf_rq_large_bits: 1,
            ivf_rq_large_threshold: 500_000,
            sqlite_vec_extension_path: None,
            delta_compaction_threshold: 256,
            idle_compaction_secs: 30,
            synonymy_cosine_threshold: 0.85,
            enable_git_cochange: false,
        }
    }
}

impl StorageConfig {
    /// Safe compaction retention duration clamped to at least 600s (10 minutes).
    pub fn effective_lance_compaction_retention_secs(&self) -> u64 {
        self.lance_compaction_retention_secs
            .max(MIN_LANCE_COMPACTION_RETENTION_SECS)
    }

    /// Select explicit `IvfRqIndexBuilder::num_bits` for the current vector table size.
    pub fn ivf_rq_bits_for_count(&self, chunk_count: usize) -> u32 {
        if chunk_count >= self.ivf_rq_large_threshold {
            self.ivf_rq_large_bits
        } else {
            self.ivf_rq_small_bits
        }
    }
}

/// Summary report returned by `kb_admin(action="verify_policy")` and `kb verify-policy`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyVerificationReport {
    pub passed: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Returns true if an embedder model identifier selects banned raw FP16 precision.
pub fn is_banned_fp16_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("fp16")
        || lower.contains("float16")
        || lower.ends_with(":f16")
        || lower.contains(":f16-")
        || lower.contains("-f16")
        || lower.contains("_f16")
}

impl KbConfig {
    /// Return the effective `kb://standards/hot-core` token budget clamped strictly to
    /// `1..=HARD_CAP_HOT_CORE_MAX_TOKENS` (12,000).
    pub fn effective_hot_core_max_tokens(&self) -> usize {
        if self.hot_core_max_tokens == 0 {
            DEFAULT_HOT_CORE_MAX_TOKENS
        } else {
            self.hot_core_max_tokens.min(HARD_CAP_HOT_CORE_MAX_TOKENS)
        }
    }

    pub fn kb_dir(&self) -> PathBuf {
        self.vault_root.join(".kb")
    }

    pub fn index_db_path(&self) -> PathBuf {
        self.kb_dir().join("index.db")
    }

    pub fn catalog_db_path(&self) -> PathBuf {
        self.kb_dir().join("catalog.db")
    }

    pub fn lance_dir(&self) -> PathBuf {
        self.kb_dir().join("search.lance")
    }

    pub fn daemon_lock_path(&self) -> PathBuf {
        self.kb_dir().join("daemon.lock")
    }

    pub fn sidecar_socket_path(&self) -> PathBuf {
        if self.sidecar.socket_path.is_absolute() {
            self.sidecar.socket_path.clone()
        } else {
            self.vault_root.join(&self.sidecar.socket_path)
        }
    }

    pub fn spend_db_path(&self) -> PathBuf {
        self.kb_dir().join("spend.sqlite")
    }

    pub fn write_wal_db_path(&self) -> PathBuf {
        self.kb_dir().join("write_wal.sqlite")
    }

    pub fn telemetry_db_path(&self) -> PathBuf {
        self.kb_dir().join("telemetry.sqlite")
    }

    pub fn extraction_cache_path(&self) -> PathBuf {
        self.kb_dir().join("extraction_cache.jsonl")
    }

    pub fn tmp_dir(&self) -> PathBuf {
        self.kb_dir().join("tmp")
    }

    pub fn conflicts_dir(&self) -> PathBuf {
        self.kb_dir().join("conflicts")
    }

    pub fn graph_overrides_path(&self) -> PathBuf {
        self.vault_root.join("wiki").join("_graph_overrides.yaml")
    }

    pub fn local_only_ignore_path(&self) -> PathBuf {
        self.kb_dir().join("local_only.ignore")
    }

    pub fn load_or_default(vault_root: &Path) -> KbResult<Self> {
        let cfg_path = vault_root.join("kb.toml");
        let mut cfg = if cfg_path.exists() {
            let raw = std::fs::read_to_string(&cfg_path)?;
            if let Ok(raw_val) = toml::from_str::<toml::Value>(&raw) {
                if let Some(cloud_tbl) = raw_val.get("cloud").and_then(|v| v.as_table())
                    && (cloud_tbl.contains_key("api_key")
                        || cloud_tbl.contains_key("gemini_api_key"))
                {
                    return Err(KbError::BadRequest(
                        "plaintext API keys are forbidden in kb.toml (`cloud.api_key`); use env `GEMINI_API_KEY` or macOS Keychain (`cloud.api_key_keychain_service`)"
                            .to_string(),
                    ));
                }
                if let Some(tier_c_tbl) = raw_val
                    .get("inference")
                    .and_then(|v| v.get("tier_c"))
                    .and_then(|v| v.as_table())
                    && (tier_c_tbl.contains_key("api_key")
                        || tier_c_tbl.contains_key("voyage_api_key"))
                {
                    return Err(KbError::BadRequest(
                        "plaintext API keys are forbidden in kb.toml (`inference.tier_c.api_key`); use env `VOYAGE_API_KEY` or macOS Keychain (`inference.tier_c.api_key_keychain_service`)"
                            .to_string(),
                    ));
                }
            }
            toml::from_str::<KbConfig>(&raw)
                .map_err(|e| KbError::BadRequest(format!("invalid kb.toml: {e}")))?
        } else {
            KbConfig::default()
        };
        cfg.vault_root = vault_root.to_path_buf();
        if let Ok(ext) = std::env::var("KB_SQLITE_VEC_PATH")
            && !ext.trim().is_empty()
        {
            cfg.storage.sqlite_vec_extension_path = Some(PathBuf::from(ext));
        }
        Ok(cfg)
    }

    /// Collect all fail-closed policy & safety violations (non-short-circuiting for full audit reports).
    pub fn collect_policy_violations(&self) -> Vec<KbError> {
        let mut errs = Vec::new();

        // 1. NEVER allow raw FP16 EmbeddingGemma 2 (activation overflow NaN bug)
        if is_banned_fp16_model(&self.embedder.model) {
            errs.push(KbError::Fp16Banned {
                model: self.embedder.model.clone(),
            });
        }

        // 2. Ban kev:4b-mlx-bf16 (12.47 GiB exceeds 16 GB M2 Pro unified memory envelope)
        let head_lower = self.local_reranker.headless_gate_model.to_ascii_lowercase();
        if head_lower.contains("kev:4b-mlx-bf16")
            || (head_lower.contains("kev") && head_lower.contains("bf16"))
        {
            errs.push(KbError::ModelBanned {
                model: self.local_reranker.headless_gate_model.clone(),
            });
        }

        // 3. Fail-closed commercial-safe license gate across legacy and Phase 1 model configs
        if self.local_reranker.provider == LocalRerankerProvider::JinaV35
            && let Err(e) = self.policy.validate_model_license("jina-reranker-v3.5")
        {
            errs.push(e);
        }
        for model_id in [
            self.embedder.model.as_str(),
            self.inference.tier_a.embed_model.as_str(),
            self.inference.tier_a.rerank_model.as_str(),
            self.inference.tier_a.onnx_rerank_fallback_model.as_str(),
            self.inference.tier_b.embed_model.as_str(),
            self.inference.tier_b.rerank_model.as_str(),
            self.inference
                .tier_b
                .local_query_model
                .as_deref()
                .unwrap_or(""),
            self.inference.tier_c.embed_model.as_str(),
            self.inference.tier_c.context_embed_model.as_str(),
            self.inference.tier_c.rerank_model.as_str(),
        ] {
            if let Err(e) = self.policy.validate_model_license(model_id) {
                errs.push(e);
            }
        }

        // 4. Bind strictly to loopback 127.0.0.1 / localhost / ::1
        if self.server.host != "127.0.0.1"
            && self.server.host != "localhost"
            && self.server.host != "::1"
        {
            errs.push(KbError::BadRequest(format!(
                "server.host `{}` must bind to loopback (127.0.0.1)",
                self.server.host
            )));
        }

        // 5. Spend caps ordering sanity
        if self.cloud.soft_cap_usd <= 0.0
            || self.cloud.hard_cap_usd < self.cloud.soft_cap_usd
            || self.cloud.burst_10m_cap_usd <= 0.0
        {
            errs.push(KbError::BadRequest(
                "invalid cloud spend caps: require 0 < soft_cap_usd <= hard_cap_usd and burst_10m_cap_usd > 0"
                    .to_string(),
            ));
        }

        // 6. Validate macOS Keychain service names when configured (reject flag injection / control chars)
        for (field, svc_opt) in [
            (
                "cloud.api_key_keychain_service",
                &self.cloud.api_key_keychain_service,
            ),
            (
                "inference.tier_c.api_key_keychain_service",
                &self.inference.tier_c.api_key_keychain_service,
            ),
        ] {
            if let Some(svc) = svc_opt {
                let trimmed = svc.trim();
                if !trimmed.is_empty() && !is_valid_keychain_service_name(trimmed) {
                    errs.push(KbError::BadRequest(format!(
                        "invalid {field} `{trimmed}`: must not start with `-` or contain control characters"
                    )));
                }
            }
        }

        // 7. Storage safety invariants (ADR-003: compaction retention >= 600s, pool >= 1, valid IVF_RQ bits)
        if self.storage.lance_compaction_retention_secs < MIN_LANCE_COMPACTION_RETENTION_SECS {
            errs.push(KbError::BadRequest(format!(
                "storage.lance_compaction_retention_secs ({}) must be >= {MIN_LANCE_COMPACTION_RETENTION_SECS}s to protect concurrent LanceDB readers",
                self.storage.lance_compaction_retention_secs
            )));
        }
        if self.storage.sqlite_read_pool_size == 0 {
            errs.push(KbError::BadRequest(
                "storage.sqlite_read_pool_size must be >= 1".to_string(),
            ));
        }
        if !(1..=8).contains(&self.storage.ivf_rq_small_bits)
            || !(1..=8).contains(&self.storage.ivf_rq_large_bits)
        {
            errs.push(KbError::BadRequest(
                "storage.ivf_rq_small_bits and ivf_rq_large_bits must be within 1..=8".to_string(),
            ));
        }

        // 8. Ranking & CRAG threshold sanity
        if !(0.0..=1.0).contains(&self.ranking.convex_alpha) {
            errs.push(KbError::BadRequest(
                "ranking.convex_alpha must be within 0.0..=1.0".to_string(),
            ));
        }
        if !(self.ranking.ppr_alpha > 0.0 && self.ranking.ppr_alpha < 1.0)
            || self.ranking.ppr_epsilon <= 0.0
        {
            errs.push(KbError::BadRequest(
                "ranking.ppr_alpha must be in (0.0, 1.0) and ranking.ppr_epsilon > 0.0".to_string(),
            ));
        }
        if !(self.ranking.crag_low <= self.ranking.crag_medium
            && self.ranking.crag_medium <= self.ranking.crag_high)
        {
            errs.push(KbError::BadRequest(
                "ranking CRAG thresholds must satisfy crag_low <= crag_medium <= crag_high"
                    .to_string(),
            ));
        }

        // 9. Explicit embedding_space_id safety (when set)
        if let Some(ref explicit_space) = self.inference.embedding_space_id
            && !is_valid_embedding_space_id(explicit_space.trim())
        {
            errs.push(KbError::BadRequest(format!(
                "invalid inference.embedding_space_id `{explicit_space}`: must match `^[a-z0-9][a-z0-9_]{{0,63}}$`"
            )));
        }

        // 10. Phase 2 hot-core CAG cap & telemetry / OTel safety invariants
        if self.hot_core_max_tokens == 0 || self.hot_core_max_tokens > HARD_CAP_HOT_CORE_MAX_TOKENS
        {
            errs.push(KbError::BadRequest(format!(
                "hot_core_max_tokens ({}) must be within 1..={HARD_CAP_HOT_CORE_MAX_TOKENS}",
                self.hot_core_max_tokens
            )));
        }
        if self.telemetry.service_name.trim().is_empty() {
            errs.push(KbError::BadRequest(
                "telemetry.service_name must not be empty".to_string(),
            ));
        }
        if self.telemetry.requery_window_secs == 0 {
            errs.push(KbError::BadRequest(
                "telemetry.requery_window_secs must be >= 1".to_string(),
            ));
        }
        if let Some(ref ep) = self.telemetry.otlp_endpoint {
            let trimmed = ep.trim();
            if !trimmed.is_empty()
                && !trimmed.starts_with("http://")
                && !trimmed.starts_with("https://")
            {
                errs.push(KbError::BadRequest(format!(
                    "telemetry.otlp_endpoint `{trimmed}` must start with `http://` or `https://`"
                )));
            }
        }

        errs
    }

    /// Fail-closed policy & safety validator enforced at startup and via `verify_policy`.
    pub fn validate_policy(&self) -> KbResult<()> {
        if let Some(first) = self.collect_policy_violations().into_iter().next() {
            return Err(first);
        }
        Ok(())
    }

    pub fn verify_policy_report(&self) -> PolicyVerificationReport {
        let errors: Vec<String> = self
            .collect_policy_violations()
            .into_iter()
            .map(|e| e.to_string())
            .collect();
        let mut warnings = Vec::new();

        if self.policy.allow_agent_trust_elevation {
            warnings.push(
                "policy.allow_agent_trust_elevation is true; MCP agents can elevate trust tiers (not recommended)".to_string(),
            );
        }

        if self.cloud.enabled {
            if !self.cloud.paid_tier_verified {
                warnings.push(
                    "cloud.paid_tier_verified is false: outbound cloud calls are fail-closed blocked (`cloud_unverified_paid_tier`) until you confirm in Google AI Studio that your project is Paid Tier 1 (NOT Free Tier or Free Trial, where inputs train Google models)"
                        .to_string(),
                );
            }
            if resolve_cloud_api_key(&self.cloud, None).is_none() {
                warnings.push(format!(
                    "cloud enabled but no API key found in env `{}` or macOS Keychain ({:?}); queries will failover locally",
                    self.cloud.api_key_env, self.cloud.api_key_keychain_service
                ));
            }
            if !self.cloud.prepay_balance_confirmed {
                warnings.push(
                    "cloud.prepay_balance_confirmed is false: ensure Prepay cash balance > $0 so Google AI Pro $10/mo credits do not pause with HTTP 402"
                        .to_string(),
                );
            }
        }

        let fence =
            LocalOnlyPrivacyFence::load_for_vault(&self.vault_root, &self.local_only_ignore_path());
        for inv in fence.invalid_patterns() {
            warnings.push(format!(
                "local_only.ignore fail-closed active (all cloud egress blocked): {inv}"
            ));
        }

        for root in &self.policy.mcp_ingest_allowed_roots {
            if let Ok(canon_root) = std::fs::canonicalize(root)
                && canon_root.parent().is_none()
            {
                warnings.push(format!(
                    "policy.mcp_ingest_allowed_roots contains filesystem root `{}` (ignored for safety)",
                    root.display()
                ));
            }
        }

        if self.writer.allow_state_c_fallback {
            warnings.push(
                "writer.allow_state_c_fallback is enabled (quiet-window fallback when Obsidian bridge disabled)".to_string(),
            );
        }

        PolicyVerificationReport {
            passed: errors.is_empty(),
            errors,
            warnings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_fp16_embedder() {
        let mut cfg = KbConfig::default();
        cfg.embedder.model = "embeddinggemma-2:270m-fp16".into();
        let err = cfg.validate_policy().unwrap_err();
        assert_eq!(err.code(), "POLICY_FP16_BANNED");
    }

    #[test]
    fn rejects_kev_mlx_bf16() {
        let mut cfg = KbConfig::default();
        cfg.local_reranker.headless_gate_model = "kev:4b-mlx-bf16".into();
        let err = cfg.validate_policy().unwrap_err();
        assert_eq!(err.code(), "POLICY_MODEL_BANNED");
    }

    #[test]
    fn blocks_jina_v35_unless_all_non_commercial_guards_set() {
        let mut cfg = KbConfig::default();
        cfg.local_reranker.provider = LocalRerankerProvider::JinaV35;
        assert_eq!(
            cfg.validate_policy().unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );

        // Partial opt-in #1: only vault_profile set -> still blocked
        cfg.policy.vault_profile = "personal_non_commercial".into();
        assert_eq!(
            cfg.validate_policy().unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );

        // Partial opt-in #2: vault_profile + allow_non_commercial_models, but license_policy is still CommercialSafe -> still blocked!
        cfg.policy.allow_non_commercial_models = true;
        assert_eq!(
            cfg.validate_policy().unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );

        // Full opt-in: all three guards set -> allowed
        cfg.policy.license_policy = LicensePolicy::PersonalNonCommercial;
        assert!(cfg.validate_policy().is_ok());
    }

    #[test]
    fn rejects_non_loopback_host() {
        let mut cfg = KbConfig::default();
        cfg.server.host = "0.0.0.0".into();
        assert!(cfg.validate_policy().is_err());
    }

    #[test]
    fn policy_report_collects_all_violations_and_float16_variants() {
        let mut cfg = KbConfig::default();
        cfg.embedder.model = "embeddinggemma-2:270m_f16".into();
        cfg.server.host = "0.0.0.0".into();
        cfg.local_reranker.headless_gate_model = "kev:4b-mlx-bf16".into();
        let report = cfg.verify_policy_report();
        assert!(!report.passed);
        assert_eq!(report.errors.len(), 3);
        assert!(is_banned_fp16_model("embeddinggemma-2:float16"));
    }

    #[test]
    fn cloud_config_defaults_fail_closed_off_and_uses_keychain_service_name() {
        let cfg = CloudConfig::default();
        assert!(!cfg.enabled, "cloud MUST be disabled by default");
        assert!(
            !cfg.paid_tier_verified,
            "paid_tier_verified MUST be false by default"
        );
        assert_eq!(
            cfg.api_key_keychain_service.as_deref(),
            Some("kb-gemini-api-key")
        );
        let toml_str = toml::to_string_pretty(&cfg).unwrap();
        assert!(toml_str.contains("enabled = false"));
        assert!(toml_str.contains("api_key_keychain_service = \"kb-gemini-api-key\""));
        assert!(!toml_str.contains("\napi_key ="));
    }

    #[test]
    fn api_key_resolver_precedence_override_env_keychain_and_safe_failure() {
        let mut cfg = CloudConfig {
            api_key_env: "KB_TEST_KEY".into(),
            api_key_keychain_service: Some("kb-gemini-api-key".into()),
            ..Default::default()
        };

        // 1. Override wins over env and keychain
        let k1 = resolve_cloud_api_key_with(
            &cfg,
            Some("  override-key  "),
            |_| Some("env-key".into()),
            |_| Some("keychain-key".into()),
        );
        assert_eq!(k1.as_deref(), Some("override-key"));

        // 2. Env wins over keychain when override is None or whitespace
        let k2 = resolve_cloud_api_key_with(
            &cfg,
            Some("   "),
            |name| {
                assert_eq!(name, "KB_TEST_KEY");
                Some(" env-key \n".into())
            },
            |_| panic!("keychain should not be queried when env var is set"),
        );
        assert_eq!(k2.as_deref(), Some("env-key"));

        // 3. Keychain used on macOS when env is unset/empty
        let k3 = resolve_cloud_api_key_with(
            &cfg,
            None,
            |_| Some("  ".into()),
            |svc| {
                assert_eq!(svc, "kb-gemini-api-key");
                Some("keychain-secret\n".into())
            },
        );
        #[cfg(target_os = "macos")]
        assert_eq!(k3.as_deref(), Some("keychain-secret"));
        #[cfg(not(target_os = "macos"))]
        assert_eq!(k3, None);

        // 4. Empty string or None disables keychain lookup
        cfg.api_key_keychain_service = Some("".into());
        let k4 = resolve_cloud_api_key_with(
            &cfg,
            None,
            |_| None,
            |_| panic!("empty keychain service should not be queried"),
        );
        assert_eq!(k4, None);

        cfg.api_key_keychain_service = None;
        let k5 = resolve_cloud_api_key_with(
            &cfg,
            None,
            |_| None,
            |_| panic!("None keychain service should not be queried"),
        );
        assert_eq!(k5, None);

        // 5. Real /usr/bin/security probe for nonexistent service fails safely to None
        assert_eq!(
            lookup_macos_keychain_secret("kb-nonexistent-unit-test-service-9f8e7d6c"),
            None
        );
        // Reject flag injection / control characters
        assert_eq!(lookup_macos_keychain_secret("-a"), None);
        assert_eq!(lookup_macos_keychain_secret("bad\nservice"), None);
    }

    #[cfg(unix)]
    #[test]
    fn keychain_bin_helper_handles_success_failure_and_timeout_cleanly() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();

        let ok_script = dir.path().join("ok_security.sh");
        // Verify exact macOS `/usr/bin/security` CLI contract: `find-generic-password -s <service> -w`
        std::fs::write(
            &ok_script,
            "#!/bin/sh\nif [ \"$1\" = \"find-generic-password\" ] && [ \"$2\" = \"-s\" ] && [ \"$3\" = \"kb-gemini-api-key\" ] && [ \"$4\" = \"-w\" ] && [ \"$#\" -eq 4 ]; then\n  printf 'secret-from-keychain\\n'\n  exit 0\nfi\nexit 99\n",
        )
        .unwrap();
        std::fs::set_permissions(&ok_script, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            lookup_macos_keychain_secret_with_bin(
                &ok_script,
                "kb-gemini-api-key",
                Duration::from_millis(500),
            )
            .as_deref(),
            Some("secret-from-keychain")
        );

        let empty_script = dir.path().join("empty_security.sh");
        std::fs::write(&empty_script, "#!/bin/sh\nprintf '   \\n'\n").unwrap();
        std::fs::set_permissions(&empty_script, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            lookup_macos_keychain_secret_with_bin(
                &empty_script,
                "kb-gemini-api-key",
                Duration::from_millis(500),
            ),
            None
        );

        let err_script = dir.path().join("err_security.sh");
        std::fs::write(&err_script, "#!/bin/sh\nexit 44\n").unwrap();
        std::fs::set_permissions(&err_script, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            lookup_macos_keychain_secret_with_bin(
                &err_script,
                "kb-gemini-api-key",
                Duration::from_millis(500),
            ),
            None
        );

        let slow_script = dir.path().join("slow_security.sh");
        std::fs::write(&slow_script, "#!/bin/sh\nsleep 5\n").unwrap();
        std::fs::set_permissions(&slow_script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let start = Instant::now();
        assert_eq!(
            lookup_macos_keychain_secret_with_bin(
                &slow_script,
                "kb-gemini-api-key",
                Duration::from_millis(60),
            ),
            None
        );
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn verify_policy_report_warns_on_unverified_paid_tier_and_invalid_ignore_file() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join(".kb")).unwrap();
        std::fs::write(dir.path().join(".kb/local_only.ignore"), "[bad-glob\n").unwrap();

        let mut cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.cloud.enabled = true;
        cfg.cloud.paid_tier_verified = false;
        cfg.cloud.api_key_env = "KB_TEST_UNSET_VERIFY_KEY_999".into();
        cfg.cloud.api_key_keychain_service = None;

        let report = cfg.verify_policy_report();
        assert!(report.passed);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("cloud_unverified_paid_tier"))
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("local_only.ignore fail-closed active"))
        );
    }

    #[test]
    fn rejects_plaintext_api_key_in_kb_toml_and_malformed_keychain_service() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("kb.toml"),
            "[cloud]\nenabled = true\npaid_tier_verified = true\napi_key = \"AIzaSyFakePlaintextKey\"\n",
        )
        .unwrap();

        let err = KbConfig::load_or_default(dir.path()).unwrap_err();
        assert_eq!(err.code(), "BAD_REQUEST");
        assert!(err.to_string().contains("plaintext API keys are forbidden"));

        // Direct CloudConfig TOML deserialization also rejects unknown fields (e.g. typos / api_key)
        assert!(toml::from_str::<CloudConfig>("api_key = \"secret\"").is_err());
        assert!(toml::from_str::<CloudConfig>("paid_tier_verfied = true").is_err());

        // Malformed keychain service name fails policy validation
        let mut cfg = KbConfig::default();
        cfg.cloud.api_key_keychain_service = Some("-s".into());
        assert!(cfg.validate_policy().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn mcp_ingest_source_path_allowlist_fails_closed_by_default_and_enforces_canonical_roots() {
        use std::os::unix::fs::symlink;

        let allowed_dir = tempfile::TempDir::new().unwrap();
        let outside_dir = tempfile::TempDir::new().unwrap();
        let allowed_file = allowed_dir.path().join("paper.md");
        let outside_file = outside_dir.path().join("secret.md");
        std::fs::write(&allowed_file, "# Paper").unwrap();
        std::fs::write(&outside_file, "# Secret").unwrap();

        let escape_link = allowed_dir.path().join("escape.md");
        symlink(&outside_file, &escape_link).unwrap();
        let dangling_link = allowed_dir.path().join("dangling.md");
        symlink(outside_dir.path().join("missing.md"), &dangling_link).unwrap();

        // 1. Default policy fails closed (disabled by default)
        let default_policy = PolicyConfig::default();
        assert!(default_policy.mcp_ingest_allowed_roots.is_empty());
        let err = default_policy
            .validate_mcp_ingest_source_path(&allowed_file)
            .unwrap_err();
        assert_eq!(err.code(), "POLICY_PRIVACY_BLOCKED");

        // 2. Allowlisted root permits files inside it and returns canonical path
        let policy = PolicyConfig {
            mcp_ingest_allowed_roots: vec![
                allowed_dir.path().join("nonexistent-root"),
                allowed_dir.path().to_path_buf(),
            ],
            ..Default::default()
        };
        let canon_expected = std::fs::canonicalize(&allowed_file).unwrap();
        assert_eq!(
            policy
                .validate_mcp_ingest_source_path(&allowed_file)
                .unwrap(),
            canon_expected
        );

        // 3. Rejects files outside allowlist and symlinks escaping allowlist
        assert_eq!(
            policy
                .validate_mcp_ingest_source_path(&outside_file)
                .unwrap_err()
                .code(),
            "POLICY_PRIVACY_BLOCKED"
        );
        assert_eq!(
            policy
                .validate_mcp_ingest_source_path(&escape_link)
                .unwrap_err()
                .code(),
            "POLICY_PRIVACY_BLOCKED"
        );

        // 4. Rejects dangling symlinks, missing files, and directories
        assert!(
            policy
                .validate_mcp_ingest_source_path(&dangling_link)
                .is_err()
        );
        assert!(
            policy
                .validate_mcp_ingest_source_path(&allowed_dir.path().join("missing.md"))
                .is_err()
        );
        assert!(
            policy
                .validate_mcp_ingest_source_path(allowed_dir.path())
                .is_err()
        );

        // 5. Rejects filesystem root `/` as an allowlist root AND warns in verify_policy_report
        let mut cfg = KbConfig {
            vault_root: allowed_dir.path().to_path_buf(),
            ..Default::default()
        };
        cfg.policy.mcp_ingest_allowed_roots = vec![PathBuf::from("/")];
        assert_eq!(
            cfg.policy
                .validate_mcp_ingest_source_path(&allowed_file)
                .unwrap_err()
                .code(),
            "POLICY_PRIVACY_BLOCKED"
        );
        let report = cfg.verify_policy_report();
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("mcp_ingest_allowed_roots") && w.contains('/')),
            "expected warning about filesystem root in mcp_ingest_allowed_roots, got: {:?}",
            report.warnings
        );

        // 6. Verify root crate exports for fast API key & keychain service validator
        assert!(crate::is_valid_keychain_service_name("kb-gemini-api-key"));
        assert!(!crate::is_valid_keychain_service_name("-bad"));
        assert_eq!(
            crate::resolve_cloud_api_key_fast(&CloudConfig::default(), Some("  fast-key ")),
            Some("fast-key".to_string())
        );
    }

    #[test]
    fn storage_config_git_cochange_defaults_false_and_supports_opt_in() {
        let def = StorageConfig::default();
        assert!(!def.enable_git_cochange);

        let parsed_default: KbConfig = toml::from_str("[storage]\n").unwrap();
        assert!(!parsed_default.storage.enable_git_cochange);

        let parsed_enabled: KbConfig =
            toml::from_str("[storage]\nenable_git_cochange = true\n").unwrap();
        assert!(parsed_enabled.storage.enable_git_cochange);
    }

    #[test]
    fn policy_license_gate_blocks_non_commercial_and_restricted_etl_fail_closed() {
        let policy = PolicyConfig::default();
        assert_eq!(policy.license_policy, LicensePolicy::CommercialSafe);
        assert!(!policy.allow_non_commercial_models);
        assert!(!policy.allow_restricted_etl_weights);

        // Commercial-safe models & ETL MUST pass by default
        for allowed_model in [
            "Qwen/Qwen3-Embedding-0.6B",
            "Qwen/Qwen3-Reranker-0.6B",
            "Qwen/Qwen3-Embedding-4B",
            "Qwen/Qwen3-Reranker-4B",
            "Qwen/Qwen3-Embedding-8B",
            "Qwen/Qwen3-VL-Embedding-2B",
            "MongoDB/voyage-4-nano",
            "voyage-4-large",
            "voyage-context-3",
            "rerank-2.5",
            "BAAI/bge-m3",
            "rozgo/bge-reranker-v2-m3",
            "ColModernVBERT",
            "vidore/colSmol-256M",
            "docling",
            "crawl4ai",
            "gemini-3.1-flash-lite",
        ] {
            assert!(
                policy.validate_model_license(allowed_model).is_ok(),
                "commercial-safe model `{allowed_model}` should be allowed"
            );
        }

        for allowed_etl in ["docling", "crawl4ai", "pulldown-cmark", "llms_txt"] {
            assert!(
                policy.validate_etl_license(allowed_etl).is_ok(),
                "commercial-safe ETL `{allowed_etl}` should be allowed"
            );
        }

        // Non-commercial models MUST fail closed by default
        for blocked_model in [
            "jinaai/jina-embeddings-v4",
            "jina-embeddings-v4",
            "jinaai/jina-embeddings-v3",
            "jinaai/jina-reranker-v2-base-multilingual",
            "jinaai/jina-reranker-v3",
            "jina-reranker-v3.5",
            "vidore/colqwen2.5-v0.2",
            "ColQwen2.5",
            "Qwen/Qwen2.5-VL-3B-Instruct",
        ] {
            let err = policy.validate_model_license(blocked_model).unwrap_err();
            assert_eq!(
                err.code(),
                "POLICY_LICENSE_BLOCKED",
                "expected `{blocked_model}` to be license-blocked"
            );
        }

        // Restricted ETL weights MUST fail closed by default
        for blocked_etl in [
            "Marker",
            "marker-pdf",
            "Surya",
            "surya-ocr",
            "MinerU",
            "magic-pdf",
        ] {
            assert_eq!(
                policy.validate_etl_license(blocked_etl).unwrap_err().code(),
                "POLICY_LICENSE_BLOCKED",
                "expected `{blocked_etl}` ETL to be license-blocked"
            );
            assert_eq!(
                policy
                    .validate_model_license(blocked_etl)
                    .unwrap_err()
                    .code(),
                "POLICY_LICENSE_BLOCKED",
                "expected `{blocked_etl}` model check to be license-blocked"
            );
        }

        // Explicitly unlocking restricted ETL permits Marker/Surya/MinerU without unlocking CC-BY-NC models
        let etl_unlocked = PolicyConfig {
            allow_restricted_etl_weights: true,
            ..Default::default()
        };
        assert!(etl_unlocked.validate_etl_license("marker").is_ok());
        assert!(etl_unlocked.validate_etl_license("surya").is_ok());
        assert!(etl_unlocked.validate_etl_license("mineru").is_ok());
        assert!(
            etl_unlocked
                .validate_model_license("jina-embeddings-v4")
                .is_err()
        );

        // Explicitly unlocking personal non-commercial permits Jina v3/v4 and ColQwen2.5
        let mut nc_unlocked = PolicyConfig {
            license_policy: LicensePolicy::PersonalNonCommercial,
            vault_profile: "personal_non_commercial".into(),
            allow_non_commercial_models: true,
            ..Default::default()
        };
        assert!(
            nc_unlocked
                .validate_model_license("jina-embeddings-v4")
                .is_ok()
        );
        assert!(
            nc_unlocked
                .validate_model_license("jina-reranker-v3.5")
                .is_ok()
        );
        assert!(nc_unlocked.validate_model_license("ColQwen2.5").is_ok());
        assert!(nc_unlocked.validate_etl_license("mineru").is_err());
        nc_unlocked.allow_restricted_etl_weights = true;
        assert!(nc_unlocked.validate_etl_license("mineru").is_ok());
    }

    #[test]
    fn phase1_config_defaults_and_legacy_toml_backwards_compatibility() {
        // Legacy v1 TOML without inference/sidecar/ranking or new storage fields parses cleanly
        let legacy_toml = r#"
[server]
host = "127.0.0.1"
port = 3741

[policy]
license_policy = "commercial_safe"
vault_profile = "commercial"
allow_non_commercial_models = false

[storage]
idle_compaction_secs = 45
"#;
        let cfg: KbConfig = toml::from_str(legacy_toml).unwrap();
        assert!(cfg.validate_policy().is_ok());
        assert_eq!(cfg.storage.backend, StorageBackend::Lancedb);
        assert_eq!(cfg.storage.sqlite_read_pool_size, 6);
        assert_eq!(cfg.storage.lance_compaction_retention_secs, 600);
        assert_eq!(cfg.storage.ivf_rq_small_bits, 4);
        assert_eq!(cfg.storage.ivf_rq_large_bits, 1);
        assert_eq!(cfg.storage.ivf_rq_large_threshold, 500_000);
        assert_eq!(cfg.storage.ivf_rq_bits_for_count(100_000), 4);
        assert_eq!(cfg.storage.ivf_rq_bits_for_count(500_000), 1);
        assert_eq!(cfg.storage.idle_compaction_secs, 45);

        assert_eq!(cfg.inference.active_tier, InferenceTier::TierALocalCandle);
        assert_eq!(
            cfg.inference.tier_a.embed_model,
            "Qwen/Qwen3-Embedding-0.6B"
        );
        assert_eq!(
            cfg.inference.tier_a.rerank_model,
            "Qwen/Qwen3-Reranker-0.6B"
        );
        assert_eq!(cfg.inference.tier_a.idle_eviction_secs, 120);
        assert!(!cfg.inference.tier_c.enabled);
        assert_eq!(
            cfg.inference.tier_c.api_base_url,
            "https://api.voyageai.com/v1"
        );
        assert_eq!(cfg.inference.tier_c.embed_model, "voyage-4-large");
        assert_eq!(cfg.inference.tier_c.context_embed_model, "voyage-context-3");
        assert_eq!(cfg.inference.tier_c.rerank_model, "rerank-2.5");
        assert_eq!(cfg.inference.tier_c.api_key_env, "VOYAGE_API_KEY");

        assert!(!cfg.sidecar.enabled);
        assert_eq!(cfg.sidecar.socket_path, PathBuf::from(".kb/sidecar.sock"));
        assert_eq!(cfg.sidecar.idle_timeout_secs, 120);
        assert_eq!(cfg.sidecar.uv_path, "uv");
        assert!(cfg.sidecar.sidecar_dir.is_none());

        assert_eq!(cfg.ranking.fusion_mode, FusionMode::Dbsf);
        assert!((cfg.ranking.convex_alpha - 0.6).abs() < 1e-6);
        assert!((cfg.ranking.ppr_alpha - 0.15).abs() < 1e-6);
        assert!((cfg.ranking.ppr_epsilon - 1e-4).abs() < 1e-8);
        assert!((cfg.ranking.ppr_boost_weight - 0.12).abs() < 1e-6);
        assert!((cfg.ranking.crag_high - 0.72).abs() < 1e-6);
        assert!((cfg.ranking.crag_medium - 0.45).abs() < 1e-6);
        assert!((cfg.ranking.crag_low - 0.25).abs() < 1e-6);
    }

    #[test]
    fn enforces_compaction_retention_min_600s_and_voyage_key_hygiene() {
        let mut cfg = KbConfig::default();
        cfg.storage.lance_compaction_retention_secs = 0;
        assert!(cfg.validate_policy().is_err());
        assert_eq!(cfg.storage.effective_lance_compaction_retention_secs(), 600);

        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("kb.toml"),
            "[inference.tier_c]\nenabled = true\napi_key = \"pa-secret-plaintext\"\n",
        )
        .unwrap();
        let err = KbConfig::load_or_default(dir.path()).unwrap_err();
        assert_eq!(err.code(), "BAD_REQUEST");
        assert!(err.to_string().contains("plaintext API keys are forbidden"));

        // Direct TierCConfig deserialization rejects unknown keys too
        assert!(toml::from_str::<TierCConfig>("api_key = \"secret\"").is_err());
    }

    #[test]
    fn embedding_space_id_unifies_voyage4_and_isolates_context3_and_qwen3() {
        let s_large = derive_embedding_space_id("voyage-4-large", 512);
        let s_nano = derive_embedding_space_id("MongoDB/voyage-4-nano", 512);
        assert_eq!(s_large, "voyage4_mrl512");
        assert_eq!(s_large, s_nano);
        assert_eq!(
            lance_vec_table_name(&s_large).unwrap(),
            "chunks_vec__voyage4_mrl512"
        );

        let s_ctx3 = derive_embedding_space_id("voyage-context-3", 512);
        assert_eq!(s_ctx3, "voyage_ctx3_mrl512");
        assert_ne!(s_ctx3, s_large);

        let s_qwen06 = derive_embedding_space_id("Qwen/Qwen3-Embedding-0.6B", 512);
        assert_eq!(s_qwen06, "qwen3_06b_mrl512");
        assert_eq!(
            lance_vec_table_name(&s_qwen06).unwrap(),
            "chunks_vec__qwen3_06b_mrl512"
        );

        // Reject unsafe table suffixes
        assert!(lance_vec_table_name("../escape").is_err());
        assert!(lance_vec_table_name("bad-hyphen").is_err());
        assert!(lance_vec_table_name("").is_err());
    }

    #[test]
    fn crag_classification_boundaries_match_blueprint() {
        let ranking = RankingConfig::default();
        assert_eq!(ranking.classify_crag(0.95), CragVerdict::High);
        assert_eq!(ranking.classify_crag(0.72), CragVerdict::High);
        assert_eq!(ranking.classify_crag(0.719), CragVerdict::Medium);
        assert_eq!(ranking.classify_crag(0.45), CragVerdict::Medium);
        assert_eq!(ranking.classify_crag(0.449), CragVerdict::Low);
        assert_eq!(ranking.classify_crag(0.25), CragVerdict::Low);
        assert_eq!(ranking.classify_crag(0.249), CragVerdict::None);
        assert_eq!(ranking.classify_crag(f32::NAN), CragVerdict::None);
    }

    #[test]
    fn phase2_hot_core_and_telemetry_config_defaults_and_hard_cap_validation() {
        let cfg = KbConfig::default();
        assert_eq!(cfg.hot_core_max_tokens, 8_192);
        assert_eq!(cfg.effective_hot_core_max_tokens(), 8_192);
        assert_eq!(cfg.telemetry.otlp_endpoint, None);
        assert_eq!(cfg.telemetry.service_name, "second-brain-kb");
        assert!(!cfg.telemetry.record_redacted_queries);
        assert_eq!(cfg.telemetry.requery_window_secs, 15);
        assert!(cfg.validate_policy().is_ok());

        // Type alias compatibility
        let otel_cfg: OtelConfig = cfg.telemetry.clone();
        assert_eq!(otel_cfg.service_name, "second-brain-kb");

        // Hard cap 12,000 enforcement
        let over = KbConfig {
            hot_core_max_tokens: 12_001,
            ..Default::default()
        };
        assert!(over.validate_policy().is_err());
        assert_eq!(over.effective_hot_core_max_tokens(), 12_000);

        let zero = KbConfig {
            hot_core_max_tokens: 0,
            ..Default::default()
        };
        assert!(zero.validate_policy().is_err());
        assert_eq!(zero.effective_hot_core_max_tokens(), 8_192);

        // OTLP endpoint scheme validation
        let mut bad_otel = KbConfig::default();
        bad_otel.telemetry.otlp_endpoint = Some("ftp://collector:4318".into());
        assert!(bad_otel.validate_policy().is_err());

        let mut good_otel = KbConfig::default();
        good_otel.telemetry.otlp_endpoint = Some("http://127.0.0.1:4318/v1/traces".into());
        assert!(good_otel.validate_policy().is_ok());
        assert_eq!(
            good_otel.telemetry.effective_otlp_endpoint().as_deref(),
            Some("http://127.0.0.1:4318/v1/traces")
        );

        // TOML roundtrip
        let toml_raw = toml::to_string_pretty(&good_otel).unwrap();
        let parsed: KbConfig = toml::from_str(&toml_raw).unwrap();
        assert_eq!(parsed.hot_core_max_tokens, 8_192);
        assert_eq!(parsed.telemetry, good_otel.telemetry);
    }
}
