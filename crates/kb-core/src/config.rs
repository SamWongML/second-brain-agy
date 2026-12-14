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

/// Full configuration for the `kb` daemon, retrieval engine, models, and security policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KbConfig {
    pub vault_root: PathBuf,
    pub server: ServerConfig,
    pub embedder: EmbedderConfig,
    pub cloud: CloudConfig,
    pub local_reranker: LocalRerankerConfig,
    pub writer: WriterConfig,
    pub policy: PolicyConfig,
    pub storage: StorageConfig,
}

impl Default for KbConfig {
    fn default() -> Self {
        Self {
            vault_root: PathBuf::from("."),
            server: ServerConfig::default(),
            embedder: EmbedderConfig::default(),
            cloud: CloudConfig::default(),
            local_reranker: LocalRerankerConfig::default(),
            writer: WriterConfig::default(),
            policy: PolicyConfig::default(),
            storage: StorageConfig::default(),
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PolicyConfig {
    pub license_policy: String,
    pub vault_profile: String,
    pub allow_non_commercial_models: bool,
    pub allow_agent_trust_elevation: bool,
    #[serde(default)]
    pub mcp_ingest_allowed_roots: Vec<PathBuf>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            license_policy: "commercial_safe".to_string(),
            vault_profile: "commercial".to_string(),
            allow_non_commercial_models: false,
            allow_agent_trust_elevation: false,
            mcp_ingest_allowed_roots: Vec::new(),
        }
    }
}

impl PolicyConfig {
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub sqlite_vec_extension_path: Option<PathBuf>,
    pub delta_compaction_threshold: usize,
    pub idle_compaction_secs: u64,
    pub synonymy_cosine_threshold: f32,
    pub enable_git_cochange: bool,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            sqlite_vec_extension_path: None,
            delta_compaction_threshold: 256,
            idle_compaction_secs: 30,
            synonymy_cosine_threshold: 0.85,
            enable_git_cochange: false,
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
    pub fn kb_dir(&self) -> PathBuf {
        self.vault_root.join(".kb")
    }

    pub fn index_db_path(&self) -> PathBuf {
        self.kb_dir().join("index.db")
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
            if let Ok(raw_val) = toml::from_str::<toml::Value>(&raw)
                && let Some(cloud_tbl) = raw_val.get("cloud").and_then(|v| v.as_table())
                && (cloud_tbl.contains_key("api_key") || cloud_tbl.contains_key("gemini_api_key"))
            {
                return Err(KbError::BadRequest(
                    "plaintext API keys are forbidden in kb.toml (`cloud.api_key`); use env `GEMINI_API_KEY` or macOS Keychain (`cloud.api_key_keychain_service`)"
                        .to_string(),
                ));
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

        // 3. Fail-closed license gate for CC-BY-NC-4.0 jina-reranker-v3.5
        if self.local_reranker.provider == LocalRerankerProvider::JinaV35 {
            let unlocked = self.policy.vault_profile == "personal_non_commercial"
                && self.policy.allow_non_commercial_models;
            if !unlocked {
                errs.push(KbError::LicenseBlocked {
                    model: "jina-reranker-v3.5 (CC-BY-NC-4.0)".to_string(),
                });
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

        // 6. Validate macOS Keychain service name when configured (reject flag injection / control chars)
        if let Some(ref svc) = self.cloud.api_key_keychain_service {
            let trimmed = svc.trim();
            if !trimmed.is_empty() && !is_valid_keychain_service_name(trimmed) {
                errs.push(KbError::BadRequest(format!(
                    "invalid cloud.api_key_keychain_service `{trimmed}`: must not start with `-` or contain control characters"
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
    fn blocks_jina_v35_unless_both_flags_set() {
        let mut cfg = KbConfig::default();
        cfg.local_reranker.provider = LocalRerankerProvider::JinaV35;
        assert_eq!(
            cfg.validate_policy().unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );

        cfg.policy.vault_profile = "personal_non_commercial".into();
        assert_eq!(
            cfg.validate_policy().unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );

        cfg.policy.allow_non_commercial_models = true;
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
}
