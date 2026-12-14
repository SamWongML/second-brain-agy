//! Local Decision / Reranker Fallback (`LocalReranker` trait), Calibration Parity,
//! License Fail-Closed Guard, and Offline Headless `kev:4b-q4_K_M` Gate.

use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use kb_core::{KbError, KbResult, LocalRerankerConfig, LocalRerankerProvider, PolicyConfig};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct LocalCandidate {
    pub chunk_id: String,
    pub text: String,
    pub prior_score: f32,
}

#[derive(Debug, Clone)]
pub struct LocalRerankScore {
    pub chunk_id: String,
    pub raw_score: f32,
    pub calibrated_score: f32,
}

/// Soft-target fractional logistic calibration parity: `S_local = sigmoid(a * z + b)`.
/// Trained via BCE gradient descent against continuous `S_cloud` on a 5% paid shadow sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticCalibrator {
    pub a: f32,
    pub b: f32,
    pub sample_count: usize,
    pub calibrated: bool,
}

impl Default for LogisticCalibrator {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            sample_count: 0,
            calibrated: false,
        }
    }
}

impl LogisticCalibrator {
    pub fn fit(samples: &[(f32, f32)]) -> Self {
        if samples.len() < 10 {
            return Self {
                a: 1.0,
                b: 0.0,
                sample_count: samples.len(),
                calibrated: false,
            };
        }
        let mut a = 1.0f64;
        let mut b = 0.0f64;
        let lr = 0.05;
        let n = samples.len() as f64;
        for _ in 0..400 {
            let mut grad_a = 0.0;
            let mut grad_b = 0.0;
            for &(z_raw, target_raw) in samples {
                let z = z_raw as f64;
                let y = (target_raw as f64).clamp(0.0, 1.0);
                let pred = 1.0 / (1.0 + (-(a * z + b)).exp());
                let diff = pred - y;
                grad_a += diff * z;
                grad_b += diff;
            }
            // Small L2 regularization for numerical stability
            a -= lr * (grad_a / n + 1e-4 * a);
            b -= lr * (grad_b / n);
        }
        Self {
            a: a as f32,
            b: b as f32,
            sample_count: samples.len(),
            calibrated: true,
        }
    }

    #[inline]
    pub fn apply(&self, z: f32) -> f32 {
        if !self.calibrated {
            return sigmoid(z);
        }
        sigmoid(self.a * z + self.b)
    }

    /// Local fallback early-exit rule from blueprint: `S_local(1) >= 0.78 AND margin >= 0.12`.
    pub fn passes_local_early_exit(top1: f32, top2: Option<f32>) -> bool {
        let margin = top1 - top2.unwrap_or(0.0);
        top1 >= 0.78 && margin >= 0.12
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

/// Verified zELO probability formula for `zeroentropy/zerank-1-small-ONNX`:
/// `p_raw = sigmoid(logit_yes / 5.0)`.
#[inline]
pub fn zerank_zelo_probability(logit_yes: f32) -> f32 {
    sigmoid(logit_yes / 5.0)
}

/// Exact Qwen2.5 template for `michaelfeil/mxbai-rerank-large-v2-seq`.
pub fn format_mxbai_qwen25_pair(query: &str, document: &str) -> String {
    format!("query: {query}\ndocument: {document}\nRelevance:")
}

/// Unified local reranker backend enum (avoids dyn async boilerplate while keeping trait clean).
#[derive(Clone)]
pub enum LocalRerankerEngine {
    LlamaServer(Arc<LlamaServerReranker>),
    ZerankOnnx(Arc<ZerankOnnxReranker>),
    LexicalFallback(Arc<LexicalFallbackReranker>),
}

impl LocalRerankerEngine {
    pub fn from_config(
        cfg: &LocalRerankerConfig,
        policy: &PolicyConfig,
        calibrator: LogisticCalibrator,
    ) -> KbResult<Self> {
        if cfg.provider == LocalRerankerProvider::JinaV35 {
            let unlocked = policy.vault_profile == "personal_non_commercial"
                && policy.allow_non_commercial_models;
            if !unlocked {
                return Err(KbError::LicenseBlocked {
                    model: "jina-reranker-v3.5 (CC-BY-NC-4.0)".into(),
                });
            }
        }
        match cfg.provider {
            LocalRerankerProvider::LlamaServerMxbai => {
                if cfg.llama_model_path.as_ref().is_some_and(|p| p.exists()) {
                    Ok(Self::LlamaServer(Arc::new(LlamaServerReranker::new(
                        cfg.clone(),
                        calibrator,
                    ))))
                } else {
                    Ok(Self::LexicalFallback(Arc::new(
                        LexicalFallbackReranker::new(calibrator),
                    )))
                }
            }
            LocalRerankerProvider::ZerankOnnx => {
                if cfg.zerank_worker_bin.as_ref().is_some_and(|p| p.exists())
                    && cfg.zerank_model_path.as_ref().is_some_and(|p| p.exists())
                {
                    Ok(Self::ZerankOnnx(Arc::new(ZerankOnnxReranker::new(
                        cfg.clone(),
                        calibrator,
                    ))))
                } else {
                    Ok(Self::LexicalFallback(Arc::new(
                        LexicalFallbackReranker::new(calibrator),
                    )))
                }
            }
            LocalRerankerProvider::LexicalFallback | LocalRerankerProvider::JinaV35 => Ok(
                Self::LexicalFallback(Arc::new(LexicalFallbackReranker::new(calibrator))),
            ),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::LlamaServer(_) => "local:mxbai-rerank-large-v2-seq",
            Self::ZerankOnnx(_) => "local:zerank-1-small-onnx",
            Self::LexicalFallback(_) => "local:hybrid-lexical-fallback",
        }
    }

    pub fn is_calibrated(&self) -> bool {
        match self {
            Self::LlamaServer(r) => r.calibrator.lock().calibrated,
            Self::ZerankOnnx(r) => r.calibrator.lock().calibrated,
            Self::LexicalFallback(r) => r.calibrator.lock().calibrated,
        }
    }

    pub fn update_calibrator(&self, cal: LogisticCalibrator) {
        match self {
            Self::LlamaServer(r) => *r.calibrator.lock() = cal,
            Self::ZerankOnnx(r) => *r.calibrator.lock() = cal,
            Self::LexicalFallback(r) => *r.calibrator.lock() = cal,
        }
    }

    pub async fn score_candidates(
        &self,
        query: &str,
        candidates: &[LocalCandidate],
    ) -> KbResult<Vec<LocalRerankScore>> {
        match self {
            Self::LlamaServer(r) => r.score(query, candidates).await,
            Self::ZerankOnnx(r) => r.score(query, candidates).await,
            Self::LexicalFallback(r) => Ok(r.score(query, candidates)),
        }
    }

    pub fn reclaim_if_idle(&self) {
        if let Self::LlamaServer(r) = self {
            r.reclaim_if_idle();
        }
    }
}

pub type LlamaTransportFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(u16, String), String>> + Send + 'a>>;

/// Pluggable HTTP transport for local `llama-server` `/health` and `/v1/rerank` calls
/// (real `reqwest` in production, deterministic mock transport in sandboxed unit tests).
pub trait LlamaServerTransport: Send + Sync {
    fn get_health<'a>(&'a self, url: &'a str) -> LlamaTransportFuture<'a>;

    fn post_rerank_json<'a>(
        &'a self,
        url: &'a str,
        body: &'a serde_json::Value,
    ) -> LlamaTransportFuture<'a>;
}

struct ReqwestLlamaServerTransport {
    http: reqwest::Client,
}

impl LlamaServerTransport for ReqwestLlamaServerTransport {
    fn get_health<'a>(&'a self, url: &'a str) -> LlamaTransportFuture<'a> {
        Box::pin(async move {
            let resp = self.http.get(url).send().await.map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            Ok((status, text))
        })
    }

    fn post_rerank_json<'a>(
        &'a self,
        url: &'a str,
        body: &'a serde_json::Value,
    ) -> LlamaTransportFuture<'a> {
        Box::pin(async move {
            let resp = self
                .http
                .post(url)
                .json(body)
                .send()
                .await
                .map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            Ok((status, text))
        })
    }
}

/// Candidate A: Lazy isolated `llama-server` subprocess for `mxbai-rerank-large-v2-seq` Q4_K_M.
///
/// Spawns with exact memory-safe flags:
/// `--reranking --pooling rank -c 8192 -np 12 -kvu -fa on -b 2048 -ub 1024 --cache-ram 0`
/// (preventing llama.cpp Issue #26293 23 MB/call leak) and kills via SIGTERM after 90-120s idle.
pub struct LlamaServerReranker {
    config: LocalRerankerConfig,
    transport: Arc<dyn LlamaServerTransport>,
    startup_lock: tokio::sync::Mutex<()>,
    proc: Mutex<Option<(Child, Instant)>>,
    healthy: AtomicBool,
    calibrator: Mutex<LogisticCalibrator>,
}

#[derive(Serialize)]
struct LlamaRerankReq<'a> {
    model: &'a str,
    query: &'a str,
    documents: Vec<String>,
}

#[derive(Deserialize)]
struct LlamaRerankResp {
    results: Vec<LlamaRerankItem>,
}

#[derive(Deserialize)]
struct LlamaRerankItem {
    index: usize,
    relevance_score: f32,
}

impl LlamaServerReranker {
    pub fn new(config: LocalRerankerConfig, calibrator: LogisticCalibrator) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(6))
            .no_proxy()
            .build()
            .unwrap_or_default();
        Self {
            config,
            transport: Arc::new(ReqwestLlamaServerTransport { http }),
            startup_lock: tokio::sync::Mutex::new(()),
            proc: Mutex::new(None),
            healthy: AtomicBool::new(false),
            calibrator: Mutex::new(calibrator),
        }
    }

    pub fn with_transport(mut self, transport: Arc<dyn LlamaServerTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn build_spawn_args(&self) -> Vec<String> {
        let model = self
            .config
            .llama_model_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "mxbai-rerank-large-v2-seq.Q4_K_M.gguf".to_string());
        vec![
            "-m".into(),
            model,
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.config.llama_port.to_string(),
            "--reranking".into(),
            "--pooling".into(),
            "rank".into(),
            "-c".into(),
            "8192".into(),
            "-np".into(),
            "12".into(),
            "-kvu".into(),
            "-fa".into(),
            "on".into(),
            "-b".into(),
            "2048".into(),
            "-ub".into(),
            "1024".into(),
            "--cache-ram".into(),
            "0".into(),
        ]
    }

    async fn ensure_running(&self) -> KbResult<()> {
        // Fast path: already marked healthy and subprocess is still alive.
        if self.healthy.load(Ordering::Acquire) {
            let mut guard = self.proc.lock();
            if let Some((ref mut child, ref mut last_used)) = *guard {
                if child.try_wait().ok().flatten().is_none() {
                    *last_used = Instant::now();
                    return Ok(());
                }
                *guard = None;
            }
            self.healthy.store(false, Ordering::Release);
        }

        // Serialize concurrent callers across spawn + /health polling so no caller can
        // race past `ensure_running()` and hit `/v1/rerank` before `/health` succeeds.
        let _startup_guard = self.startup_lock.lock().await;

        let stale_child = {
            let mut guard = self.proc.lock();
            if self.healthy.load(Ordering::Acquire)
                && let Some((ref mut child, ref mut last_used)) = *guard
            {
                if child.try_wait().ok().flatten().is_none() {
                    *last_used = Instant::now();
                    return Ok(());
                }
                *guard = None;
            }
            self.healthy.store(false, Ordering::Release);
            guard.take().map(|(child, _)| child)
        };
        if let Some(child) = stale_child {
            terminate_child_gracefully_async(child).await;
        }

        let args = self.build_spawn_args();
        let child = Command::new(&self.config.llama_server_bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| KbError::Internal(format!("failed to spawn llama-server: {e}")))?;
        {
            let mut guard = self.proc.lock();
            *guard = Some((child, Instant::now()));
        }

        // Wait up to 3 s for /health while holding startup_lock; terminate cleanly on timeout.
        let health_url = format!("http://127.0.0.1:{}/health", self.config.llama_port);
        for _ in 0..30 {
            let child_alive = {
                let mut guard = self.proc.lock();
                if let Some((ref mut child, ref mut last_used)) = *guard {
                    if child.try_wait().ok().flatten().is_none() {
                        *last_used = Instant::now();
                        true
                    } else {
                        *guard = None;
                        false
                    }
                } else {
                    false
                }
            };
            if !child_alive {
                self.healthy.store(false, Ordering::Release);
                return Err(KbError::Internal(
                    "llama-server exited before becoming healthy".into(),
                ));
            }
            if let Ok((status, _)) = self.transport.get_health(&health_url).await
                && (200..300).contains(&status)
            {
                let mut guard = self.proc.lock();
                if let Some((_, ref mut last_used)) = *guard {
                    *last_used = Instant::now();
                    self.healthy.store(true, Ordering::Release);
                    return Ok(());
                }
                self.healthy.store(false, Ordering::Release);
                return Err(KbError::Internal(
                    "llama-server stopped during startup".into(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.healthy.store(false, Ordering::Release);
        let timed_out_child = self.proc.lock().take().map(|(child, _)| child);
        if let Some(child) = timed_out_child {
            terminate_child_gracefully_async(child).await;
        }
        Err(KbError::Internal(
            "llama-server failed to become healthy within 3s".into(),
        ))
    }

    pub fn reclaim_if_idle(&self) {
        let child_to_reap = {
            let mut guard = self.proc.lock();
            if let Some((_, last_used)) = *guard
                && last_used.elapsed() >= Duration::from_secs(self.config.idle_timeout_secs)
            {
                self.healthy.store(false, Ordering::Release);
                guard.take().map(|(child, _)| child)
            } else {
                None
            }
        };
        if let Some(mut child) = child_to_reap {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || terminate_child_gracefully(&mut child));
            } else {
                terminate_child_gracefully(&mut child);
            }
        }
    }

    pub async fn score(
        &self,
        query: &str,
        candidates: &[LocalCandidate],
    ) -> KbResult<Vec<LocalRerankScore>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_running().await?;
        let url = format!("http://127.0.0.1:{}/v1/rerank", self.config.llama_port);
        let docs: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        let req = serde_json::to_value(LlamaRerankReq {
            model: "mxbai-rerank-large-v2-seq",
            query,
            documents: docs,
        })
        .map_err(|e| KbError::Internal(e.to_string()))?;
        let (status, body) = self
            .transport
            .post_rerank_json(&url, &req)
            .await
            .map_err(|e| KbError::Internal(format!("llama-server rerank failed: {e}")))?;
        if !(200..300).contains(&status) {
            return Err(KbError::Internal(format!(
                "llama-server /v1/rerank returned HTTP {status}"
            )));
        }
        let parsed: LlamaRerankResp = serde_json::from_str(&body)
            .map_err(|e| KbError::Internal(format!("invalid llama-server rerank json: {e}")))?;

        let cal = self.calibrator.lock().clone();
        let mut scores = vec![0.0f32; candidates.len()];
        for item in parsed.results {
            if item.index < scores.len() {
                scores[item.index] = item.relevance_score;
            }
        }
        Ok(candidates
            .iter()
            .zip(scores)
            .map(|(c, raw)| LocalRerankScore {
                chunk_id: c.chunk_id.clone(),
                raw_score: raw,
                calibrated_score: cal.apply(raw),
            })
            .collect())
    }
}

impl Drop for LlamaServerReranker {
    fn drop(&mut self) {
        self.healthy.store(false, Ordering::Release);
        if let Some((mut child, _)) = self.proc.lock().take() {
            terminate_child_gracefully(&mut child);
        }
    }
}

/// Async wrapper around `terminate_child_gracefully` so Tokio worker threads never block
/// during the SIGTERM wait loop or `waitpid`.
async fn terminate_child_gracefully_async(mut child: Child) {
    let _ = tokio::task::spawn_blocking(move || terminate_child_gracefully(&mut child)).await;
}

/// Send graceful `SIGTERM` on Unix (reclaiming Metal buffers cleanly) before falling back to `SIGKILL`.
fn terminate_child_gracefully(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        // SAFETY: sending SIGTERM to our own spawned child process PID.
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        for _ in 0..10 {
            if child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Candidate B: Isolated short-lived `ort` worker subprocess for `zeroentropy/zerank-1-small-ONNX`
/// applying verified zELO probability `p_raw = sigmoid(logit_yes / 5.0)`.
pub struct ZerankOnnxReranker {
    config: LocalRerankerConfig,
    calibrator: Mutex<LogisticCalibrator>,
}

#[derive(Serialize)]
struct ZerankWorkerInput<'a> {
    model_path: String,
    query: &'a str,
    documents: Vec<&'a str>,
}

#[derive(Deserialize)]
struct ZerankWorkerOutput {
    logits_yes: Vec<f32>,
}

impl ZerankOnnxReranker {
    pub fn new(config: LocalRerankerConfig, calibrator: LogisticCalibrator) -> Self {
        Self {
            config,
            calibrator: Mutex::new(calibrator),
        }
    }

    pub async fn score(
        &self,
        query: &str,
        candidates: &[LocalCandidate],
    ) -> KbResult<Vec<LocalRerankScore>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let bin = self
            .config
            .zerank_worker_bin
            .as_ref()
            .ok_or_else(|| KbError::Internal("zerank_worker_bin not configured".to_string()))?;
        let model_path = self
            .config
            .zerank_model_path
            .as_ref()
            .ok_or_else(|| KbError::Internal("zerank_model_path not configured".to_string()))?;
        let payload = serde_json::to_vec(&ZerankWorkerInput {
            model_path: model_path.to_string_lossy().into_owned(),
            query,
            documents: candidates.iter().map(|c| c.text.as_str()).collect(),
        })
        .map_err(|e| KbError::Internal(e.to_string()))?;

        let bin_clone = bin.clone();
        let stdout = tokio::task::spawn_blocking(move || -> KbResult<Vec<u8>> {
            use std::io::Write;
            let mut child = Command::new(bin_clone)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&payload)?;
            }
            let out = child.wait_with_output()?;
            if !out.status.success() {
                return Err(KbError::Internal(format!(
                    "zerank worker failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                )));
            }
            Ok(out.stdout)
        })
        .await
        .map_err(|e| KbError::Internal(e.to_string()))??;

        let parsed: ZerankWorkerOutput = serde_json::from_slice(&stdout)
            .map_err(|e| KbError::Internal(format!("invalid zerank worker json: {e}")))?;

        let cal = self.calibrator.lock().clone();
        Ok(candidates
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let logit = parsed.logits_yes.get(idx).copied().unwrap_or(0.0);
                let p_raw = zerank_zelo_probability(logit);
                let calibrated = if cal.calibrated {
                    cal.apply(p_raw)
                } else {
                    p_raw
                };
                LocalRerankScore {
                    chunk_id: c.chunk_id.clone(),
                    raw_score: p_raw,
                    calibrated_score: calibrated,
                }
            })
            .collect())
    }
}

/// Zero-dependency lexical + RRF local fallback reranker when local ML weights are not installed.
pub struct LexicalFallbackReranker {
    calibrator: Mutex<LogisticCalibrator>,
}

impl LexicalFallbackReranker {
    pub fn new(calibrator: LogisticCalibrator) -> Self {
        Self {
            calibrator: Mutex::new(calibrator),
        }
    }

    pub fn score(&self, query: &str, candidates: &[LocalCandidate]) -> Vec<LocalRerankScore> {
        let q_pretok = kb_core::tokenize_with_identifiers(query);
        let q_toks: HashSet<&str> = q_pretok
            .split_whitespace()
            .filter(|t| t.len() >= 2 && t.chars().any(char::is_alphanumeric))
            .collect();
        let cal = self.calibrator.lock().clone();
        candidates
            .iter()
            .map(|c| {
                let doc_lower = kb_core::tokenize_with_identifiers(&c.text);
                let doc_toks: HashSet<&str> = doc_lower.split_whitespace().collect();
                let matched = q_toks.iter().filter(|t| doc_toks.contains(*t)).count();
                let coverage = if q_toks.is_empty() {
                    0.0
                } else {
                    (matched as f32) / (q_toks.len() as f32)
                };
                let prior = if c.prior_score.is_finite() {
                    c.prior_score.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let raw = (0.55 * coverage + 0.45 * prior).clamp(0.0, 1.0);
                let calibrated = if cal.calibrated { cal.apply(raw) } else { raw };
                LocalRerankScore {
                    chunk_id: c.chunk_id.clone(),
                    raw_score: raw,
                    calibrated_score: calibrated,
                }
            })
            .collect()
    }
}

/// Offline / headless single-slot gate running Ollama `/v1/systemone` with `kev:4b-q4_K_M`
/// (`num_ctx: 8192`, `keep_alive: 0`, gated on live macOS `memory_pressure >= 45%`).
pub struct OllamaSystemOneGate {
    ollama_base_url: String,
    model: String,
    num_ctx: usize,
    min_free_mem_pct: f32,
    http: reqwest::Client,
}

#[derive(Serialize)]
struct SystemOneRequest<'a> {
    model: &'a str,
    prompt: &'a str,
    options: SystemOneOptions,
    keep_alive: i32,
}

#[derive(Serialize)]
struct SystemOneOptions {
    num_ctx: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemOneVerdict {
    pub choice: String,
    pub confidence: f32,
}

impl OllamaSystemOneGate {
    pub fn new(ollama_base_url: String, cfg: &LocalRerankerConfig) -> KbResult<Self> {
        let lower = cfg.headless_gate_model.to_ascii_lowercase();
        if lower.contains("bf16") {
            return Err(KbError::ModelBanned {
                model: cfg.headless_gate_model.clone(),
            });
        }
        Ok(Self {
            ollama_base_url,
            model: cfg.headless_gate_model.clone(),
            num_ctx: cfg.headless_num_ctx.min(8192),
            min_free_mem_pct: cfg.headless_min_free_mem_pct,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .unwrap_or_default(),
        })
    }

    /// Inspect macOS live free memory percentage via `memory_pressure -Q`.
    pub fn host_free_memory_pct() -> Option<f32> {
        #[cfg(target_os = "macos")]
        {
            let out = Command::new("memory_pressure").arg("-Q").output().ok()?;
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(pos) = line.find("free percentage:") {
                    let rest = line[pos + "free percentage:".len()..].trim();
                    let digits: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.')
                        .collect();
                    if let Ok(v) = digits.parse::<f32>() {
                        return Some(v);
                    }
                }
            }
            None
        }
        #[cfg(not(target_os = "macos"))]
        {
            Some(60.0)
        }
    }

    pub async fn evaluate_headless_gate(&self, prompt: &str) -> KbResult<SystemOneVerdict> {
        let free_mem = tokio::task::spawn_blocking(Self::host_free_memory_pct)
            .await
            .ok()
            .flatten();
        if let Some(free_pct) = free_mem
            && free_pct < self.min_free_mem_pct
        {
            return Err(KbError::Internal(format!(
                "offline headless gate skipped: free memory {free_pct:.1}% < {:.1}% safety threshold",
                self.min_free_mem_pct
            )));
        }

        let url = format!(
            "{}/v1/systemone",
            self.ollama_base_url.trim_end_matches('/')
        );
        let req = SystemOneRequest {
            model: &self.model,
            prompt,
            options: SystemOneOptions {
                num_ctx: self.num_ctx,
            },
            keep_alive: 0, // Single-slot immediate eviction
        };
        let resp = self
            .http
            .post(&url)
            .json(&req)
            .send()
            .await
            .map_err(|e| KbError::Internal(format!("ollama /v1/systemone failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(KbError::Internal(format!(
                "ollama /v1/systemone returned HTTP {}",
                resp.status()
            )));
        }
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KbError::Internal(e.to_string()))?;
        Ok(SystemOneVerdict {
            choice: body
                .get("choice")
                .and_then(|v| v.as_str())
                .unwrap_or("sufficient")
                .to_string(),
            confidence: body
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logistic_calibrator_fits_monotonic_cloud_alignment() {
        let samples: Vec<(f32, f32)> = (-10..=10)
            .map(|i| {
                let z = (i as f32) * 0.4;
                let y = sigmoid(1.8 * z - 0.5);
                (z, y)
            })
            .collect();
        let cal = LogisticCalibrator::fit(&samples);
        assert!(cal.calibrated);
        assert!(cal.apply(2.0) > 0.85);
        assert!(cal.apply(-2.0) < 0.15);
    }

    #[test]
    fn zerank_zelo_and_llama_server_flags_match_blueprint() {
        assert!((zerank_zelo_probability(0.0) - 0.5).abs() < 1e-6);
        assert!(zerank_zelo_probability(5.0) > 0.72 && zerank_zelo_probability(5.0) < 0.74);

        let r = LlamaServerReranker::new(
            LocalRerankerConfig::default(),
            LogisticCalibrator::default(),
        );
        let args = r.build_spawn_args();
        assert!(args.windows(2).any(|w| w == ["--cache-ram", "0"]));
        assert!(args.windows(2).any(|w| w == ["--pooling", "rank"]));
        assert!(args.contains(&"--reranking".to_string()));
        assert!(args.contains(&"-kvu".to_string()));
    }

    #[test]
    fn local_early_exit_rule() {
        assert!(LogisticCalibrator::passes_local_early_exit(
            0.82,
            Some(0.65)
        ));
        assert!(!LogisticCalibrator::passes_local_early_exit(
            0.82,
            Some(0.75)
        ));
        assert!(!LogisticCalibrator::passes_local_early_exit(
            0.70,
            Some(0.30)
        ));
    }

    #[test]
    fn lexical_fallback_matches_exact_tokens_not_substrings_and_dedups_query() {
        let r = LexicalFallbackReranker::new(LogisticCalibrator::default());

        // "go" must NOT substring-match "algorithm", and "ai" must NOT substring-match "fail"
        let go_res = r.score(
            "go",
            &[
                LocalCandidate {
                    chunk_id: "algo".into(),
                    text: "sorting algorithm implementation".into(),
                    prior_score: 0.0,
                },
                LocalCandidate {
                    chunk_id: "exact".into(),
                    text: "go lang concurrency".into(),
                    prior_score: 0.0,
                },
            ],
        );
        assert_eq!(go_res[0].raw_score, 0.0, "go must not match algorithm");
        assert!(
            (go_res[1].raw_score - 0.55).abs() < 1e-5,
            "exact token go must match go lang with full lexical coverage, got {}",
            go_res[1].raw_score
        );

        let ai_res = r.score(
            "ai",
            &[LocalCandidate {
                chunk_id: "fail".into(),
                text: "fail safe recovery".into(),
                prior_score: 0.0,
            }],
        );
        assert_eq!(ai_res[0].raw_score, 0.0, "ai must not match fail");

        // Duplicate query tokens must not skew coverage ({"go", "rust"} -> 1/2 = 0.5, NOT 3/4 = 0.75)
        let dedup_res = r.score(
            "go go go rust",
            &[LocalCandidate {
                chunk_id: "half".into(),
                text: "go lang".into(),
                prior_score: 0.0,
            }],
        );
        assert!(
            (dedup_res[0].raw_score - 0.55 * 0.5).abs() < 1e-5,
            "expected deduplicated coverage 0.5 (raw 0.275), got {}",
            dedup_res[0].raw_score
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn zerank_onnx_calibration_uses_p_raw_domain_not_raw_logit() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let worker_path = dir.path().join("mock_zerank_worker.sh");
        let model_path = dir.path().join("zerank.onnx");
        std::fs::write(&model_path, b"dummy").unwrap();
        std::fs::write(
            &worker_path,
            "#!/bin/sh\ncat >/dev/null\nprintf '{\"logits_yes\":[5.0,-5.0]}'\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&worker_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&worker_path, perms).unwrap();

        // Train calibrator on `(p_raw, target)` domain (p_raw in [0, 1]), matching shadow calibration!
        let samples: Vec<(f32, f32)> = (0..=20)
            .map(|i| {
                let p_raw = (i as f32) / 20.0;
                let target = sigmoid(2.5 * p_raw - 1.25);
                (p_raw, target)
            })
            .collect();
        let cal = LogisticCalibrator::fit(&samples);
        assert!(cal.calibrated);

        let cfg = LocalRerankerConfig {
            provider: LocalRerankerProvider::ZerankOnnx,
            zerank_worker_bin: Some(worker_path),
            zerank_model_path: Some(model_path),
            ..Default::default()
        };
        let reranker = ZerankOnnxReranker::new(cfg, cal.clone());
        let cands = vec![
            LocalCandidate {
                chunk_id: "pos".into(),
                text: "relevant doc".into(),
                prior_score: 0.5,
            },
            LocalCandidate {
                chunk_id: "neg".into(),
                text: "irrelevant doc".into(),
                prior_score: 0.5,
            },
        ];

        let scores = reranker.score("query", &cands).await.unwrap();
        assert_eq!(scores.len(), 2);

        let expected_p0 = zerank_zelo_probability(5.0);
        let expected_p1 = zerank_zelo_probability(-5.0);
        assert!((scores[0].raw_score - expected_p0).abs() < 1e-5);
        assert!((scores[1].raw_score - expected_p1).abs() < 1e-5);

        let expected_cal0 = cal.apply(expected_p0);
        let wrong_logit_cal0 = cal.apply(5.0);
        assert!((expected_cal0 - wrong_logit_cal0).abs() > 0.1);
        assert!(
            (scores[0].calibrated_score - expected_cal0).abs() < 1e-5,
            "expected calibrated score on p_raw ({expected_cal0}), got {} (logit domain would be {wrong_logit_cal0})",
            scores[0].calibrated_score
        );

        let expected_cal1 = cal.apply(expected_p1);
        let wrong_logit_cal1 = cal.apply(-5.0);
        assert!((expected_cal1 - wrong_logit_cal1).abs() > 0.1);
        assert!(
            (scores[1].calibrated_score - expected_cal1).abs() < 1e-5,
            "expected calibrated score on p_raw ({expected_cal1}), got {} (logit domain would be {wrong_logit_cal1})",
            scores[1].calibrated_score
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn llama_server_ensure_running_serializes_concurrent_callers_until_healthy() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::AtomicUsize;

        struct SlowStartMockTransport {
            health_probes: AtomicUsize,
            ready: AtomicBool,
            rerank_before_ready: AtomicBool,
            rerank_calls: AtomicUsize,
            first_health_seen: tokio::sync::Notify,
        }

        impl LlamaServerTransport for SlowStartMockTransport {
            fn get_health<'a>(&'a self, _url: &'a str) -> LlamaTransportFuture<'a> {
                Box::pin(async move {
                    let count = self.health_probes.fetch_add(1, Ordering::SeqCst) + 1;
                    if count == 1 {
                        self.first_health_seen.notify_one();
                    }
                    if count >= 4 {
                        self.ready.store(true, Ordering::SeqCst);
                        Ok((200, "ok".to_string()))
                    } else {
                        Ok((503, "loading".to_string()))
                    }
                })
            }

            fn post_rerank_json<'a>(
                &'a self,
                _url: &'a str,
                _body: &'a serde_json::Value,
            ) -> LlamaTransportFuture<'a> {
                Box::pin(async move {
                    self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                    if !self.ready.load(Ordering::SeqCst) {
                        self.rerank_before_ready.store(true, Ordering::SeqCst);
                        Ok((503, "not ready".to_string()))
                    } else {
                        Ok((
                            200,
                            r#"{"results":[{"index":0,"relevance_score":0.85}]}"#.to_string(),
                        ))
                    }
                })
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let mock_bin = dir.path().join("mock_llama_server.sh");
        std::fs::write(&mock_bin, "#!/bin/sh\nexec /bin/sleep 30\n").unwrap();
        let mut perms = std::fs::metadata(&mock_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&mock_bin, perms).unwrap();

        let transport = Arc::new(SlowStartMockTransport {
            health_probes: AtomicUsize::new(0),
            ready: AtomicBool::new(false),
            rerank_before_ready: AtomicBool::new(false),
            rerank_calls: AtomicUsize::new(0),
            first_health_seen: tokio::sync::Notify::new(),
        });

        let cfg = LocalRerankerConfig {
            provider: LocalRerankerProvider::LlamaServerMxbai,
            llama_server_bin: mock_bin.to_string_lossy().into_owned(),
            llama_port: 18499,
            idle_timeout_secs: 60,
            ..Default::default()
        };
        let reranker = Arc::new(
            LlamaServerReranker::new(cfg, LogisticCalibrator::default())
                .with_transport(transport.clone()),
        );
        let cand = vec![LocalCandidate {
            chunk_id: "c1".into(),
            text: "rust async mutex".into(),
            prior_score: 0.5,
        }];

        let r1 = reranker.clone();
        let c1 = cand.clone();
        let t1 = tokio::spawn(async move { r1.score("rust", &c1).await });

        // Wait until Task 1 has spawned the process and issued its first /health probe (which returns 503),
        // then immediately launch Task 2 while the server is still unready!
        tokio::time::timeout(
            Duration::from_secs(5),
            transport.first_health_seen.notified(),
        )
        .await
        .expect("mock transport never received initial /health probe");
        let r2 = reranker.clone();
        let c2 = cand.clone();
        let t2 = tokio::spawn(async move { r2.score("rust", &c2).await });

        let (res1, res2) = tokio::join!(t1, t2);
        let s1 = res1.unwrap().expect("task 1 score must succeed");
        let s2 = res2.unwrap().expect("task 2 score must succeed");
        assert_eq!(s1.len(), 1);
        assert_eq!(s2.len(), 1);
        assert!(
            !transport.rerank_before_ready.load(Ordering::SeqCst),
            "concurrent caller hit /v1/rerank before /health succeeded!"
        );
        assert_eq!(transport.rerank_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            transport.health_probes.load(Ordering::SeqCst),
            4,
            "second caller must reuse the single startup sequence rather than spawning a second server"
        );
        let pid1 = reranker
            .proc
            .lock()
            .as_ref()
            .expect("llama-server child should be active")
            .0
            .id();

        // Verify reclaim_if_idle marks not-healthy and spawns cleanly on next call
        // (force last_used past idle timeout)
        if let Some((_, ref mut last_used)) = *reranker.proc.lock() {
            *last_used = Instant::now() - Duration::from_secs(120);
        }
        reranker.reclaim_if_idle();
        assert!(!reranker.healthy.load(Ordering::Acquire));
        assert!(reranker.proc.lock().is_none());

        // Subsequent score respawns and waits for /health again
        let s3 = reranker.score("rust", &cand).await.unwrap();
        assert_eq!(s3.len(), 1);
        assert!(reranker.healthy.load(Ordering::Acquire));
        let pid2 = reranker
            .proc
            .lock()
            .as_ref()
            .expect("llama-server child should have respawned")
            .0
            .id();
        assert_ne!(pid1, pid2, "idle reclaim must have spawned a fresh process");
        assert_eq!(transport.health_probes.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn lexical_fallback_sanitizes_non_finite_prior_scores() {
        let reranker = LexicalFallbackReranker::new(LogisticCalibrator::default());
        let scores = reranker.score(
            "sqlite",
            &[LocalCandidate {
                chunk_id: "c1".into(),
                text: "sqlite wal".into(),
                prior_score: f32::NAN,
            }],
        );
        assert_eq!(scores.len(), 1);
        assert!(scores[0].raw_score.is_finite());
        assert!(scores[0].calibrated_score.is_finite());
    }
}
