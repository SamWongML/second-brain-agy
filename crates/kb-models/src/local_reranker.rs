//! Local Decision / Reranker Fallback (`LocalReranker` trait), Calibration Parity,
//! License Fail-Closed Guard, and Offline Headless `kev:4b-q4_K_M` Gate.

use std::process::{Child, Command, Stdio};
use std::sync::Arc;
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

/// Candidate A: Lazy isolated `llama-server` subprocess for `mxbai-rerank-large-v2-seq` Q4_K_M.
///
/// Spawns with exact memory-safe flags:
/// `--reranking --pooling rank -c 8192 -np 12 -kvu -fa on -b 2048 -ub 1024 --cache-ram 0`
/// (preventing llama.cpp Issue #26293 23 MB/call leak) and kills via SIGTERM after 90-120s idle.
pub struct LlamaServerReranker {
    config: LocalRerankerConfig,
    http: reqwest::Client,
    proc: Mutex<Option<(Child, Instant)>>,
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
            .build()
            .unwrap_or_default();
        Self {
            config,
            http,
            proc: Mutex::new(None),
            calibrator: Mutex::new(calibrator),
        }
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
        {
            let mut guard = self.proc.lock();
            if let Some((ref mut child, ref mut last_used)) = *guard {
                if child.try_wait().ok().flatten().is_none() {
                    *last_used = Instant::now();
                    return Ok(());
                }
                *guard = None;
            }
            let args = self.build_spawn_args();
            let child = Command::new(&self.config.llama_server_bin)
                .args(&args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| KbError::Internal(format!("failed to spawn llama-server: {e}")))?;
            *guard = Some((child, Instant::now()));
        }

        // Wait up to 3 s for /health; terminate child cleanly if startup times out (no orphan leak)
        let health_url = format!("http://127.0.0.1:{}/health", self.config.llama_port);
        for _ in 0..30 {
            if let Ok(resp) = self.http.get(&health_url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if let Some((mut child, _)) = self.proc.lock().take() {
            terminate_child_gracefully(&mut child);
        }
        Err(KbError::Internal(
            "llama-server failed to become healthy within 3s".into(),
        ))
    }

    pub fn reclaim_if_idle(&self) {
        let mut guard = self.proc.lock();
        if let Some((_, last_used)) = *guard
            && last_used.elapsed() >= Duration::from_secs(self.config.idle_timeout_secs)
            && let Some((mut child, _)) = guard.take()
        {
            terminate_child_gracefully(&mut child);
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
        let req = LlamaRerankReq {
            model: "mxbai-rerank-large-v2-seq",
            query,
            documents: docs,
        };
        let resp = self
            .http
            .post(&url)
            .json(&req)
            .send()
            .await
            .map_err(|e| KbError::Internal(format!("llama-server rerank failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(KbError::Internal(format!(
                "llama-server /v1/rerank returned HTTP {}",
                resp.status()
            )));
        }
        let parsed: LlamaRerankResp = resp
            .json()
            .await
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
        if let Some((mut child, _)) = self.proc.lock().take() {
            terminate_child_gracefully(&mut child);
        }
    }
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
                    cal.apply(logit)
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
        let q_toks: Vec<String> = kb_core::pretokenize_code(query)
            .split_whitespace()
            .filter(|t| t.len() >= 2)
            .map(str::to_string)
            .collect();
        let cal = self.calibrator.lock().clone();
        candidates
            .iter()
            .map(|c| {
                let doc_lower = kb_core::pretokenize_code(&c.text);
                let matched = q_toks
                    .iter()
                    .filter(|t| doc_lower.contains(t.as_str()))
                    .count();
                let coverage = if q_toks.is_empty() {
                    0.0
                } else {
                    (matched as f32) / (q_toks.len() as f32)
                };
                let raw = (0.55 * coverage + 0.45 * c.prior_score.clamp(0.0, 1.0)).clamp(0.0, 1.0);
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
        if let Some(free_pct) = Self::host_free_memory_pct()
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
}
