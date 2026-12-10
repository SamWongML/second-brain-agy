//! Local embedding layer targeting installed **Ollama v0.40.21 MLX** running
//! `EmbeddingGemma 2` (`embeddinggemma-2:270m-q8_0-text`, Apache 2.0) with:
//! - Official asymmetric task prompts (Notes, Code, Triples)
//! - Matryoshka truncation (`512d` / `256d`) + mandatory L2 re-normalization
//! - Runtime NaN/Inf assertion (preventing raw FP16 overflow corruption)
//! - Cold-wakeup budget (`wakeup_budget_ms = 3000`)

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use kb_core::{EmbedderConfig, KbError, KbResult};
use serde::Deserialize;

/// Official EmbeddingGemma 2 asymmetric prompt formatting.
#[derive(Debug, Clone)]
pub enum EmbedTask<'a> {
    NoteQuery {
        query: &'a str,
    },
    NoteDocument {
        title: &'a str,
        section: &'a str,
        text: &'a str,
    },
    CodeQuery {
        query: &'a str,
    },
    CodeDocument {
        filepath: &'a str,
        symbol: &'a str,
        code: &'a str,
    },
    Triple {
        subject: &'a str,
        predicate: &'a str,
        object: &'a str,
    },
}

impl<'a> EmbedTask<'a> {
    pub fn format_prompt(&self) -> String {
        match self {
            Self::NoteQuery { query } => format!("task: search result | query: {query}"),
            Self::NoteDocument {
                title,
                section,
                text,
            } => {
                if section.is_empty() {
                    format!("title: {title} | text: {text}")
                } else {
                    format!("title: {title} > {section} | text: {text}")
                }
            }
            Self::CodeQuery { query } => format!("task: code retrieval | query: {query}"),
            Self::CodeDocument {
                filepath,
                symbol,
                code,
            } => format!("title: {filepath}::{symbol} | text: {code}"),
            Self::Triple {
                subject,
                predicate,
                object,
            } => format!("title: none | text: {subject} {predicate} {object}"),
        }
    }
}

/// Normalize and validate raw embedding vectors: reject NaN/Inf, truncate to MRL dim, L2-renorm.
pub fn finalize_mrl_vector(raw: &[f32], target_dim: usize) -> KbResult<Vec<f32>> {
    if raw.is_empty() {
        return Err(KbError::BadRequest("empty embedding response".into()));
    }
    for &v in raw {
        if !v.is_finite() {
            return Err(KbError::EmbedderNan);
        }
    }
    let dim = target_dim.min(raw.len());
    let slice = &raw[..dim];
    let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Ok(vec![0.0; dim]);
    }
    let inv = (1.0 / norm) as f32;
    Ok(slice.iter().map(|&x| x * inv).collect())
}

#[derive(Debug, Clone, PartialEq)]
pub enum EmbedOutcome {
    Ready(Vec<Vec<f32>>),
    /// Request hit `wakeup_budget_ms` while waiting for cold-start/loading.
    WarmingTimeout,
    /// Non-2xx HTTP response (e.g. HTTP 404 missing model) or transport failure.
    Unavailable {
        code: &'static str,
        detail: String,
    },
}

#[derive(Debug, Clone)]
pub enum EmbedderBackend {
    Ollama(Arc<OllamaEmbedder>),
    DeterministicLocal(Arc<DeterministicHashEmbedder>),
}

impl EmbedderBackend {
    pub fn target_dim(&self, total_chunks: usize) -> usize {
        match self {
            Self::Ollama(o) => o.target_dim(total_chunks),
            Self::DeterministicLocal(d) => d.dim,
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::Ollama(o) => &o.config.model,
            Self::DeterministicLocal(_) => "deterministic-local-hash",
        }
    }

    pub fn is_warm(&self) -> bool {
        match self {
            Self::Ollama(o) => o.warm.load(Ordering::Relaxed),
            Self::DeterministicLocal(_) => true,
        }
    }

    /// Spawn detached embedder warmup on MCP `server/discover` or `tools/list`.
    pub fn spawn_warmup(&self) {
        if let Self::Ollama(o) = self {
            let client = o.clone();
            tokio::spawn(async move {
                match client
                    .embed_raw_with_timeout(
                        &["task: search result | query: warmup".to_string()],
                        Duration::from_secs(10),
                        512,
                    )
                    .await
                {
                    Ok(EmbedOutcome::Unavailable { code, detail }) => {
                        tracing::warn!(code, detail = %detail, "embedder warmup failed");
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "embedder warmup error");
                    }
                    _ => {}
                }
            });
        }
    }

    pub async fn embed_prompts(
        &self,
        prompts: &[String],
        target_dim: usize,
        wakeup_budget_ms: u64,
    ) -> KbResult<EmbedOutcome> {
        if prompts.is_empty() {
            return Ok(EmbedOutcome::Ready(Vec::new()));
        }
        match self {
            Self::Ollama(o) => {
                o.embed_raw_with_timeout(
                    prompts,
                    Duration::from_millis(wakeup_budget_ms),
                    target_dim,
                )
                .await
            }
            Self::DeterministicLocal(d) => Ok(EmbedOutcome::Ready(
                prompts.iter().map(|p| d.embed_one(p, target_dim)).collect(),
            )),
        }
    }
}

pub type EmbedTransportFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(u16, String), String>> + Send + 'a>>;

/// Pluggable HTTP transport for Ollama `/api/embed` (real `reqwest` in production,
/// deterministic mock transport in sandboxed unit tests).
pub trait EmbedTransport: Send + Sync {
    fn post_embed_json<'a>(
        &'a self,
        url: &'a str,
        body: &'a serde_json::Value,
    ) -> EmbedTransportFuture<'a>;
}

struct ReqwestEmbedTransport {
    http: reqwest::Client,
}

impl EmbedTransport for ReqwestEmbedTransport {
    fn post_embed_json<'a>(
        &'a self,
        url: &'a str,
        body: &'a serde_json::Value,
    ) -> EmbedTransportFuture<'a> {
        Box::pin(async move {
            let resp = self
                .http
                .post(url)
                .json(body)
                .send()
                .await
                .map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let text = resp.text().await.map_err(|e| e.to_string())?;
            Ok((status, text))
        })
    }
}

/// Ollama v0.40.21 MLX `/api/embed` client for `EmbeddingGemma 2`.
pub struct OllamaEmbedder {
    config: EmbedderConfig,
    transport: Arc<dyn EmbedTransport>,
    warm: AtomicBool,
}

impl std::fmt::Debug for OllamaEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OllamaEmbedder")
            .field("config", &self.config)
            .field("warm", &self.warm.load(Ordering::Relaxed))
            .finish()
    }
}

#[derive(Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

impl OllamaEmbedder {
    pub fn new(config: EmbedderConfig) -> KbResult<Self> {
        if kb_core::is_banned_fp16_model(&config.model) {
            return Err(KbError::Fp16Banned {
                model: config.model,
            });
        }
        let http = reqwest::Client::builder()
            .pool_max_idle_per_host(4)
            .build()
            .map_err(|e| KbError::Internal(e.to_string()))?;
        Ok(Self {
            config,
            transport: Arc::new(ReqwestEmbedTransport { http }),
            warm: AtomicBool::new(false),
        })
    }

    pub fn with_transport(mut self, transport: Arc<dyn EmbedTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn target_dim(&self, total_chunks: usize) -> usize {
        if total_chunks > self.config.large_vault_chunk_threshold {
            self.config.mrl_dim_large_vault
        } else {
            self.config.mrl_dim_default
        }
    }

    pub async fn embed_raw_with_timeout(
        &self,
        prompts: &[String],
        timeout: Duration,
        target_dim: usize,
    ) -> KbResult<EmbedOutcome> {
        if prompts.is_empty() {
            return Ok(EmbedOutcome::Ready(Vec::new()));
        }
        let url = format!(
            "{}/api/embed",
            self.config.ollama_base_url.trim_end_matches('/')
        );
        let req_body = serde_json::json!({
            "model": self.config.model,
            "input": prompts,
            "keep_alive": self.config.keep_alive,
        });

        let fut = self.transport.post_embed_json(&url, &req_body);
        let (status, raw_body) = match tokio::time::timeout(timeout, fut).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                self.warm.store(false, Ordering::Relaxed);
                return Ok(EmbedOutcome::Unavailable {
                    code: "embedder_unreachable",
                    detail: format!(
                        "ollama embed endpoint `{url}` unreachable: {e}; start Ollama or pass --offline-embedder"
                    ),
                });
            }
            Err(_) => {
                self.warm.store(false, Ordering::Relaxed);
                return Ok(EmbedOutcome::WarmingTimeout);
            }
        };

        if !(200..300).contains(&status) {
            self.warm.store(false, Ordering::Relaxed);
            let body_detail = extract_ollama_error(&raw_body);
            let suffix = if body_detail.is_empty() {
                String::new()
            } else {
                format!(": {body_detail}")
            };
            let (code, detail) = if status == 404
                && body_detail.to_ascii_lowercase().contains("model")
            {
                (
                    "embedder_model_not_found",
                    format!(
                        "ollama model `{}` not found (HTTP 404){suffix}; run `ollama pull {}` or pass --offline-embedder",
                        self.config.model, self.config.model
                    ),
                )
            } else {
                (
                    "embedder_http_error",
                    format!("ollama /api/embed returned HTTP {status}{suffix}"),
                )
            };
            return Ok(EmbedOutcome::Unavailable { code, detail });
        }

        let parsed: OllamaEmbedResponse = serde_json::from_str(&raw_body).map_err(|e| {
            self.warm.store(false, Ordering::Relaxed);
            KbError::Internal(format!("invalid ollama embed json: {e}"))
        })?;
        if parsed.embeddings.len() != prompts.len() {
            self.warm.store(false, Ordering::Relaxed);
            return Err(KbError::Internal(format!(
                "ollama /api/embed returned {} embeddings for {} inputs",
                parsed.embeddings.len(),
                prompts.len()
            )));
        }

        let mut out = Vec::with_capacity(parsed.embeddings.len());
        for raw in parsed.embeddings {
            let vec = finalize_mrl_vector(&raw, target_dim).inspect_err(|_| {
                self.warm.store(false, Ordering::Relaxed);
            })?;
            out.push(vec);
        }
        self.warm.store(true, Ordering::Relaxed);
        Ok(EmbedOutcome::Ready(out))
    }
}

fn extract_ollama_error(raw: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw)
        && let Some(err) = v.get("error").and_then(|e| e.as_str())
    {
        return err.trim().chars().take(240).collect();
    }
    raw.trim().chars().take(240).collect()
}

/// Pure-Rust deterministic feature-hash embedder (signed random projection over token & char n-grams).
/// Used for unit/integration tests and offline operation when Ollama is unavailable.
#[derive(Debug)]
pub struct DeterministicHashEmbedder {
    pub dim: usize,
}

impl DeterministicHashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(16) }
    }

    pub fn embed_one(&self, text: &str, target_dim: usize) -> Vec<f32> {
        let dim = target_dim.min(self.dim).max(16);
        let mut acc = vec![0.0f32; dim];
        let pretok = kb_core::pretokenize_code(text);
        for tok in pretok.split_whitespace() {
            if tok.len() < 2 {
                continue;
            }
            let h = kb_core::blake3_bytes(tok.as_bytes());
            let idx1 = u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize % dim;
            let sign1 = if h[4] & 1 == 0 { 1.0f32 } else { -1.0f32 };
            acc[idx1] += sign1;

            let idx2 = u32::from_le_bytes([h[5], h[6], h[7], h[8]]) as usize % dim;
            let sign2 = if h[9] & 1 == 0 { 0.5f32 } else { -0.5f32 };
            acc[idx2] += sign2;
        }
        finalize_mrl_vector(&acc, dim).unwrap_or_else(|_| vec![0.0; dim])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_official_embeddinggemma2_task_prompts() {
        assert_eq!(
            EmbedTask::NoteQuery { query: "ppr hops" }.format_prompt(),
            "task: search result | query: ppr hops"
        );
        assert_eq!(
            EmbedTask::CodeQuery {
                query: "GraphSnapshot"
            }
            .format_prompt(),
            "task: code retrieval | query: GraphSnapshot"
        );
        assert_eq!(
            EmbedTask::CodeDocument {
                filepath: "src/graph.rs",
                symbol: "run_ppr",
                code: "fn run_ppr() {}"
            }
            .format_prompt(),
            "title: src/graph.rs::run_ppr | text: fn run_ppr() {}"
        );
        assert_eq!(
            EmbedTask::Triple {
                subject: "HippoRAG",
                predicate: "uses",
                object: "PPR"
            }
            .format_prompt(),
            "title: none | text: HippoRAG uses PPR"
        );
    }

    #[test]
    fn rejects_fp16_in_ollama_embedder() {
        let cfg = EmbedderConfig {
            model: "embeddinggemma-2:270m-fp16".into(),
            ..Default::default()
        };
        assert_eq!(
            OllamaEmbedder::new(cfg).unwrap_err().code(),
            "POLICY_FP16_BANNED"
        );
    }

    #[test]
    fn deterministic_embedder_produces_high_cosine_for_similar_text() {
        let emb = DeterministicHashEmbedder::new(512);
        let a = emb.embed_one(
            "GraphSnapshot PersonalizedPageRank multi hop retrieval",
            512,
        );
        let b = emb.embed_one("PersonalizedPageRank graph snapshot retrieval", 512);
        let c = emb.embed_one("chocolate cake baking recipe sugar flour", 512);
        let dot = |x: &[f32], y: &[f32]| -> f32 { x.iter().zip(y).map(|(u, v)| u * v).sum() };
        assert!(dot(&a, &b) > dot(&a, &c) + 0.3);
    }

    struct MockEmbedTransport {
        result: Result<(u16, String), String>,
        delay: Duration,
    }

    impl EmbedTransport for MockEmbedTransport {
        fn post_embed_json<'a>(
            &'a self,
            _url: &'a str,
            _body: &'a serde_json::Value,
        ) -> EmbedTransportFuture<'a> {
            let res = self.result.clone();
            let delay = self.delay;
            Box::pin(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                res
            })
        }
    }

    #[tokio::test]
    async fn ollama_embedder_distinguishes_404_http_error_unreachable_and_timeout() {
        let prompts = vec!["task: search result | query: test".to_string()];

        // 1. HTTP 404 (missing model) -> Unavailable with embedder_model_not_found
        let emb_404 = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((
                    404,
                    r#"{"error":"model \"embeddinggemma-2:270m-q8_0-text\" not found, try pulling it first"}"#.into(),
                )),
                delay: Duration::ZERO,
            }));
        match emb_404
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 512)
            .await
            .unwrap()
        {
            EmbedOutcome::Unavailable { code, detail } => {
                assert_eq!(code, "embedder_model_not_found");
                assert!(detail.contains("404"));
                assert!(detail.contains("not found"));
            }
            other => panic!("expected Unavailable(embedder_model_not_found), got {other:?}"),
        }
        assert!(!emb_404.warm.load(Ordering::Relaxed));

        // 2. HTTP 500 -> Unavailable with embedder_http_error
        let emb_500 = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((500, r#"{"error":"metal backend failed"}"#.into())),
                delay: Duration::ZERO,
            }));
        match emb_500
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 512)
            .await
            .unwrap()
        {
            EmbedOutcome::Unavailable { code, detail } => {
                assert_eq!(code, "embedder_http_error");
                assert!(detail.contains("500"));
                assert!(detail.contains("metal backend failed"));
            }
            other => panic!("expected Unavailable(embedder_http_error), got {other:?}"),
        }

        // 3. Genuine slow cold-start exceeding wakeup timeout -> WarmingTimeout
        let emb_slow = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((200, r#"{"embeddings":[[1.0,0.0,0.0,0.0]]}"#.into())),
                delay: Duration::from_millis(250),
            }));
        assert_eq!(
            emb_slow
                .embed_raw_with_timeout(&prompts, Duration::from_millis(40), 4)
                .await
                .unwrap(),
            EmbedOutcome::WarmingTimeout
        );

        // 4. Unreachable endpoint -> Unavailable with embedder_unreachable
        let emb_down = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Err("connection refused".into()),
                delay: Duration::ZERO,
            }));
        match emb_down
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
            .await
            .unwrap()
        {
            EmbedOutcome::Unavailable { code, detail } => {
                assert_eq!(code, "embedder_unreachable");
                assert!(detail.contains("connection refused"));
            }
            other => panic!("expected Unavailable(embedder_unreachable), got {other:?}"),
        }

        // 5. HTTP 200 valid embeddings -> Ready & marks warm
        let emb_ok = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((200, r#"{"embeddings":[[3.0,4.0,0.0,0.0]]}"#.into())),
                delay: Duration::ZERO,
            }));
        match emb_ok
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
            .await
            .unwrap()
        {
            EmbedOutcome::Ready(vecs) => {
                assert_eq!(vecs.len(), 1);
                assert!((vecs[0][0] - 0.6).abs() < 1e-5);
                assert!((vecs[0][1] - 0.8).abs() < 1e-5);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        assert!(emb_ok.warm.load(Ordering::Relaxed));

        // 6. Empty prompt slice short-circuits without hitting transport
        assert_eq!(
            emb_down
                .embed_raw_with_timeout(&[], Duration::from_secs(2), 4)
                .await
                .unwrap(),
            EmbedOutcome::Ready(Vec::new())
        );

        // 7. Mismatched embedding count on HTTP 200 fails loudly instead of silently dropping items
        let emb_short = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((200, r#"{"embeddings":[]}"#.into())),
                delay: Duration::ZERO,
            }));
        let err = emb_short
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("returned 0 embeddings for 1 inputs")
        );
        assert!(!emb_short.warm.load(Ordering::Relaxed));

        // 8. Warm state clears when a previously warm embedder later hits 404 or timeout
        emb_404.warm.store(true, Ordering::Relaxed);
        let _ = emb_404
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
            .await
            .unwrap();
        assert!(!emb_404.warm.load(Ordering::Relaxed));

        emb_slow.warm.store(true, Ordering::Relaxed);
        let _ = emb_slow
            .embed_raw_with_timeout(&prompts, Duration::from_millis(40), 4)
            .await
            .unwrap();
        assert!(!emb_slow.warm.load(Ordering::Relaxed));

        // 9. Non-model HTTP 404 (e.g. wrong URL / proxy) -> embedder_http_error, NOT model_not_found
        for raw_404 in [
            "404 page not found",
            r#"{"error":"route /api/embed not found"}"#,
            "",
        ] {
            let emb_wrong_url = OllamaEmbedder::new(EmbedderConfig::default())
                .unwrap()
                .with_transport(Arc::new(MockEmbedTransport {
                    result: Ok((404, raw_404.into())),
                    delay: Duration::ZERO,
                }));
            match emb_wrong_url
                .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
                .await
                .unwrap()
            {
                EmbedOutcome::Unavailable { code, detail } => {
                    assert_eq!(code, "embedder_http_error", "body={raw_404:?}");
                    assert!(detail.contains("404"));
                }
                other => panic!("expected Unavailable(embedder_http_error), got {other:?}"),
            }
        }

        // 10. JSON "error" field is capped uniformly at 240 chars (UTF-8 safe)
        let long_err = "é".repeat(300);
        let json_long_err = serde_json::json!({ "error": long_err }).to_string();
        let extracted = extract_ollama_error(&json_long_err);
        assert_eq!(extracted.chars().count(), 240);

        // 11. finalize_mrl_vector Err clears warm flag
        let emb_bad_vec = OllamaEmbedder::new(EmbedderConfig::default())
            .unwrap()
            .with_transport(Arc::new(MockEmbedTransport {
                result: Ok((200, r#"{"embeddings":[[]]}"#.into())),
                delay: Duration::ZERO,
            }));
        emb_bad_vec.warm.store(true, Ordering::Relaxed);
        let err = emb_bad_vec
            .embed_raw_with_timeout(&prompts, Duration::from_secs(2), 4)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty embedding response"));
        assert!(!emb_bad_vec.warm.load(Ordering::Relaxed));
    }
}
