//! Local embedding layer targeting installed **Ollama v0.40.21 MLX** running
//! `EmbeddingGemma 2` (`embeddinggemma-2:270m-q8_0-text`, Apache 2.0) with:
//! - Official asymmetric task prompts (Notes, Code, Triples)
//! - Matryoshka truncation (`512d` / `256d`) + mandatory L2 re-normalization
//! - Runtime NaN/Inf assertion (preventing raw FP16 overflow corruption)
//! - Cold-wakeup budget (`wakeup_budget_ms = 3000`)

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use kb_core::{EmbedderConfig, KbError, KbResult};
use serde::{Deserialize, Serialize};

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

#[derive(Debug)]
pub enum EmbedOutcome {
    Ready(Vec<Vec<f32>>),
    WarmingTimeout,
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
                let _ = client
                    .embed_raw_with_timeout(
                        &["task: search result | query: warmup".to_string()],
                        Duration::from_secs(10),
                        512,
                    )
                    .await;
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

/// Ollama v0.40.21 MLX `/api/embed` client for `EmbeddingGemma 2`.
#[derive(Debug)]
pub struct OllamaEmbedder {
    config: EmbedderConfig,
    http: reqwest::Client,
    warm: AtomicBool,
}

#[derive(Serialize)]
struct OllamaEmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
    keep_alive: &'a str,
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
            http,
            warm: AtomicBool::new(false),
        })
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
        let url = format!(
            "{}/api/embed",
            self.config.ollama_base_url.trim_end_matches('/')
        );
        let req_body = OllamaEmbedRequest {
            model: &self.config.model,
            input: prompts,
            keep_alive: &self.config.keep_alive,
        };

        let fut = self.http.post(&url).json(&req_body).send();
        let resp = match tokio::time::timeout(timeout, fut).await {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => return Ok(EmbedOutcome::WarmingTimeout),
            Err(_) => return Ok(EmbedOutcome::WarmingTimeout),
        };

        if !resp.status().is_success() {
            return Ok(EmbedOutcome::WarmingTimeout);
        }

        let parsed: OllamaEmbedResponse = resp
            .json()
            .await
            .map_err(|e| KbError::Internal(format!("invalid ollama embed json: {e}")))?;

        let mut out = Vec::with_capacity(parsed.embeddings.len());
        for raw in parsed.embeddings {
            out.push(finalize_mrl_vector(&raw, target_dim)?);
        }
        self.warm.store(true, Ordering::Relaxed);
        Ok(EmbedOutcome::Ready(out))
    }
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
}
