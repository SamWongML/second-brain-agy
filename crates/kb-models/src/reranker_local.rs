//! Tier A in-process `fastembed-rs` v7 Candle/Metal Qwen3 reranker with lazy loading,
//! calibrated `P("yes")` scores in `[0.0, 1.0]`, 120s idle eviction, and memory-pressure drop hook.
//!
//! Reranking strictly executes neural cross-encoders and NEVER silently degrades to lexical overlap.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use fastembed::{QWEN3_RERANKER_DEFAULT_INSTRUCTION, Qwen3Reranker};
use kb_core::{KbError, KbResult, PolicyConfig, TierAConfig};
use tokio_util::sync::CancellationToken;

use crate::common::{RerankCandidate, RerankScore, cmp_score_desc};
use crate::embedder_candle::select_candle_device;
use crate::idle_slot::IdleModelSlot;

/// Internal pluggable backend implemented by `fastembed::Qwen3Reranker` in production
/// and deterministic mock scorers in unit tests.
pub trait CandleRerankBackend: Send + Sync + 'static {
    fn score_batch(
        &self,
        instruction: Option<&str>,
        query: &str,
        documents: &[String],
    ) -> KbResult<Vec<f32>>;
    fn device_label(&self) -> &'static str;
}

struct FastembedQwen3RerankBackend {
    model: Qwen3Reranker,
    device_label: &'static str,
}

impl CandleRerankBackend for FastembedQwen3RerankBackend {
    fn score_batch(
        &self,
        instruction: Option<&str>,
        query: &str,
        documents: &[String],
    ) -> KbResult<Vec<f32>> {
        self.model
            .score(instruction, query, documents)
            .map_err(|e| KbError::Internal(format!("candle Qwen3 rerank failed: {e}")))
    }

    fn device_label(&self) -> &'static str {
        self.device_label
    }
}

/// Factory closure producing a loaded [`CandleRerankBackend`] on demand.
pub type CandleRerankFactory =
    Arc<dyn Fn(&TierAConfig) -> KbResult<Arc<dyn CandleRerankBackend>> + Send + Sync>;

fn default_qwen3_rerank_factory() -> CandleRerankFactory {
    Arc::new(|cfg: &TierAConfig| {
        let choice = select_candle_device(cfg.prefer_metal);
        tracing::info!(
            model = %cfg.rerank_model,
            device = choice.label,
            max_length = cfg.max_length,
            "lazy-loading Tier A Qwen3 reranker via fastembed Candle"
        );
        let model = Qwen3Reranker::from_hf(
            &cfg.rerank_model,
            &choice.device,
            choice.dtype,
            cfg.max_length.max(256),
        )
        .map_err(|e| {
            KbError::Internal(format!(
                "failed to load Candle Qwen3 reranker `{}` on {}: {e}",
                cfg.rerank_model, choice.label
            ))
        })?;
        Ok(Arc::new(FastembedQwen3RerankBackend {
            model,
            device_label: choice.label,
        }) as Arc<dyn CandleRerankBackend>)
    })
}

/// Tier A in-process `fastembed` v7 Candle/Metal Qwen3 reranker with lazy loading and idle eviction.
#[derive(Clone)]
pub struct CandleQwen3Reranker {
    config: TierAConfig,
    policy: PolicyConfig,
    instruction: String,
    slot: IdleModelSlot<dyn CandleRerankBackend>,
    factory: CandleRerankFactory,
}

impl fmt::Debug for CandleQwen3Reranker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CandleQwen3Reranker")
            .field("model", &self.config.rerank_model)
            .field("prefer_metal", &self.config.prefer_metal)
            .field("idle_eviction_secs", &self.config.idle_eviction_secs)
            .field("is_loaded", &self.is_loaded())
            .finish()
    }
}

impl CandleQwen3Reranker {
    /// Construct a lazy-loaded Tier A Qwen3 reranker (does NOT load weights until first call).
    /// Enforces `PolicyConfig::validate_model_license` fail-closed.
    pub fn new(config: TierAConfig, policy: PolicyConfig) -> KbResult<Self> {
        Self::with_factory(config, policy, default_qwen3_rerank_factory())
    }

    /// Construct with a custom backend factory (for deterministic lifecycle & calibration tests).
    pub fn with_factory(
        config: TierAConfig,
        policy: PolicyConfig,
        factory: CandleRerankFactory,
    ) -> KbResult<Self> {
        policy.validate_model_license(&config.rerank_model)?;
        let idle = Duration::from_secs(config.idle_eviction_secs);
        let slot = IdleModelSlot::new(format!("tier_a_rerank:{}", config.rerank_model), idle);
        Ok(Self {
            config,
            policy,
            instruction: QWEN3_RERANKER_DEFAULT_INSTRUCTION.to_string(),
            slot,
            factory,
        })
    }

    pub fn with_instruction(mut self, instruction: impl Into<String>) -> Self {
        let instr = instruction.into();
        if !instr.trim().is_empty() {
            self.instruction = instr;
        }
        self
    }

    pub fn config(&self) -> &TierAConfig {
        &self.config
    }

    pub fn model_id(&self) -> &str {
        &self.config.rerank_model
    }

    pub fn instruction(&self) -> &str {
        &self.instruction
    }

    pub fn is_loaded(&self) -> bool {
        self.slot.is_loaded()
    }

    pub fn load_count(&self) -> u64 {
        self.slot.load_count()
    }

    pub fn eviction_count(&self) -> u64 {
        self.slot.eviction_count()
    }

    pub fn set_idle_eviction(&self, timeout: Duration) {
        self.slot.set_idle_eviction(timeout);
    }

    pub fn evict_if_idle(&self) -> bool {
        self.slot.evict_if_idle()
    }

    pub fn evict_now(&self) -> bool {
        self.slot.evict_now()
    }

    pub fn on_memory_pressure(&self) -> bool {
        self.slot.on_memory_pressure()
    }

    pub fn spawn_idle_reaper(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        self.slot.spawn_idle_reaper(cancel)
    }

    /// Return calibrated `P("yes")` probabilities in `[0.0, 1.0]` aligned 1-to-1 with `documents`.
    pub async fn score_texts(&self, query: &str, documents: &[String]) -> KbResult<Vec<f32>> {
        self.policy
            .validate_model_license(&self.config.rerank_model)?;
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let factory = Arc::clone(&self.factory);
        let cfg_clone = self.config.clone();
        let guard = self.slot.get_or_load(move || factory(&cfg_clone)).await?;

        let model = Arc::clone(guard.model());
        let instruction = self.instruction.clone();
        let query_owned = query.to_string();
        let docs_owned = documents.to_vec();

        let scores = tokio::task::spawn_blocking(move || -> KbResult<Vec<f32>> {
            let raw = model.score_batch(Some(instruction.as_str()), &query_owned, &docs_owned)?;
            if raw.len() != docs_owned.len() {
                return Err(KbError::Internal(format!(
                    "candle reranker returned {} scores for {} documents",
                    raw.len(),
                    docs_owned.len()
                )));
            }
            let mut calibrated = Vec::with_capacity(raw.len());
            for score in raw {
                if !score.is_finite() {
                    return Err(KbError::Internal(
                        "candle reranker produced non-finite probability".into(),
                    ));
                }
                calibrated.push(score.clamp(0.0, 1.0));
            }
            Ok(calibrated)
        })
        .await
        .map_err(|e| KbError::Internal(format!("candle reranker worker panicked: {e}")))??;

        drop(guard);
        Ok(scores)
    }

    /// Rerank structured [`RerankCandidate`]s, returning scores sorted descending with stable
    /// index tie-breaking.
    pub async fn rerank(
        &self,
        query: &str,
        candidates: &[RerankCandidate],
    ) -> KbResult<Vec<RerankScore>> {
        self.policy
            .validate_model_license(&self.config.rerank_model)?;
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let docs: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        let probs = self.score_texts(query, &docs).await?;

        let mut indexed: Vec<(usize, RerankScore)> = candidates
            .iter()
            .zip(probs)
            .enumerate()
            .map(|(idx, (cand, score))| {
                (
                    idx,
                    RerankScore {
                        chunk_id: cand.chunk_id.clone(),
                        score,
                        from_cloud: false,
                    },
                )
            })
            .collect();
        indexed.sort_by(|(idx_a, a), (idx_b, b)| {
            cmp_score_desc(a.score, b.score).then_with(|| idx_a.cmp(idx_b))
        });
        Ok(indexed.into_iter().map(|(_, s)| s).collect())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use kb_core::{DocStatus, PrivacyLevel, TrustTier};

    use super::*;

    struct MockCandleRerankBackend {
        dropped: Arc<AtomicBool>,
    }

    impl Drop for MockCandleRerankBackend {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleRerankBackend for MockCandleRerankBackend {
        fn score_batch(
            &self,
            instruction: Option<&str>,
            query: &str,
            documents: &[String],
        ) -> KbResult<Vec<f32>> {
            assert_eq!(instruction, Some(QWEN3_RERANKER_DEFAULT_INSTRUCTION));
            Ok(documents
                .iter()
                .map(|doc| {
                    if doc
                        .to_ascii_lowercase()
                        .contains(&query.to_ascii_lowercase())
                    {
                        0.91
                    } else {
                        0.12
                    }
                })
                .collect())
        }

        fn device_label(&self) -> &'static str {
            "mock-metal-bf16"
        }
    }

    #[tokio::test]
    async fn candle_reranker_scores_in_unit_interval_and_idle_evicts() {
        let dropped = Arc::new(AtomicBool::new(false));
        let d = Arc::clone(&dropped);
        let factory: CandleRerankFactory = Arc::new(move |_| {
            Ok(Arc::new(MockCandleRerankBackend {
                dropped: Arc::clone(&d),
            }))
        });

        let reranker = CandleQwen3Reranker::with_factory(
            TierAConfig::default(),
            PolicyConfig::default(),
            factory,
        )
        .unwrap();
        reranker.set_idle_eviction(Duration::from_millis(50));
        assert!(!reranker.is_loaded());

        let cands = vec![
            RerankCandidate {
                chunk_id: "c1".into(),
                doc_id: "d1".into(),
                rel_path: "wiki/other.md".into(),
                section_path: "# Other".into(),
                text: "Unrelated prose about gardening.".into(),
                prior_score: 0.5,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
            RerankCandidate {
                chunk_id: "c2".into(),
                doc_id: "d2".into(),
                rel_path: "wiki/outbox.md".into(),
                section_path: "# Outbox".into(),
                text: "Standalone lance_outbox prevents cascade delete races.".into(),
                prior_score: 0.4,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
        ];

        let scores = reranker.rerank("lance_outbox", &cands).await.unwrap();
        assert!(reranker.is_loaded());
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].chunk_id, "c2");
        assert!((0.0..=1.0).contains(&scores[0].score));
        assert!((0.0..=1.0).contains(&scores[1].score));
        assert!(scores[0].score > scores[1].score);
        assert!(!scores[0].from_cloud);

        tokio::time::sleep(Duration::from_millis(75)).await;
        assert!(reranker.evict_if_idle());
        assert!(!reranker.is_loaded());
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn candle_reranker_blocks_non_commercial_models() {
        let cfg = TierAConfig {
            rerank_model: "jinaai/jina-reranker-v3.5".into(),
            ..Default::default()
        };
        let err = CandleQwen3Reranker::new(cfg, PolicyConfig::default()).unwrap_err();
        assert_eq!(err.code(), "POLICY_LICENSE_BLOCKED");
    }
}
