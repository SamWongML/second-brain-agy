//! Tier A in-process `fastembed-rs` v7 Candle/Metal Qwen3 embedder with lazy loading,
//! MRL truncation, 120s idle eviction, and macOS memory-pressure drop hook.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use candle_core::{DType, Device};
use fastembed::Qwen3TextEmbedding;
use kb_core::{
    KbError, KbResult, PolicyConfig, TierAConfig, derive_embedding_space_id, is_banned_fp16_model,
};
use tokio_util::sync::CancellationToken;

use crate::common::{EmbedOutcome, finalize_mrl_vector, format_qwen3_query};
use crate::idle_slot::IdleModelSlot;

/// Selected Candle execution device & tensor dtype for Tier A inference.
#[derive(Debug, Clone)]
pub struct CandleDeviceChoice {
    pub device: Device,
    pub dtype: DType,
    pub label: &'static str,
}

impl CandleDeviceChoice {
    pub fn is_metal(&self) -> bool {
        self.device.is_metal()
    }
}

/// Select macOS Metal GPU (`Device::new_metal(0)` + `DType::BF16`) when `prefer_metal` is true
/// and Metal initializes cleanly, falling back to `Device::Cpu` + `DType::F32` otherwise.
pub fn select_candle_device(prefer_metal: bool) -> CandleDeviceChoice {
    #[cfg(target_os = "macos")]
    {
        if prefer_metal {
            match Device::new_metal(0) {
                Ok(device) => {
                    return CandleDeviceChoice {
                        device,
                        dtype: DType::BF16,
                        label: "metal-bf16",
                    };
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "macOS Metal device unavailable; falling back to Candle CPU F32"
                    );
                }
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = prefer_metal;
    }
    CandleDeviceChoice {
        device: Device::Cpu,
        dtype: DType::F32,
        label: "cpu-f32",
    }
}

/// Internal pluggable backend implemented by `fastembed::Qwen3TextEmbedding` in production
/// and deterministic mock models in unit tests.
pub trait CandleEmbedBackend: Send + Sync + 'static {
    fn embed_batch(&self, texts: &[String]) -> KbResult<Vec<Vec<f32>>>;
    fn device_label(&self) -> &'static str;
}

struct FastembedQwen3EmbedBackend {
    model: Qwen3TextEmbedding,
    device_label: &'static str,
}

impl CandleEmbedBackend for FastembedQwen3EmbedBackend {
    fn embed_batch(&self, texts: &[String]) -> KbResult<Vec<Vec<f32>>> {
        self.model
            .embed(texts)
            .map_err(|e| KbError::Internal(format!("candle Qwen3 embed failed: {e}")))
    }

    fn device_label(&self) -> &'static str {
        self.device_label
    }
}

/// Factory closure producing a loaded [`CandleEmbedBackend`] on demand.
pub type CandleEmbedFactory =
    Arc<dyn Fn(&TierAConfig) -> KbResult<Arc<dyn CandleEmbedBackend>> + Send + Sync>;

fn default_qwen3_embed_factory() -> CandleEmbedFactory {
    Arc::new(|cfg: &TierAConfig| {
        let choice = select_candle_device(cfg.prefer_metal);
        tracing::info!(
            model = %cfg.embed_model,
            device = choice.label,
            mrl_dim = cfg.mrl_dim,
            max_length = cfg.max_length,
            "lazy-loading Tier A Qwen3 embedder via fastembed Candle"
        );
        let loaded = Qwen3TextEmbedding::from_hf(
            &cfg.embed_model,
            &choice.device,
            choice.dtype,
            cfg.max_length.max(128),
        )
        .map_err(|e| {
            KbError::Internal(format!(
                "failed to load Candle Qwen3 embedder `{}` on {}: {e}",
                cfg.embed_model, choice.label
            ))
        })?;
        let model = loaded.with_output_dim(cfg.mrl_dim.max(1)).map_err(|e| {
            KbError::BadRequest(format!(
                "invalid mrl_dim {} for `{}`: {e}",
                cfg.mrl_dim, cfg.embed_model
            ))
        })?;
        Ok(Arc::new(FastembedQwen3EmbedBackend {
            model,
            device_label: choice.label,
        }) as Arc<dyn CandleEmbedBackend>)
    })
}

/// Tier A in-process `fastembed` v7 Candle/Metal Qwen3 embedder with lazy loading and idle eviction.
#[derive(Clone)]
pub struct CandleQwen3Embedder {
    config: TierAConfig,
    policy: PolicyConfig,
    slot: IdleModelSlot<dyn CandleEmbedBackend>,
    factory: CandleEmbedFactory,
}

impl fmt::Debug for CandleQwen3Embedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CandleQwen3Embedder")
            .field("model", &self.config.embed_model)
            .field("mrl_dim", &self.config.mrl_dim)
            .field("prefer_metal", &self.config.prefer_metal)
            .field("idle_eviction_secs", &self.config.idle_eviction_secs)
            .field("is_loaded", &self.is_loaded())
            .finish()
    }
}

impl CandleQwen3Embedder {
    /// Construct a lazy-loaded Tier A Qwen3 embedder (does NOT load weights until first embed).
    /// Enforces `PolicyConfig::validate_model_license` and banned-FP16 guards fail-closed.
    pub fn new(config: TierAConfig, policy: PolicyConfig) -> KbResult<Self> {
        Self::with_factory(config, policy, default_qwen3_embed_factory())
    }

    /// Construct with a custom backend factory (used for deterministic lifecycle & MRL tests).
    pub fn with_factory(
        config: TierAConfig,
        policy: PolicyConfig,
        factory: CandleEmbedFactory,
    ) -> KbResult<Self> {
        policy.validate_model_license(&config.embed_model)?;
        if is_banned_fp16_model(&config.embed_model) {
            return Err(KbError::Fp16Banned {
                model: config.embed_model,
            });
        }
        if config.mrl_dim == 0 {
            return Err(KbError::BadRequest(
                "tier_a.mrl_dim must be >= 1".to_string(),
            ));
        }
        let idle = Duration::from_secs(config.idle_eviction_secs);
        let slot = IdleModelSlot::new(format!("tier_a_embed:{}", config.embed_model), idle);
        Ok(Self {
            config,
            policy,
            slot,
            factory,
        })
    }

    pub fn config(&self) -> &TierAConfig {
        &self.config
    }

    pub fn model_id(&self) -> &str {
        &self.config.embed_model
    }

    pub fn mrl_dim(&self) -> usize {
        self.config.mrl_dim
    }

    pub fn embedding_space_id(&self) -> String {
        derive_embedding_space_id(&self.config.embed_model, self.config.mrl_dim)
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

    /// Embed a batch of texts, applying Qwen3 asymmetric query formatting when `is_query == true`.
    pub async fn embed(&self, texts: &[String], is_query: bool) -> KbResult<Vec<Vec<f32>>> {
        self.policy
            .validate_model_license(&self.config.embed_model)?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let prepared: Vec<String> = if is_query
            && self
                .config
                .embed_model
                .to_ascii_lowercase()
                .contains("qwen3")
        {
            texts.iter().map(|t| format_qwen3_query(t)).collect()
        } else {
            texts.to_vec()
        };

        let factory = Arc::clone(&self.factory);
        let cfg_clone = self.config.clone();
        let guard = self.slot.get_or_load(move || factory(&cfg_clone)).await?;

        let model = Arc::clone(guard.model());
        let batch_size = self.config.batch_size.max(1);
        let target_dim = self.config.mrl_dim;

        let vectors = tokio::task::spawn_blocking(move || -> KbResult<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(prepared.len());
            for chunk in prepared.chunks(batch_size) {
                let raw_batch = model.embed_batch(chunk)?;
                if raw_batch.len() != chunk.len() {
                    return Err(KbError::Internal(format!(
                        "candle embedder returned {} vectors for {} inputs",
                        raw_batch.len(),
                        chunk.len()
                    )));
                }
                for raw in raw_batch {
                    out.push(finalize_mrl_vector(&raw, target_dim)?);
                }
            }
            Ok(out)
        })
        .await
        .map_err(|e| KbError::Internal(format!("candle embed worker panicked: {e}")))??;

        // Keep guard alive until blocking inference finishes so active_ops stays > 0.
        drop(guard);
        Ok(vectors)
    }

    /// Embed a single query string with Qwen3 query instruction formatting.
    pub async fn embed_query(&self, query: &str) -> KbResult<Vec<f32>> {
        let mut vecs = self.embed(&[query.to_string()], true).await?;
        vecs.pop()
            .ok_or_else(|| KbError::Internal("embed_query produced empty result".into()))
    }

    /// Embed a batch of document chunks (no query instruction prefix).
    pub async fn embed_documents(&self, documents: &[String]) -> KbResult<Vec<Vec<f32>>> {
        self.embed(documents, false).await
    }

    /// Embed with an explicit timeout budget, returning [`EmbedOutcome::WarmingTimeout`] if cold
    /// load/inference exceeds `timeout`.
    pub async fn embed_with_timeout(
        &self,
        texts: &[String],
        is_query: bool,
        timeout: Duration,
    ) -> KbResult<EmbedOutcome> {
        self.policy
            .validate_model_license(&self.config.embed_model)?;
        if texts.is_empty() {
            return Ok(EmbedOutcome::Ready(Vec::new()));
        }
        match tokio::time::timeout(timeout, self.embed(texts, is_query)).await {
            Ok(Ok(vecs)) => Ok(EmbedOutcome::Ready(vecs)),
            Ok(Err(err)) => match err {
                KbError::LicenseBlocked { .. }
                | KbError::Fp16Banned { .. }
                | KbError::EmbedderNan => Err(err),
                other => Ok(EmbedOutcome::Unavailable {
                    code: "candle_embed_error",
                    detail: other.to_string(),
                }),
            },
            Err(_) => Ok(EmbedOutcome::WarmingTimeout),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::common::DeterministicHashEmbedder;

    struct MockCandleEmbedBackend {
        dim: usize,
        dropped: Arc<AtomicBool>,
        seen_inputs: Arc<parking_lot::Mutex<Vec<String>>>,
    }

    impl Drop for MockCandleEmbedBackend {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleEmbedBackend for MockCandleEmbedBackend {
        fn embed_batch(&self, texts: &[String]) -> KbResult<Vec<Vec<f32>>> {
            self.seen_inputs.lock().extend(texts.iter().cloned());
            let hash = DeterministicHashEmbedder::new(self.dim);
            Ok(hash.embed_batch(texts, self.dim))
        }

        fn device_label(&self) -> &'static str {
            "mock-metal-bf16"
        }
    }

    #[test]
    fn device_selection_prefers_metal_on_macos_and_supports_cpu_fallback() {
        let cpu = select_candle_device(false);
        assert!(!cpu.is_metal());
        assert_eq!(cpu.dtype, DType::F32);
        assert_eq!(cpu.label, "cpu-f32");

        let auto = select_candle_device(true);
        #[cfg(target_os = "macos")]
        {
            if auto.is_metal() {
                assert_eq!(auto.dtype, DType::BF16);
                assert_eq!(auto.label, "metal-bf16");
            } else {
                assert_eq!(auto.dtype, DType::F32);
                assert_eq!(auto.label, "cpu-f32");
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(!auto.is_metal());
            assert_eq!(auto.dtype, DType::F32);
        }
    }

    #[tokio::test]
    async fn candle_embedder_lazy_loads_formats_queries_and_evicts_after_50ms() {
        let dropped = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let loads = Arc::new(AtomicUsize::new(0));

        let d = Arc::clone(&dropped);
        let s = Arc::clone(&seen);
        let l = Arc::clone(&loads);
        let factory: CandleEmbedFactory = Arc::new(move |cfg| {
            l.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(MockCandleEmbedBackend {
                dim: cfg.mrl_dim + 64, // wider raw dim to verify MRL truncation
                dropped: Arc::clone(&d),
                seen_inputs: Arc::clone(&s),
            }))
        });

        let cfg = TierAConfig {
            mrl_dim: 64,
            idle_eviction_secs: 120,
            ..Default::default()
        };
        let embedder =
            CandleQwen3Embedder::with_factory(cfg, PolicyConfig::default(), factory).unwrap();
        embedder.set_idle_eviction(Duration::from_millis(50));

        assert!(!embedder.is_loaded());
        assert_eq!(embedder.embedding_space_id(), "qwen3_06b_mrl64");

        let q = embedder
            .embed_query("how does outbox replay work")
            .await
            .unwrap();
        assert!(embedder.is_loaded());
        assert_eq!(q.len(), 64);
        let norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
        assert!(seen.lock()[0].starts_with("Instruct:"));

        let docs = embedder
            .embed_documents(&["standalone lance_outbox table".to_string()])
            .await
            .unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].len(), 64);
        assert_eq!(seen.lock()[1], "standalone lance_outbox table");
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        // Wait >50ms -> idle eviction drops backend weights
        tokio::time::sleep(Duration::from_millis(75)).await;
        assert!(embedder.evict_if_idle());
        assert!(!embedder.is_loaded());
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(embedder.eviction_count(), 1);
    }

    #[test]
    fn candle_embedder_enforces_license_gate_fail_closed() {
        let cfg = TierAConfig {
            embed_model: "jinaai/jina-embeddings-v4".to_string(),
            ..Default::default()
        };
        let err = CandleQwen3Embedder::new(cfg, PolicyConfig::default()).unwrap_err();
        assert_eq!(err.code(), "POLICY_LICENSE_BLOCKED");

        let colqwen = TierAConfig {
            embed_model: "vidore/colqwen2.5-v0.2".to_string(),
            ..Default::default()
        };
        let err2 = CandleQwen3Embedder::new(colqwen, PolicyConfig::default()).unwrap_err();
        assert_eq!(err2.code(), "POLICY_LICENSE_BLOCKED");
    }
}
