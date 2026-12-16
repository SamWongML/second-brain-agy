//! Fail-closed commercial-safe license gate and 3-tier privacy-partitioned inference router
//! (ADR-004: Tier A Candle/Metal, Tier B MLX sidecar, Tier C Voyage HTTP/2).
//!
//! Security & license invariants:
//! 1. **Fail-closed license gate:** `PolicyConfig::validate_model_license` and
//!    `PolicyConfig::validate_etl_license` are enforced at construction AND before EVERY embedder,
//!    reranker, sidecar MLX, and sidecar ETL request.
//! 2. **Strict `local_only` zero-egress barrier:** Any `PrivacyLevel::LocalOnly` input OR path
//!    matched by `.kb/local_only.ignore` is forced to local Tier A/B and NEVER reaches Tier C
//!    Voyage HTTP/2.
//! 3. **Zero silent lexical fallback:** Neural rerankers NEVER silently degrade to lexical overlap.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arc_swap::ArcSwap;
use kb_core::{
    InferenceConfig, InferenceTier, KbConfig, KbError, KbResult, LocalOnlyPrivacyFence,
    PolicyConfig, PrivacyLevel, SpendLedger, TierAConfig, VoyageProfile, derive_embedding_space_id,
};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;

use crate::cloud_util::{
    EffectivePrivacyFence, infer_vault_root_from_ignore_path, load_effective_privacy_fence,
};
use crate::cloud_voyage::{VoyageClient, VoyageContextDocument, VoyageEmbedItem, VoyageInputType};
use crate::common::{
    DeterministicHashEmbedder, EmbedTask, RerankCandidate, RerankOutcome, RerankScore,
    RoutedEmbedding, cmp_score_desc,
};
use crate::embedder_candle::CandleQwen3Embedder;
use crate::reranker_local::CandleQwen3Reranker;
use crate::sidecar_client::{
    CrawlUrlResult, ParseDocumentRequest, ParsedDocumentResult, SidecarClient,
};

/// Privacy-partitioned 3-tier embedding router (Tier A Candle/Metal, Tier B MLX sidecar,
/// Tier C Voyage HTTP/2, plus optional offline deterministic hash mode for tests/benches).
#[derive(Clone)]
pub struct EmbedderRouter {
    inference: InferenceConfig,
    policy: PolicyConfig,
    shared_privacy_fence: Option<Arc<ArcSwap<LocalOnlyPrivacyFence>>>,
    privacy_fence: LocalOnlyPrivacyFence,
    privacy_fence_path: Option<PathBuf>,
    vault_root: Option<PathBuf>,
    tier_a: Arc<CandleQwen3Embedder>,
    tier_b: Option<SidecarClient>,
    tier_c: Option<VoyageClient>,
    offline_deterministic: Option<Arc<DeterministicHashEmbedder>>,
}

impl std::fmt::Debug for EmbedderRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedderRouter")
            .field("active_tier", &self.inference.active_tier)
            .field("tier_a", &self.tier_a)
            .field("tier_b_present", &self.tier_b.is_some())
            .field("tier_c_present", &self.tier_c.is_some())
            .field("shared_privacy_fence", &self.shared_privacy_fence.is_some())
            .field(
                "offline_deterministic",
                &self.offline_deterministic.is_some(),
            )
            .finish()
    }
}

impl EmbedderRouter {
    /// Construct a 3-tier embedding router, validating all configured model licenses fail-closed.
    pub fn new(
        inference: InferenceConfig,
        policy: PolicyConfig,
        tier_a: Arc<CandleQwen3Embedder>,
        tier_b: Option<SidecarClient>,
        tier_c: Option<VoyageClient>,
    ) -> KbResult<Self> {
        validate_inference_embed_licenses(&inference, &policy)?;
        Ok(Self {
            inference,
            policy,
            shared_privacy_fence: None,
            privacy_fence: LocalOnlyPrivacyFence::builtin_defaults(),
            privacy_fence_path: None,
            vault_root: None,
            tier_a,
            tier_b,
            tier_c,
            offline_deterministic: None,
        })
    }

    /// Construct an offline deterministic hash router for unit/integration tests and benchmarks.
    pub fn offline_deterministic(dim: usize, policy: PolicyConfig) -> KbResult<Self> {
        let mut inference = InferenceConfig::default();
        inference.tier_a.mrl_dim = dim.max(16);
        let tier_a = Arc::new(CandleQwen3Embedder::new(
            inference.tier_a.clone(),
            policy.clone(),
        )?);
        let mut router = Self::new(inference, policy, tier_a, None, None)?;
        router.offline_deterministic = Some(Arc::new(DeterministicHashEmbedder::new(dim)));
        Ok(router)
    }

    pub fn with_offline_deterministic(mut self, embedder: Arc<DeterministicHashEmbedder>) -> Self {
        self.offline_deterministic = Some(embedder);
        self
    }

    /// Attach a lock-free shared `ArcSwap<LocalOnlyPrivacyFence>` so routing and Tier C guards
    /// snapshot live privacy updates with zero disk I/O.
    pub fn with_shared_privacy_fence(mut self, fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>) -> Self {
        if let Some(tier_c) = self.tier_c.take() {
            self.tier_c = Some(tier_c.with_shared_privacy_fence(Arc::clone(&fence)));
        }
        self.shared_privacy_fence = Some(fence);
        self
    }

    pub fn with_privacy_fence(mut self, fence: LocalOnlyPrivacyFence) -> Self {
        self.shared_privacy_fence = None;
        self.privacy_fence = fence;
        self
    }

    pub fn with_vault_privacy_fence(mut self, vault_root: PathBuf, ignore_path: PathBuf) -> Self {
        self.shared_privacy_fence = None;
        self.vault_root = Some(vault_root);
        self.privacy_fence_path = Some(ignore_path);
        self
    }

    pub fn with_privacy_fence_path(mut self, path: PathBuf) -> Self {
        self.shared_privacy_fence = None;
        if self.vault_root.is_none()
            && let Some(inferred) = infer_vault_root_from_ignore_path(&path)
        {
            self.vault_root = Some(inferred);
        }
        self.privacy_fence_path = Some(path);
        self
    }

    pub fn tier_a(&self) -> &Arc<CandleQwen3Embedder> {
        &self.tier_a
    }

    pub fn inference_config(&self) -> &InferenceConfig {
        &self.inference
    }

    pub fn policy(&self) -> &PolicyConfig {
        &self.policy
    }

    fn effective_privacy_fence(&self) -> EffectivePrivacyFence<'_> {
        load_effective_privacy_fence(
            self.shared_privacy_fence.as_ref(),
            &self.privacy_fence,
            self.privacy_fence_path.as_deref(),
            self.vault_root.as_deref(),
        )
    }

    /// Compute effective privacy (fail-closed to `LocalOnly` if ignore file has invalid globs).
    pub fn effective_privacy(
        &self,
        rel_path: Option<&str>,
        declared: PrivacyLevel,
    ) -> PrivacyLevel {
        if declared == PrivacyLevel::LocalOnly {
            return PrivacyLevel::LocalOnly;
        }
        let fence = self.effective_privacy_fence();
        if !fence.invalid_patterns().is_empty() {
            return PrivacyLevel::LocalOnly;
        }
        if let Some(path) = rel_path {
            fence.effective_privacy(path, declared)
        } else {
            declared
        }
    }

    /// Determine which inference tier will serve an embedding request under privacy & config rules.
    pub fn resolve_tier(
        &self,
        privacy: PrivacyLevel,
        rel_path: Option<&str>,
        is_query: bool,
    ) -> InferenceTier {
        if self.offline_deterministic.is_some() {
            return InferenceTier::TierALocalCandle;
        }
        let eff_privacy = self.effective_privacy(rel_path, privacy);
        let sidecar_ready = self.tier_b.as_ref().is_some_and(SidecarClient::is_enabled);

        if eff_privacy == PrivacyLevel::LocalOnly {
            // LocalOnly NEVER leaves the machine -> strictly Tier B local or Tier A local.
            if self.inference.active_tier == InferenceTier::TierCVoyageHybrid
                && self.inference.tier_c.profile == VoyageProfile::UnifiedAsymmetric
                && self.inference.tier_b.local_query_model.is_some()
                && sidecar_ready
            {
                return InferenceTier::TierBMlxSidecar;
            }
            if (self.inference.active_tier == InferenceTier::TierBMlxSidecar
                || self.inference.tier_b.enabled)
                && sidecar_ready
            {
                return InferenceTier::TierBMlxSidecar;
            }
            return InferenceTier::TierALocalCandle;
        }

        match self.inference.active_tier {
            InferenceTier::TierALocalCandle => InferenceTier::TierALocalCandle,
            InferenceTier::TierBMlxSidecar => {
                if sidecar_ready {
                    InferenceTier::TierBMlxSidecar
                } else {
                    InferenceTier::TierALocalCandle
                }
            }
            InferenceTier::TierCVoyageHybrid => {
                if self.inference.tier_c.profile == VoyageProfile::UnifiedAsymmetric
                    && is_query
                    && self.inference.tier_b.local_query_model.is_some()
                    && sidecar_ready
                {
                    // Moonshot #1: zero-egress local query embedding in shared voyage4 space
                    InferenceTier::TierBMlxSidecar
                } else if self.inference.tier_c.enabled && self.tier_c.is_some() {
                    InferenceTier::TierCVoyageHybrid
                } else if self.inference.tier_b.enabled && sidecar_ready {
                    InferenceTier::TierBMlxSidecar
                } else {
                    InferenceTier::TierALocalCandle
                }
            }
        }
    }

    /// Return the active LanceDB `embedding_space_id` for a given privacy level.
    pub fn active_embedding_space_id(&self, privacy: PrivacyLevel) -> String {
        if let Some(ref det) = self.offline_deterministic {
            return det.embedding_space_id();
        }
        if privacy == PrivacyLevel::LocalOnly {
            self.inference.local_only_embedding_space_id()
        } else {
            self.inference.effective_embedding_space_id()
        }
    }

    /// Embed texts across Tier A / B / C with fail-closed license & `local_only` privacy routing.
    pub async fn embed_texts(
        &self,
        texts: &[String],
        is_query: bool,
        privacy: PrivacyLevel,
        rel_path: Option<&str>,
    ) -> KbResult<RoutedEmbedding> {
        if let Some(ref det) = self.offline_deterministic {
            let vectors = det.embed_batch(texts, det.dim());
            return Ok(RoutedEmbedding {
                vectors,
                model: det.model_id().to_string(),
                tier: InferenceTier::TierALocalCandle,
                embedding_space_id: det.embedding_space_id(),
            });
        }

        let eff_privacy = self.effective_privacy(rel_path, privacy);
        let target_tier = self.resolve_tier(eff_privacy, rel_path, is_query);

        match target_tier {
            InferenceTier::TierCVoyageHybrid => {
                debug_assert_ne!(eff_privacy, PrivacyLevel::LocalOnly);
                let client = self.tier_c.as_ref().ok_or_else(|| {
                    KbError::BadRequest("Tier C VoyageClient is not configured".to_string())
                })?;
                let model = match self.inference.tier_c.profile {
                    VoyageProfile::UnifiedAsymmetric => self.inference.tier_c.embed_model.as_str(),
                    VoyageProfile::ContextualIsolated => {
                        self.inference.tier_c.context_embed_model.as_str()
                    }
                };
                self.policy.validate_model_license(model)?;

                let input_type = if is_query {
                    VoyageInputType::Query
                } else {
                    VoyageInputType::Document
                };
                if self.inference.tier_c.profile == VoyageProfile::ContextualIsolated {
                    let docs = vec![VoyageContextDocument {
                        chunks: texts.to_vec(),
                        privacy: eff_privacy,
                        rel_path: rel_path.map(str::to_string),
                    }];
                    let res = client
                        .embed_contextualized(
                            &docs,
                            input_type,
                            Some(self.inference.tier_c.mrl_dim),
                            Some(model),
                        )
                        .await?;
                    let vectors = res.document_vectors.into_iter().next().unwrap_or_default();
                    let space =
                        derive_embedding_space_id(&res.model, self.inference.tier_c.mrl_dim);
                    Ok(RoutedEmbedding {
                        vectors,
                        model: res.model,
                        tier: InferenceTier::TierCVoyageHybrid,
                        embedding_space_id: space,
                    })
                } else {
                    let items: Vec<VoyageEmbedItem> = texts
                        .iter()
                        .map(|t| VoyageEmbedItem {
                            text: t.clone(),
                            privacy: eff_privacy,
                            rel_path: rel_path.map(str::to_string),
                        })
                        .collect();
                    let res = client
                        .embed(
                            &items,
                            input_type,
                            Some(self.inference.tier_c.mrl_dim),
                            Some(model),
                        )
                        .await?;
                    let space =
                        derive_embedding_space_id(&res.model, self.inference.tier_c.mrl_dim);
                    Ok(RoutedEmbedding {
                        vectors: res.vectors,
                        model: res.model,
                        tier: InferenceTier::TierCVoyageHybrid,
                        embedding_space_id: space,
                    })
                }
            }
            InferenceTier::TierBMlxSidecar => {
                let sidecar = self.tier_b.as_ref().ok_or_else(|| {
                    KbError::BadRequest("Tier B SidecarClient is not configured".to_string())
                })?;
                let (model, dim) = if self.inference.active_tier == InferenceTier::TierCVoyageHybrid
                    && self.inference.tier_c.profile == VoyageProfile::UnifiedAsymmetric
                    && let Some(ref local_q) = self.inference.tier_b.local_query_model
                {
                    (local_q.as_str(), self.inference.tier_c.mrl_dim)
                } else {
                    (
                        self.inference.tier_b.embed_model.as_str(),
                        self.inference.tier_b.mrl_dim,
                    )
                };
                self.policy.validate_model_license(model)?;
                let resp = sidecar.embed(model, texts, Some(dim), is_query).await?;
                let space = derive_embedding_space_id(&resp.model, dim);
                Ok(RoutedEmbedding {
                    vectors: resp.vectors,
                    model: resp.model,
                    tier: InferenceTier::TierBMlxSidecar,
                    embedding_space_id: space,
                })
            }
            InferenceTier::TierALocalCandle => {
                self.policy.validate_model_license(self.tier_a.model_id())?;
                let vectors = self.tier_a.embed(texts, is_query).await?;
                Ok(RoutedEmbedding {
                    vectors,
                    model: self.tier_a.model_id().to_string(),
                    tier: InferenceTier::TierALocalCandle,
                    embedding_space_id: self.tier_a.embedding_space_id(),
                })
            }
        }
    }

    /// Embed grouped chunks belonging to one document (uses `voyage-context-3` under Profile C2
    /// for `Standard` docs, and routes strictly locally for `LocalOnly` docs).
    pub async fn embed_contextual_document(
        &self,
        chunks: &[String],
        privacy: PrivacyLevel,
        rel_path: Option<&str>,
    ) -> KbResult<RoutedEmbedding> {
        self.embed_texts(chunks, false, privacy, rel_path).await
    }

    /// Embed a structured [`EmbedTask`].
    pub async fn embed_task(
        &self,
        task: &EmbedTask<'_>,
        privacy: PrivacyLevel,
        rel_path: Option<&str>,
    ) -> KbResult<RoutedEmbedding> {
        self.embed_texts(&[task.format_text()], task.is_query(), privacy, rel_path)
            .await
    }

    /// Embed a search query with explicit privacy level.
    pub async fn embed_query(
        &self,
        query: &str,
        privacy: PrivacyLevel,
    ) -> KbResult<RoutedEmbedding> {
        self.embed_texts(&[query.to_string()], true, privacy, None)
            .await
    }

    pub fn evict_idle(&self) -> bool {
        self.tier_a.evict_if_idle()
    }

    pub fn evict_now(&self) -> bool {
        self.tier_a.evict_now()
    }

    pub fn on_memory_pressure(&self) -> bool {
        self.tier_a.on_memory_pressure()
    }
}

/// Privacy-partitioned 3-tier neural reranking router (Tier A Candle/Metal Qwen3-Reranker,
/// Tier B MLX sidecar Qwen3-Reranker, Tier C Voyage `rerank-2.5`).
///
/// NEVER silently degrades to lexical overlap.
#[derive(Clone)]
pub struct RerankerRouter {
    inference: InferenceConfig,
    policy: PolicyConfig,
    shared_privacy_fence: Option<Arc<ArcSwap<LocalOnlyPrivacyFence>>>,
    privacy_fence: LocalOnlyPrivacyFence,
    privacy_fence_path: Option<PathBuf>,
    vault_root: Option<PathBuf>,
    tier_a: Arc<CandleQwen3Reranker>,
    tier_b: Option<SidecarClient>,
    tier_c: Option<VoyageClient>,
}

impl std::fmt::Debug for RerankerRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RerankerRouter")
            .field("active_tier", &self.inference.active_tier)
            .field("tier_a", &self.tier_a)
            .field("tier_b_present", &self.tier_b.is_some())
            .field("tier_c_present", &self.tier_c.is_some())
            .field("shared_privacy_fence", &self.shared_privacy_fence.is_some())
            .finish()
    }
}

impl RerankerRouter {
    /// Construct a 3-tier neural reranker router, validating all configured model licenses fail-closed.
    pub fn new(
        inference: InferenceConfig,
        policy: PolicyConfig,
        tier_a: Arc<CandleQwen3Reranker>,
        tier_b: Option<SidecarClient>,
        tier_c: Option<VoyageClient>,
    ) -> KbResult<Self> {
        validate_inference_rerank_licenses(&inference, &policy)?;
        Ok(Self {
            inference,
            policy,
            shared_privacy_fence: None,
            privacy_fence: LocalOnlyPrivacyFence::builtin_defaults(),
            privacy_fence_path: None,
            vault_root: None,
            tier_a,
            tier_b,
            tier_c,
        })
    }

    /// Attach a lock-free shared `ArcSwap<LocalOnlyPrivacyFence>` so routing and Tier C guards
    /// snapshot live privacy updates with zero disk I/O.
    pub fn with_shared_privacy_fence(mut self, fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>) -> Self {
        if let Some(tier_c) = self.tier_c.take() {
            self.tier_c = Some(tier_c.with_shared_privacy_fence(Arc::clone(&fence)));
        }
        self.shared_privacy_fence = Some(fence);
        self
    }

    pub fn with_privacy_fence(mut self, fence: LocalOnlyPrivacyFence) -> Self {
        self.shared_privacy_fence = None;
        self.privacy_fence = fence;
        self
    }

    pub fn with_vault_privacy_fence(mut self, vault_root: PathBuf, ignore_path: PathBuf) -> Self {
        self.shared_privacy_fence = None;
        self.vault_root = Some(vault_root);
        self.privacy_fence_path = Some(ignore_path);
        self
    }

    pub fn with_privacy_fence_path(mut self, path: PathBuf) -> Self {
        self.shared_privacy_fence = None;
        if self.vault_root.is_none()
            && let Some(inferred) = infer_vault_root_from_ignore_path(&path)
        {
            self.vault_root = Some(inferred);
        }
        self.privacy_fence_path = Some(path);
        self
    }

    pub fn tier_a(&self) -> &Arc<CandleQwen3Reranker> {
        &self.tier_a
    }

    fn effective_privacy_fence(&self) -> EffectivePrivacyFence<'_> {
        load_effective_privacy_fence(
            self.shared_privacy_fence.as_ref(),
            &self.privacy_fence,
            self.privacy_fence_path.as_deref(),
            self.vault_root.as_deref(),
        )
    }

    /// True if the query OR any candidate requires local-only handling (zero cloud egress).
    pub fn requires_local_only(
        &self,
        query_privacy: PrivacyLevel,
        candidates: &[RerankCandidate],
    ) -> bool {
        if query_privacy == PrivacyLevel::LocalOnly {
            return true;
        }
        let fence = self.effective_privacy_fence();
        if !fence.invalid_patterns().is_empty() {
            return true;
        }
        candidates.iter().any(|c| {
            c.privacy == PrivacyLevel::LocalOnly
                || fence.effective_privacy(&c.rel_path, c.privacy) == PrivacyLevel::LocalOnly
        })
    }

    /// Determine which inference tier will serve a reranking batch under privacy & config rules.
    pub fn resolve_tier(
        &self,
        query_privacy: PrivacyLevel,
        candidates: &[RerankCandidate],
    ) -> InferenceTier {
        let sidecar_ready = self.tier_b.as_ref().is_some_and(SidecarClient::is_enabled);
        if self.requires_local_only(query_privacy, candidates) {
            return if (self.inference.active_tier == InferenceTier::TierBMlxSidecar
                || self.inference.tier_b.enabled)
                && sidecar_ready
            {
                InferenceTier::TierBMlxSidecar
            } else {
                InferenceTier::TierALocalCandle
            };
        }

        match self.inference.active_tier {
            InferenceTier::TierCVoyageHybrid => {
                if self.inference.tier_c.enabled && self.tier_c.is_some() {
                    InferenceTier::TierCVoyageHybrid
                } else if self.inference.tier_b.enabled && sidecar_ready {
                    InferenceTier::TierBMlxSidecar
                } else {
                    InferenceTier::TierALocalCandle
                }
            }
            InferenceTier::TierBMlxSidecar => {
                if sidecar_ready {
                    InferenceTier::TierBMlxSidecar
                } else {
                    InferenceTier::TierALocalCandle
                }
            }
            InferenceTier::TierALocalCandle => InferenceTier::TierALocalCandle,
        }
    }

    /// Strictly neural rerank across Tier A / B / C.
    ///
    /// - Any `local_only` query or candidate is forced to local Tier A/B (zero cloud egress).
    /// - If Tier C fails transiently or trips the spend cap, fails over to local neural Tier A/B
    ///   with explicit `degraded_reason`.
    /// - If no neural reranker succeeds, returns `Err(...)` — NEVER fabricates lexical scores!
    pub async fn rerank(
        &self,
        query: &str,
        query_privacy: PrivacyLevel,
        candidates: &[RerankCandidate],
        top_k: Option<usize>,
    ) -> KbResult<RerankOutcome> {
        if candidates.is_empty() {
            let tier = self.resolve_tier(query_privacy, candidates);
            return Ok(RerankOutcome {
                scores: Vec::new(),
                reranker: self.reranker_label_for_tier(tier),
                tier,
                degraded_reason: None,
            });
        }

        let target_tier = self.resolve_tier(query_privacy, candidates);
        match target_tier {
            InferenceTier::TierCVoyageHybrid => {
                let model = self.inference.tier_c.rerank_model.as_str();
                self.policy.validate_model_license(model)?;
                let client = self.tier_c.as_ref().ok_or_else(|| {
                    KbError::BadRequest("Tier C VoyageClient is not configured".to_string())
                })?;
                match client
                    .rerank(query, query_privacy, candidates, top_k, Some(model))
                    .await
                {
                    Ok(res) => Ok(RerankOutcome {
                        scores: res.scores,
                        reranker: format!("voyage:{}", res.model),
                        tier: InferenceTier::TierCVoyageHybrid,
                        degraded_reason: None,
                    }),
                    Err(KbError::LicenseBlocked { model }) => {
                        Err(KbError::LicenseBlocked { model })
                    }
                    Err(cloud_err) => {
                        tracing::warn!(
                            error = %cloud_err,
                            "Tier C Voyage rerank unavailable; failing over to local neural reranker"
                        );
                        let mut local = self.rerank_local(query, candidates, top_k).await?;
                        local.degraded_reason =
                            Some(format!("cloud_rerank_failover_local: {cloud_err}"));
                        Ok(local)
                    }
                }
            }
            InferenceTier::TierBMlxSidecar | InferenceTier::TierALocalCandle => {
                self.rerank_local(query, candidates, top_k).await
            }
        }
    }

    /// Neural rerank that reports runtime backend unavailability as structured
    /// `RerankOutcome { scores: vec![], degraded_reason: Some(...) }` instead of `Err`, while
    /// still failing closed on `LicenseBlocked` / `PrivacyBlocked` policy errors.
    ///
    /// NEVER produces fake lexical overlap scores!
    pub async fn rerank_or_degrade(
        &self,
        query: &str,
        query_privacy: PrivacyLevel,
        candidates: &[RerankCandidate],
        top_k: Option<usize>,
    ) -> KbResult<RerankOutcome> {
        let target_tier = self.resolve_tier(query_privacy, candidates);
        match self.rerank(query, query_privacy, candidates, top_k).await {
            Ok(outcome) => Ok(outcome),
            Err(err @ KbError::LicenseBlocked { .. })
            | Err(err @ KbError::PrivacyBlocked { .. }) => Err(err),
            Err(err) => Ok(RerankOutcome {
                scores: Vec::new(),
                reranker: "none".to_string(),
                tier: target_tier,
                degraded_reason: Some(format!("neural_reranker_unavailable: {err}")),
            }),
        }
    }

    async fn rerank_local(
        &self,
        query: &str,
        candidates: &[RerankCandidate],
        top_k: Option<usize>,
    ) -> KbResult<RerankOutcome> {
        let sidecar_ready = self.tier_b.as_ref().is_some_and(SidecarClient::is_enabled);
        if (self.inference.active_tier == InferenceTier::TierBMlxSidecar
            || self.inference.tier_b.enabled)
            && sidecar_ready
            && let Some(ref sidecar) = self.tier_b
        {
            let model = self.inference.tier_b.rerank_model.as_str();
            self.policy.validate_model_license(model)?;
            let docs: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
            let resp = sidecar.rerank(model, query, &docs, top_k).await?;
            let mut indexed: Vec<(usize, RerankScore)> = Vec::with_capacity(resp.scores.len());
            for row in resp.scores {
                let Some(cand) = candidates.get(row.index) else {
                    return Err(KbError::Internal(format!(
                        "sidecar rerank index {} out of bounds for {} candidates",
                        row.index,
                        candidates.len()
                    )));
                };
                indexed.push((
                    row.index,
                    RerankScore {
                        chunk_id: cand.chunk_id.clone(),
                        score: row.score.clamp(0.0, 1.0),
                        from_cloud: false,
                    },
                ));
            }
            indexed.sort_by(|(ia, a), (ib, b)| {
                cmp_score_desc(a.score, b.score).then_with(|| ia.cmp(ib))
            });
            return Ok(RerankOutcome {
                scores: indexed.into_iter().map(|(_, s)| s).collect(),
                reranker: format!("mlx:{}", resp.model),
                tier: InferenceTier::TierBMlxSidecar,
                degraded_reason: None,
            });
        }

        self.policy.validate_model_license(self.tier_a.model_id())?;
        let mut scores = self.tier_a.rerank(query, candidates).await?;
        if let Some(k) = top_k {
            scores.truncate(k);
        }
        Ok(RerankOutcome {
            scores,
            reranker: format!("candle:{}", self.tier_a.model_id()),
            tier: InferenceTier::TierALocalCandle,
            degraded_reason: None,
        })
    }

    fn reranker_label_for_tier(&self, tier: InferenceTier) -> String {
        match tier {
            InferenceTier::TierALocalCandle => format!("candle:{}", self.tier_a.model_id()),
            InferenceTier::TierBMlxSidecar => format!("mlx:{}", self.inference.tier_b.rerank_model),
            InferenceTier::TierCVoyageHybrid => {
                format!("voyage:{}", self.inference.tier_c.rerank_model)
            }
        }
    }

    pub fn evict_idle(&self) -> bool {
        self.tier_a.evict_if_idle()
    }

    pub fn evict_now(&self) -> bool {
        self.tier_a.evict_now()
    }

    pub fn on_memory_pressure(&self) -> bool {
        self.tier_a.on_memory_pressure()
    }
}

/// Unified fail-closed license gate & 3-tier inference/ETL coordinator for `kb-engine`.
#[derive(Clone, Debug)]
pub struct PolicyRouter {
    policy: PolicyConfig,
    inference: InferenceConfig,
    embedder: EmbedderRouter,
    reranker: RerankerRouter,
    sidecar: Option<SidecarClient>,
}

impl PolicyRouter {
    /// Build a complete `PolicyRouter` directly from `KbConfig` and `.kb/spend.sqlite`.
    /// Enforces all commercial-safe model license checks fail-closed.
    pub fn from_config(cfg: &KbConfig, spend: Arc<Mutex<SpendLedger>>) -> KbResult<Self> {
        validate_all_inference_licenses(&cfg.inference, &cfg.policy)?;

        let tier_a_embedder = Arc::new(CandleQwen3Embedder::new(
            cfg.inference.tier_a.clone(),
            cfg.policy.clone(),
        )?);
        let tier_a_reranker = Arc::new(CandleQwen3Reranker::new(
            cfg.inference.tier_a.clone(),
            cfg.policy.clone(),
        )?);

        let sidecar = if cfg.sidecar.enabled {
            Some(SidecarClient::new(
                cfg.sidecar.clone(),
                cfg.policy.clone(),
                cfg.vault_root.clone(),
            )?)
        } else {
            None
        };

        let voyage = if cfg.inference.tier_c.enabled {
            Some(
                VoyageClient::new(cfg.inference.tier_c.clone(), cfg.policy.clone(), spend)?
                    .with_vault_privacy_fence(cfg.vault_root.clone(), cfg.local_only_ignore_path()),
            )
        } else {
            None
        };

        let embedder = EmbedderRouter::new(
            cfg.inference.clone(),
            cfg.policy.clone(),
            tier_a_embedder,
            sidecar.clone(),
            voyage.clone(),
        )?
        .with_vault_privacy_fence(cfg.vault_root.clone(), cfg.local_only_ignore_path());

        let reranker = RerankerRouter::new(
            cfg.inference.clone(),
            cfg.policy.clone(),
            tier_a_reranker,
            sidecar.clone(),
            voyage,
        )?
        .with_vault_privacy_fence(cfg.vault_root.clone(), cfg.local_only_ignore_path());

        Ok(Self {
            policy: cfg.policy.clone(),
            inference: cfg.inference.clone(),
            embedder,
            reranker,
            sidecar,
        })
    }

    /// Construct from pre-built components (useful for custom mock factories in tests).
    pub fn new(
        policy: PolicyConfig,
        inference: InferenceConfig,
        embedder: EmbedderRouter,
        reranker: RerankerRouter,
        sidecar: Option<SidecarClient>,
    ) -> KbResult<Self> {
        validate_all_inference_licenses(&inference, &policy)?;
        Ok(Self {
            policy,
            inference,
            embedder,
            reranker,
            sidecar,
        })
    }

    /// Inject a lock-free shared `ArcSwap<LocalOnlyPrivacyFence>` across the embedder, reranker,
    /// and Tier C Voyage privacy guards so every inference call snapshots live fence updates
    /// without touching `.kb/local_only.ignore` on disk.
    pub fn with_shared_privacy_fence(mut self, fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>) -> Self {
        self.embedder = self.embedder.with_shared_privacy_fence(Arc::clone(&fence));
        self.reranker = self.reranker.with_shared_privacy_fence(fence);
        self
    }

    /// Fail-closed commercial-safe license check for any embedding/reranker/MLX model ID.
    pub fn validate_model_license(&self, model_id: &str) -> KbResult<()> {
        self.policy.validate_model_license(model_id)
    }

    /// Fail-closed commercial-safe license check for any ETL parser engine (`docling`, `crawl4ai`,
    /// blocking `marker`/`surya`/`mineru` unless `allow_restricted_etl_weights = true`).
    pub fn validate_etl_license(&self, engine: &str) -> KbResult<()> {
        self.policy.validate_etl_license(engine)
    }

    pub fn policy(&self) -> &PolicyConfig {
        &self.policy
    }

    pub fn inference_config(&self) -> &InferenceConfig {
        &self.inference
    }

    pub fn embedder(&self) -> &EmbedderRouter {
        &self.embedder
    }

    pub fn reranker(&self) -> &RerankerRouter {
        &self.reranker
    }

    pub fn sidecar(&self) -> Option<&SidecarClient> {
        self.sidecar.as_ref()
    }

    /// Parse a PDF/DOCX/PPTX document via the sidecar after enforcing `validate_etl_license`.
    pub async fn parse_document(
        &self,
        path: &Path,
        format: Option<&str>,
        engine: Option<&str>,
    ) -> KbResult<ParsedDocumentResult> {
        let engine_name = engine.unwrap_or("docling");
        self.validate_etl_license(engine_name)?;
        let sidecar = self.sidecar.as_ref().ok_or_else(|| {
            KbError::BadRequest(
                "document ETL requires `[sidecar] enabled = true` in kb.toml".to_string(),
            )
        })?;
        let mut req = ParseDocumentRequest::new(path).with_engine(engine_name);
        if let Some(fmt) = format {
            req = req.with_format(fmt);
        }
        sidecar.parse_document_with_options(&req).await
    }

    /// Crawl a web URL via Crawl4AI after enforcing `validate_etl_license`.
    /// ALWAYS sets `allow_localhost = false` (MCP-safe).
    pub async fn crawl_url(&self, url: &str, max_chars: Option<usize>) -> KbResult<CrawlUrlResult> {
        self.validate_etl_license("crawl4ai")?;
        let sidecar = self.sidecar.as_ref().ok_or_else(|| {
            KbError::BadRequest(
                "web URL crawl requires `[sidecar] enabled = true` in kb.toml".to_string(),
            )
        })?;
        sidecar.crawl_url(url, max_chars).await
    }

    /// Local CLI / integration-test ONLY crawl allowing explicit localhost opt-in.
    /// **NEVER invoke from MCP `kb_ingest`.**
    pub async fn crawl_url_allow_localhost(
        &self,
        url: &str,
        max_chars: Option<usize>,
        allow_localhost: bool,
    ) -> KbResult<CrawlUrlResult> {
        self.validate_etl_license("crawl4ai")?;
        let sidecar = self.sidecar.as_ref().ok_or_else(|| {
            KbError::BadRequest(
                "web URL crawl requires `[sidecar] enabled = true` in kb.toml".to_string(),
            )
        })?;
        sidecar
            .crawl_url_allow_localhost(url, max_chars, allow_localhost)
            .await
    }

    /// Evict any Tier A Candle models whose idle timeout has elapsed.
    pub fn evict_idle_models(&self) -> bool {
        let e = self.embedder.evict_idle();
        let r = self.reranker.evict_idle();
        e || r
    }

    /// Immediately evict all resident Tier A Candle model weights.
    pub fn evict_all_models_now(&self) -> bool {
        let e = self.embedder.evict_now();
        let r = self.reranker.evict_now();
        e || r
    }

    /// Drop resident Tier A Candle weights immediately under system memory pressure.
    pub fn on_memory_pressure(&self) -> bool {
        let e = self.embedder.on_memory_pressure();
        let r = self.reranker.on_memory_pressure();
        e || r
    }

    /// Spawn background Tokio idle-eviction & macOS memory-pressure reapers for both Tier A slots.
    pub fn spawn_idle_reapers(
        &self,
        cancel: CancellationToken,
    ) -> (tokio::task::JoinHandle<()>, tokio::task::JoinHandle<()>) {
        let h_embed = self.embedder.tier_a().spawn_idle_reaper(cancel.clone());
        let h_rerank = self.reranker.tier_a().spawn_idle_reaper(cancel);
        (h_embed, h_rerank)
    }
}

/// Convenience helper for validating a [`TierAConfig`] against [`PolicyConfig`].
pub fn validate_tier_a_licenses(tier_a: &TierAConfig, policy: &PolicyConfig) -> KbResult<()> {
    policy.validate_model_license(&tier_a.embed_model)?;
    policy.validate_model_license(&tier_a.rerank_model)?;
    policy.validate_model_license(&tier_a.onnx_rerank_fallback_model)?;
    Ok(())
}

fn validate_inference_embed_licenses(
    inference: &InferenceConfig,
    policy: &PolicyConfig,
) -> KbResult<()> {
    policy.validate_model_license(&inference.tier_a.embed_model)?;
    policy.validate_model_license(&inference.tier_b.embed_model)?;
    if let Some(ref local_q) = inference.tier_b.local_query_model {
        policy.validate_model_license(local_q)?;
    }
    policy.validate_model_license(&inference.tier_c.embed_model)?;
    policy.validate_model_license(&inference.tier_c.context_embed_model)?;
    Ok(())
}

fn validate_inference_rerank_licenses(
    inference: &InferenceConfig,
    policy: &PolicyConfig,
) -> KbResult<()> {
    policy.validate_model_license(&inference.tier_a.rerank_model)?;
    policy.validate_model_license(&inference.tier_a.onnx_rerank_fallback_model)?;
    policy.validate_model_license(&inference.tier_b.rerank_model)?;
    policy.validate_model_license(&inference.tier_c.rerank_model)?;
    Ok(())
}

fn validate_all_inference_licenses(
    inference: &InferenceConfig,
    policy: &PolicyConfig,
) -> KbResult<()> {
    validate_inference_embed_licenses(inference, policy)?;
    validate_inference_rerank_licenses(inference, policy)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::{Json, Router};
    use kb_core::{DocStatus, LicensePolicy, TrustTier};
    use tempfile::TempDir;

    use super::*;
    use crate::embedder_candle::{CandleEmbedBackend, CandleEmbedFactory};
    use crate::reranker_local::{CandleRerankBackend, CandleRerankFactory};

    struct CountingMockEmbed {
        calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for CountingMockEmbed {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleEmbedBackend for CountingMockEmbed {
        fn embed_batch(&self, texts: &[String]) -> KbResult<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let det = DeterministicHashEmbedder::new(64);
            Ok(det.embed_batch(texts, 64))
        }

        fn device_label(&self) -> &'static str {
            "mock-tier-a"
        }
    }

    struct CountingMockRerank {
        calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
        fail: bool,
    }

    impl Drop for CountingMockRerank {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl CandleRerankBackend for CountingMockRerank {
        fn score_batch(
            &self,
            _instruction: Option<&str>,
            query: &str,
            documents: &[String],
        ) -> KbResult<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err(KbError::Internal(
                    "simulated neural model unavailable".into(),
                ));
            }
            Ok(documents
                .iter()
                .map(|d| if d.contains(query) { 0.88 } else { 0.14 })
                .collect())
        }

        fn device_label(&self) -> &'static str {
            "mock-tier-a"
        }
    }

    async fn spawn_counting_voyage() -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let h1 = Arc::clone(&hits);
        let h2 = Arc::clone(&hits);
        let app = Router::new()
            .route(
                "/v1/embeddings",
                post(
                    move |State(counter): State<Arc<AtomicUsize>>, Json(body): Json<serde_json::Value>| async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        let n = body["input"].as_array().map(|a| a.len()).unwrap_or(0);
                        let dim = body["output_dimension"].as_u64().unwrap_or(64) as usize;
                        let data: Vec<serde_json::Value> = (0..n)
                            .map(|idx| {
                                let mut v = vec![0.0f32; dim];
                                v[0] = 1.0;
                                serde_json::json!({ "index": idx, "embedding": v })
                            })
                            .collect();
                        (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "model": body["model"],
                                "data": data,
                                "usage": { "total_tokens": 100 }
                            })),
                        )
                    },
                ),
            )
            .with_state(h1)
            .route(
                "/v1/rerank",
                post(
                    move |State(counter): State<Arc<AtomicUsize>>, Json(body): Json<serde_json::Value>| async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        let n = body["documents"].as_array().map(|a| a.len()).unwrap_or(0);
                        let data: Vec<serde_json::Value> = (0..n)
                            .map(|idx| serde_json::json!({ "index": idx, "relevance_score": 0.9 - (idx as f32 * 0.1) }))
                            .collect();
                        (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "model": body["model"],
                                "data": data,
                                "usage": { "total_tokens": 100 }
                            })),
                        )
                    },
                ),
            )
            .with_state(h2);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/v1"), hits)
    }

    #[test]
    fn policy_router_license_gate_blocks_restricted_and_allows_commercial_safe() {
        let dir = TempDir::new().unwrap();
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let cfg = KbConfig {
            vault_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        let router = PolicyRouter::from_config(&cfg, spend).unwrap();

        // Commercial-safe models & ETL MUST pass
        for allowed_model in [
            "Qwen/Qwen3-Embedding-0.6B",
            "Qwen/Qwen3-Reranker-0.6B",
            "Qwen/Qwen3-Embedding-4B",
            "Qwen/Qwen3-Reranker-4B",
            "MongoDB/voyage-4-nano",
            "voyage-4-large",
            "voyage-context-3",
            "rerank-2.5",
            "ColModernVBERT",
            "ColSmol-500M",
        ] {
            assert!(
                router.validate_model_license(allowed_model).is_ok(),
                "expected allowed model: {allowed_model}"
            );
        }
        for allowed_etl in ["docling", "crawl4ai", "Docling", "Crawl4AI"] {
            assert!(
                router.validate_etl_license(allowed_etl).is_ok(),
                "expected allowed etl: {allowed_etl}"
            );
        }

        // Non-commercial / restricted models & ETL MUST fail closed
        for blocked_model in [
            "jina-embeddings-v4",
            "jinaai/jina-reranker-v3.5",
            "jina-reranker-v3",
            "vidore/colqwen2.5-v0.2",
            "ColQwen2.5",
            "Qwen/Qwen2.5-VL-3B-Instruct",
        ] {
            assert_eq!(
                router
                    .validate_model_license(blocked_model)
                    .unwrap_err()
                    .code(),
                "POLICY_LICENSE_BLOCKED",
                "expected blocked model: {blocked_model}"
            );
        }
        for blocked_etl in ["marker", "marker-pdf", "surya", "mineru", "magic-pdf"] {
            assert_eq!(
                router.validate_etl_license(blocked_etl).unwrap_err().code(),
                "POLICY_LICENSE_BLOCKED",
                "expected blocked etl: {blocked_etl}"
            );
        }

        // Explicit full opt-in unlocks non-commercial models; restricted ETL needs its own flag
        let mut nc_policy = PolicyConfig {
            license_policy: LicensePolicy::PersonalNonCommercial,
            vault_profile: "personal_non_commercial".into(),
            allow_non_commercial_models: true,
            allow_restricted_etl_weights: false,
            ..Default::default()
        };
        assert!(
            nc_policy
                .validate_model_license("jina-embeddings-v4")
                .is_ok()
        );
        assert!(nc_policy.validate_model_license("ColQwen2.5").is_ok());
        assert_eq!(
            nc_policy.validate_etl_license("marker").unwrap_err().code(),
            "POLICY_LICENSE_BLOCKED"
        );
        nc_policy.allow_restricted_etl_weights = true;
        assert!(nc_policy.validate_etl_license("marker").is_ok());
        assert!(nc_policy.validate_etl_license("mineru").is_ok());
    }

    #[tokio::test]
    async fn three_tier_router_forces_local_only_to_tier_a_and_never_degrades_to_lexical() {
        let dir = TempDir::new().unwrap();
        let ignore_path = dir.path().join(".kb").join("local_only.ignore");
        std::fs::create_dir_all(ignore_path.parent().unwrap()).unwrap();
        std::fs::write(&ignore_path, "secrets/**\n").unwrap();

        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let (base_url, voyage_hits) = spawn_counting_voyage().await;

        let mut inference = InferenceConfig {
            active_tier: InferenceTier::TierCVoyageHybrid,
            ..Default::default()
        };
        inference.tier_a.mrl_dim = 64;
        inference.tier_c.enabled = true;
        inference.tier_c.api_base_url = base_url;
        inference.tier_c.mrl_dim = 64;

        let local_embed_calls = Arc::new(AtomicUsize::new(0));
        let local_embed_dropped = Arc::new(AtomicBool::new(false));
        let ec = Arc::clone(&local_embed_calls);
        let ed = Arc::clone(&local_embed_dropped);
        let embed_factory: CandleEmbedFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingMockEmbed {
                calls: Arc::clone(&ec),
                dropped: Arc::clone(&ed),
            }))
        });

        let local_rerank_calls = Arc::new(AtomicUsize::new(0));
        let local_rerank_dropped = Arc::new(AtomicBool::new(false));
        let rc = Arc::clone(&local_rerank_calls);
        let rd = Arc::clone(&local_rerank_dropped);
        let rerank_factory: CandleRerankFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingMockRerank {
                calls: Arc::clone(&rc),
                dropped: Arc::clone(&rd),
                fail: false,
            }))
        });

        let tier_a_embed = Arc::new(
            CandleQwen3Embedder::with_factory(
                inference.tier_a.clone(),
                PolicyConfig::default(),
                embed_factory,
            )
            .unwrap(),
        );
        tier_a_embed.set_idle_eviction(Duration::from_millis(50));

        let tier_a_rerank = Arc::new(
            CandleQwen3Reranker::with_factory(
                inference.tier_a.clone(),
                PolicyConfig::default(),
                rerank_factory,
            )
            .unwrap(),
        );
        tier_a_rerank.set_idle_eviction(Duration::from_millis(50));

        let voyage = VoyageClient::new(inference.tier_c.clone(), PolicyConfig::default(), spend)
            .unwrap()
            .with_api_key("test-key")
            .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path.clone());

        let embedder_router = EmbedderRouter::new(
            inference.clone(),
            PolicyConfig::default(),
            tier_a_embed,
            None,
            Some(voyage.clone()),
        )
        .unwrap()
        .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path.clone());

        let reranker_router = RerankerRouter::new(
            inference.clone(),
            PolicyConfig::default(),
            tier_a_rerank,
            None,
            Some(voyage),
        )
        .unwrap()
        .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path);

        let router = PolicyRouter::new(
            PolicyConfig::default(),
            inference.clone(),
            embedder_router,
            reranker_router,
            None,
        )
        .unwrap();

        // 1. Standard document embeds via Tier C Voyage
        let std_res = router
            .embedder()
            .embed_texts(
                &["public architecture doc".into()],
                false,
                PrivacyLevel::Standard,
                Some("wiki/adr-001.md"),
            )
            .await
            .unwrap();
        assert_eq!(std_res.tier, InferenceTier::TierCVoyageHybrid);
        assert_eq!(std_res.embedding_space_id, "voyage4_mrl64");
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_embed_calls.load(Ordering::SeqCst), 0);

        // 2. LocalOnly / fenced document MUST route strictly to Tier A Candle (0 new Voyage hits!)
        let priv_res = router
            .embedder()
            .embed_texts(
                &["secret vault note".into()],
                false,
                PrivacyLevel::Standard,
                Some("secrets/creds.md"),
            )
            .await
            .unwrap();
        assert_eq!(priv_res.tier, InferenceTier::TierALocalCandle);
        assert_eq!(priv_res.embedding_space_id, "qwen3_06b_mrl64");
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_embed_calls.load(Ordering::SeqCst), 1);

        // 3. Rerank with one fenced candidate MUST route locally (0 new Voyage hits!)
        let cands = vec![
            RerankCandidate {
                chunk_id: "c1".into(),
                doc_id: "d1".into(),
                rel_path: "wiki/public.md".into(),
                section_path: "# Public".into(),
                text: "public note".into(),
                prior_score: 0.5,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
            RerankCandidate {
                chunk_id: "c2".into(),
                doc_id: "d2".into(),
                rel_path: "secrets/token.md".into(),
                section_path: "# Token".into(),
                text: "secret token".into(),
                prior_score: 0.4,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
        ];
        let rr = router
            .reranker()
            .rerank("secret", PrivacyLevel::Standard, &cands, None)
            .await
            .unwrap();
        assert_eq!(rr.tier, InferenceTier::TierALocalCandle);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_rerank_calls.load(Ordering::SeqCst), 1);

        // 4. Coordinated idle eviction drops BOTH Tier A weights cleanly
        assert!(router.embedder().tier_a().is_loaded());
        assert!(router.reranker().tier_a().is_loaded());
        tokio::time::sleep(Duration::from_millis(75)).await;
        assert!(router.evict_idle_models());
        assert!(!router.embedder().tier_a().is_loaded());
        assert!(!router.reranker().tier_a().is_loaded());
        assert!(local_embed_dropped.load(Ordering::SeqCst));
        assert!(local_rerank_dropped.load(Ordering::SeqCst));

        // 5. Failing neural reranker NEVER silently degrades to lexical overlap!
        let failing_factory: CandleRerankFactory = Arc::new(|_| {
            Ok(Arc::new(CountingMockRerank {
                calls: Arc::new(AtomicUsize::new(0)),
                dropped: Arc::new(AtomicBool::new(false)),
                fail: true,
            }))
        });
        let failing_tier_a = Arc::new(
            CandleQwen3Reranker::with_factory(
                TierAConfig::default(),
                PolicyConfig::default(),
                failing_factory,
            )
            .unwrap(),
        );
        let strict_router = RerankerRouter::new(
            InferenceConfig::default(),
            PolicyConfig::default(),
            failing_tier_a,
            None,
            None,
        )
        .unwrap();
        assert!(
            strict_router
                .rerank("query", PrivacyLevel::Standard, &cands, None)
                .await
                .is_err()
        );
        let degraded = strict_router
            .rerank_or_degrade("query", PrivacyLevel::Standard, &cands, None)
            .await
            .unwrap();
        assert!(degraded.scores.is_empty());
        assert_eq!(degraded.reranker, "none");
        assert!(degraded.degraded_reason.is_some());
    }

    #[tokio::test]
    async fn tier_c_rerank_spend_cap_fails_over_to_local_neural_with_explicit_reason() {
        let dir = TempDir::new().unwrap();
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        // Trip hard cap before rerank call
        spend
            .lock()
            .record_raw("voyage-4-large", "voyage_embed", 100_000_000, 0, 12.0)
            .unwrap();

        let (base_url, voyage_hits) = spawn_counting_voyage().await;
        let mut inference = InferenceConfig {
            active_tier: InferenceTier::TierCVoyageHybrid,
            ..Default::default()
        };
        inference.tier_c.enabled = true;
        inference.tier_c.api_base_url = base_url;

        let local_calls = Arc::new(AtomicUsize::new(0));
        let lc = Arc::clone(&local_calls);
        let rerank_factory: CandleRerankFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingMockRerank {
                calls: Arc::clone(&lc),
                dropped: Arc::new(AtomicBool::new(false)),
                fail: false,
            }))
        });
        let tier_a_rerank = Arc::new(
            CandleQwen3Reranker::with_factory(
                inference.tier_a.clone(),
                PolicyConfig::default(),
                rerank_factory,
            )
            .unwrap(),
        );
        let voyage = VoyageClient::new(inference.tier_c.clone(), PolicyConfig::default(), spend)
            .unwrap()
            .with_api_key("test-key");

        let reranker = RerankerRouter::new(
            inference,
            PolicyConfig::default(),
            tier_a_rerank,
            None,
            Some(voyage),
        )
        .unwrap();

        let cands = vec![RerankCandidate {
            chunk_id: "c1".into(),
            doc_id: "d1".into(),
            rel_path: "wiki/adr.md".into(),
            section_path: "# ADR".into(),
            text: "ADR about LanceDB".into(),
            prior_score: 0.6,
            status: DocStatus::Active,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
        }];

        let out = reranker
            .rerank("LanceDB", PrivacyLevel::Standard, &cands, None)
            .await
            .unwrap();
        assert_eq!(out.tier, InferenceTier::TierALocalCandle);
        assert_eq!(out.scores.len(), 1);
        assert!(!out.scores[0].from_cloud);
        assert!(out.degraded_reason.as_deref().is_some_and(|r| {
            r.contains("cloud_rerank_failover_local") && r.contains("SPEND_CAP_EXCEEDED")
        }));
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 0);
        assert_eq!(local_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn offline_deterministic_router_embeds_without_network() {
        let router = EmbedderRouter::offline_deterministic(128, PolicyConfig::default()).unwrap();
        assert_eq!(
            router.active_embedding_space_id(PrivacyLevel::Standard),
            "deterministic_hash_d128"
        );
        let res = router
            .embed_query("hybrid search push ppr", PrivacyLevel::Standard)
            .await
            .unwrap();
        assert_eq!(res.vectors.len(), 1);
        assert_eq!(res.vectors[0].len(), 128);
        assert_eq!(res.tier, InferenceTier::TierALocalCandle);
    }

    #[tokio::test]
    async fn policy_router_with_shared_privacy_fence_reflects_live_arc_swap_with_zero_disk_io() {
        let dir = TempDir::new().unwrap();
        let ignore_path = dir.path().join(".kb").join("local_only.ignore");
        std::fs::create_dir_all(ignore_path.parent().unwrap()).unwrap();
        // Deliberately write a broken glob to disk; if PolicyRouter ever touched disk instead
        // of snapshotting the injected ArcSwap, every path would fail-closed to LocalOnly!
        std::fs::write(&ignore_path, "[broken-disk-glob-must-never-be-read\n").unwrap();

        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let (base_url, voyage_hits) = spawn_counting_voyage().await;

        let mut inference = InferenceConfig {
            active_tier: InferenceTier::TierCVoyageHybrid,
            ..Default::default()
        };
        inference.tier_a.mrl_dim = 64;
        inference.tier_c.enabled = true;
        inference.tier_c.api_base_url = base_url;
        inference.tier_c.mrl_dim = 64;

        let local_embed_calls = Arc::new(AtomicUsize::new(0));
        let ec = Arc::clone(&local_embed_calls);
        let embed_factory: CandleEmbedFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingMockEmbed {
                calls: Arc::clone(&ec),
                dropped: Arc::new(AtomicBool::new(false)),
            }))
        });

        let local_rerank_calls = Arc::new(AtomicUsize::new(0));
        let rc = Arc::clone(&local_rerank_calls);
        let rerank_factory: CandleRerankFactory = Arc::new(move |_| {
            Ok(Arc::new(CountingMockRerank {
                calls: Arc::clone(&rc),
                dropped: Arc::new(AtomicBool::new(false)),
                fail: false,
            }))
        });

        let tier_a_embed = Arc::new(
            CandleQwen3Embedder::with_factory(
                inference.tier_a.clone(),
                PolicyConfig::default(),
                embed_factory,
            )
            .unwrap(),
        );
        let tier_a_rerank = Arc::new(
            CandleQwen3Reranker::with_factory(
                inference.tier_a.clone(),
                PolicyConfig::default(),
                rerank_factory,
            )
            .unwrap(),
        );

        let voyage = VoyageClient::new(inference.tier_c.clone(), PolicyConfig::default(), spend)
            .unwrap()
            .with_api_key("test-key")
            .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path.clone());

        let embedder_router = EmbedderRouter::new(
            inference.clone(),
            PolicyConfig::default(),
            tier_a_embed,
            None,
            Some(voyage.clone()),
        )
        .unwrap()
        .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path.clone());

        let reranker_router = RerankerRouter::new(
            inference.clone(),
            PolicyConfig::default(),
            tier_a_rerank,
            None,
            Some(voyage),
        )
        .unwrap()
        .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path.clone());

        let shared_fence = Arc::new(ArcSwap::from_pointee(
            LocalOnlyPrivacyFence::from_str_with_defaults("vault-a/**\n")
                .with_vault_root(dir.path()),
        ));

        let router = PolicyRouter::new(
            PolicyConfig::default(),
            inference,
            embedder_router,
            reranker_router,
            None,
        )
        .unwrap()
        .with_shared_privacy_fence(Arc::clone(&shared_fence));

        // 1. Before swap: `vault-b/note.md` is Standard -> routes to Tier C Voyage (1 hit),
        //    proving the corrupt disk ignore file was NOT read!
        let r1 = router
            .embedder()
            .embed_texts(
                &["vault-b standard content".into()],
                false,
                PrivacyLevel::Standard,
                Some("vault-b/note.md"),
            )
            .await
            .unwrap();
        assert_eq!(r1.tier, InferenceTier::TierCVoyageHybrid);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_embed_calls.load(Ordering::SeqCst), 0);

        // `vault-a/note.md` is fenced by the ArcSwap -> routes to Tier A local (0 new Voyage hits).
        let r2 = router
            .embedder()
            .embed_texts(
                &["vault-a fenced content".into()],
                false,
                PrivacyLevel::Standard,
                Some("vault-a/note.md"),
            )
            .await
            .unwrap();
        assert_eq!(r2.tier, InferenceTier::TierALocalCandle);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_embed_calls.load(Ordering::SeqCst), 1);

        // 2. Live atomic swap: now fence `vault-b/**` instead of `vault-a/**` (zero disk writes!).
        shared_fence.store(Arc::new(
            LocalOnlyPrivacyFence::from_str_with_defaults("vault-b/**\n")
                .with_vault_root(dir.path()),
        ));

        // Remove the on-disk ignore file entirely to prove zero disk I/O even if file disappears.
        std::fs::remove_file(&ignore_path).unwrap();

        // `vault-b/note.md` is now immediately fenced on BOTH embedder and reranker!
        let r3 = router
            .embedder()
            .embed_texts(
                &["vault-b now fenced".into()],
                false,
                PrivacyLevel::Standard,
                Some("vault-b/note.md"),
            )
            .await
            .unwrap();
        assert_eq!(r3.tier, InferenceTier::TierALocalCandle);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_embed_calls.load(Ordering::SeqCst), 2);

        let cand_b = vec![RerankCandidate {
            chunk_id: "cb1".into(),
            doc_id: "db1".into(),
            rel_path: "vault-b/note.md".into(),
            section_path: "# B".into(),
            text: "vault-b secret".into(),
            prior_score: 0.5,
            status: DocStatus::Active,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
        }];
        let rr_b = router
            .reranker()
            .rerank("secret", PrivacyLevel::Standard, &cand_b, None)
            .await
            .unwrap();
        assert_eq!(rr_b.tier, InferenceTier::TierALocalCandle);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 1);
        assert_eq!(local_rerank_calls.load(Ordering::SeqCst), 1);

        // `vault-a/note.md` is now Standard -> routes to Tier C Voyage on BOTH embedder and reranker!
        let r4 = router
            .embedder()
            .embed_texts(
                &["vault-a now standard".into()],
                false,
                PrivacyLevel::Standard,
                Some("vault-a/note.md"),
            )
            .await
            .unwrap();
        assert_eq!(r4.tier, InferenceTier::TierCVoyageHybrid);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 2);

        let cand_a = vec![RerankCandidate {
            chunk_id: "ca1".into(),
            doc_id: "da1".into(),
            rel_path: "vault-a/note.md".into(),
            section_path: "# A".into(),
            text: "vault-a public".into(),
            prior_score: 0.5,
            status: DocStatus::Active,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
        }];
        let rr_a = router
            .reranker()
            .rerank("public", PrivacyLevel::Standard, &cand_a, None)
            .await
            .unwrap();
        assert_eq!(rr_a.tier, InferenceTier::TierCVoyageHybrid);
        assert_eq!(voyage_hits.load(Ordering::SeqCst), 3);

        // Confirm zero disk reloads occurred for `ignore_path` throughout the entire test.
        assert_eq!(crate::cloud_util::disk_reload_count(&ignore_path), 0);
    }
}
