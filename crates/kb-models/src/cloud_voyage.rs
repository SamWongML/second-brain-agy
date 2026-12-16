//! Tier C Voyage AI HTTP/2 cloud client (`voyage-4-large`, `voyage-4`, `voyage-4-lite`,
//! `voyage-context-3`, and `rerank-2.5` / `rerank-2.5-lite`).
//!
//! Hard invariants:
//! - **Fail-closed zero-egress privacy guard:** If ANY query, document, or chunk is marked
//!   `PrivacyLevel::LocalOnly` OR matches `.kb/local_only.ignore`, immediately returns
//!   `Err(KbError::PrivacyBlocked { .. })` with ZERO network call.
//! - **Fail-closed license gate:** Enforces `PolicyConfig::validate_model_license` before any call.
//! - **Spend circuit breaker:** Checks `.kb/spend.sqlite` (`SpendLedger`) BEFORE sending requests,
//!   trips `billing_paused` on HTTP 402, and records exact token usage + USD cost AFTER success.
//! - **Secret hygiene:** Resolves API keys via override -> `VOYAGE_API_KEY` env -> macOS Keychain
//!   (`kb-voyage-api-key`) and NEVER logs secrets or includes them in `Debug` output.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use kb_core::{
    KbError, KbResult, LocalOnlyPrivacyFence, PolicyConfig, PrivacyLevel, SpendLedger, TierCConfig,
    estimate_tokens,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::cloud_util::{
    EffectivePrivacyFence, infer_vault_root_from_ignore_path, load_effective_privacy_fence,
    resolve_voyage_api_key_async,
};
use crate::common::{RerankCandidate, RerankScore, cmp_score_desc, finalize_mrl_vector};

/// Verified 2026 Voyage AI per-1M-token input pricing (USD).
pub const VOYAGE_4_LARGE_USD_PER_1M: f64 = 0.12;
pub const VOYAGE_4_USD_PER_1M: f64 = 0.06;
pub const VOYAGE_4_LITE_USD_PER_1M: f64 = 0.02;
pub const VOYAGE_CONTEXT_3_USD_PER_1M: f64 = 0.18;
pub const VOYAGE_RERANK_25_USD_PER_1M: f64 = 0.05;
pub const VOYAGE_RERANK_25_LITE_USD_PER_1M: f64 = 0.02;

/// Estimate per-1M-token USD cost rate for a Voyage AI model.
pub fn voyage_usd_per_1m_tokens(model: &str) -> f64 {
    let lower = model.trim().to_ascii_lowercase();
    if lower.contains("voyage-4-large") {
        VOYAGE_4_LARGE_USD_PER_1M
    } else if lower.contains("voyage-4-lite") {
        VOYAGE_4_LITE_USD_PER_1M
    } else if lower.contains("voyage-4") {
        VOYAGE_4_USD_PER_1M
    } else if lower.contains("voyage-context-3") {
        VOYAGE_CONTEXT_3_USD_PER_1M
    } else if lower.contains("rerank-2.5-lite") {
        VOYAGE_RERANK_25_LITE_USD_PER_1M
    } else if lower.contains("rerank-2.5") {
        VOYAGE_RERANK_25_USD_PER_1M
    } else {
        VOYAGE_4_LARGE_USD_PER_1M
    }
}

/// Voyage AI `input_type` hint for asymmetric document/query retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoyageInputType {
    Document,
    Query,
}

impl VoyageInputType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Query => "query",
        }
    }
}

/// Input item for `POST /v1/embeddings` carrying explicit privacy metadata.
#[derive(Debug, Clone)]
pub struct VoyageEmbedItem {
    pub text: String,
    pub privacy: PrivacyLevel,
    pub rel_path: Option<String>,
}

impl VoyageEmbedItem {
    pub fn standard(text: impl Into<String>, rel_path: Option<String>) -> Self {
        Self {
            text: text.into(),
            privacy: PrivacyLevel::Standard,
            rel_path,
        }
    }

    pub fn local_only(text: impl Into<String>, rel_path: Option<String>) -> Self {
        Self {
            text: text.into(),
            privacy: PrivacyLevel::LocalOnly,
            rel_path,
        }
    }
}

/// Grouped chunks of one document for `POST /v1/contextualizedembeddings` (`voyage-context-3`).
#[derive(Debug, Clone)]
pub struct VoyageContextDocument {
    pub chunks: Vec<String>,
    pub privacy: PrivacyLevel,
    pub rel_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct VoyageEmbedResult {
    pub vectors: Vec<Vec<f32>>,
    pub model: String,
    pub total_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone)]
pub struct VoyageContextEmbedResult {
    /// Outer index matches input document order; inner index matches chunk order within each doc.
    pub document_vectors: Vec<Vec<Vec<f32>>>,
    pub model: String,
    pub total_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone)]
pub struct VoyageRerankResult {
    pub scores: Vec<RerankScore>,
    pub model: String,
    pub total_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Deserialize)]
struct VoyageUsage {
    #[serde(default)]
    total_tokens: u64,
}

#[derive(Deserialize)]
struct VoyageEmbedResponse {
    data: Vec<VoyageEmbedRow>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<VoyageUsage>,
}

#[derive(Deserialize)]
struct VoyageEmbedRow {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct VoyageContextResponse {
    data: Vec<VoyageContextDocRow>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<VoyageUsage>,
}

#[derive(Deserialize)]
struct VoyageContextDocRow {
    index: usize,
    data: Vec<VoyageEmbedRow>,
}

#[derive(Deserialize)]
struct VoyageRerankResponse {
    data: Vec<VoyageRerankRow>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<VoyageUsage>,
}

#[derive(Deserialize)]
struct VoyageRerankRow {
    index: usize,
    relevance_score: f32,
}

/// Tier C Voyage AI HTTP/2 client with fail-closed privacy firewall and `.kb/spend.sqlite` breaker.
#[derive(Clone)]
pub struct VoyageClient {
    config: TierCConfig,
    policy: PolicyConfig,
    spend: Arc<Mutex<SpendLedger>>,
    http: reqwest::Client,
    api_key_override: Option<String>,
    shared_privacy_fence: Option<Arc<ArcSwap<LocalOnlyPrivacyFence>>>,
    privacy_fence: LocalOnlyPrivacyFence,
    privacy_fence_path: Option<PathBuf>,
    vault_root: Option<PathBuf>,
}

impl fmt::Debug for VoyageClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoyageClient")
            .field("enabled", &self.config.enabled)
            .field("profile", &self.config.profile)
            .field("api_base_url", &self.config.api_base_url)
            .field("embed_model", &self.config.embed_model)
            .field("context_embed_model", &self.config.context_embed_model)
            .field("rerank_model", &self.config.rerank_model)
            .field("mrl_dim", &self.config.mrl_dim)
            .field("shared_privacy_fence", &self.shared_privacy_fence.is_some())
            .field(
                "api_key_override",
                &self.api_key_override.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl VoyageClient {
    /// Construct a new Voyage HTTP/2 client.
    /// Enforces `PolicyConfig::validate_model_license` on configured Tier C models fail-closed.
    pub fn new(
        config: TierCConfig,
        policy: PolicyConfig,
        spend: Arc<Mutex<SpendLedger>>,
    ) -> KbResult<Self> {
        policy.validate_model_license(&config.embed_model)?;
        policy.validate_model_license(&config.context_embed_model)?;
        policy.validate_model_license(&config.rerank_model)?;

        let http = build_http_client(config.request_timeout_ms, false)?;
        Ok(Self {
            config,
            policy,
            spend,
            http,
            api_key_override: None,
            shared_privacy_fence: None,
            privacy_fence: LocalOnlyPrivacyFence::builtin_defaults(),
            privacy_fence_path: None,
            vault_root: None,
        })
    }

    /// Force HTTP/2 prior knowledge (h2c) for cleartext HTTP/2 test servers.
    pub fn with_http2_prior_knowledge(mut self) -> KbResult<Self> {
        self.http = build_http_client(self.config.request_timeout_ms, true)?;
        Ok(self)
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key_override = Some(api_key.into());
        self
    }

    /// Attach a lock-free shared `ArcSwap<LocalOnlyPrivacyFence>` so pre-flight checks snapshot
    /// live privacy updates with zero disk I/O.
    pub fn with_shared_privacy_fence(mut self, fence: Arc<ArcSwap<LocalOnlyPrivacyFence>>) -> Self {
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

    pub fn config(&self) -> &TierCConfig {
        &self.config
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    fn effective_privacy_fence(&self) -> EffectivePrivacyFence<'_> {
        load_effective_privacy_fence(
            self.shared_privacy_fence.as_ref(),
            &self.privacy_fence,
            self.privacy_fence_path.as_deref(),
            self.vault_root.as_deref(),
        )
    }

    fn endpoint_url(&self, suffix: &str) -> String {
        let base = self.config.api_base_url.trim_end_matches('/');
        if base.ends_with("/v1") {
            format!("{base}/{suffix}")
        } else {
            format!("{base}/v1/{suffix}")
        }
    }

    /// Fail-closed pre-flight guard executed BEFORE any API key lookup or network call:
    /// 1. Tier C must be enabled
    /// 2. License policy must allow `model`
    /// 3. Privacy fence must be valid (no broken ignore globs) and ZERO items may be `local_only`
    /// 4. `.kb/spend.sqlite` breaker must not be tripped
    fn preflight_guard(
        &self,
        model: &str,
        privacy_items: &[(PrivacyLevel, Option<&str>)],
    ) -> KbResult<()> {
        if !self.config.enabled {
            return Err(KbError::PrivacyBlocked {
                reason:
                    "tier_c Voyage cloud inference is disabled (`inference.tier_c.enabled = false`)"
                        .to_string(),
            });
        }
        self.policy.validate_model_license(model)?;

        let fence = self.effective_privacy_fence();
        if !fence.invalid_patterns().is_empty() {
            return Err(KbError::PrivacyBlocked {
                reason: "local_only.ignore contains invalid patterns; all cloud egress is fail-closed blocked"
                    .to_string(),
            });
        }
        for &(privacy, rel_path_opt) in privacy_items {
            if privacy == PrivacyLevel::LocalOnly {
                return Err(KbError::PrivacyBlocked {
                    reason: "refusing Voyage cloud egress: input is marked `local_only`"
                        .to_string(),
                });
            }
            if let Some(rel_path) = rel_path_opt
                && fence.effective_privacy(rel_path, privacy) == PrivacyLevel::LocalOnly
            {
                return Err(KbError::PrivacyBlocked {
                    reason: format!(
                        "refusing Voyage cloud egress: path `{rel_path}` is protected by local_only privacy fence"
                    ),
                });
            }
        }

        let spend_status = self.spend.lock().status()?;
        if spend_status.cloud_rerank_blocked() {
            return Err(KbError::BadRequest(format!(
                "SPEND_CAP_EXCEEDED: Voyage cloud call blocked by spend circuit breaker (month=${:.2}/${:.2}, burst10m=${:.2}/${:.2}, billing_paused={})",
                spend_status.month_usd,
                spend_status.hard_cap_usd,
                spend_status.burst_10m_usd,
                spend_status.burst_10m_cap_usd,
                spend_status.billing_paused,
            )));
        }

        Ok(())
    }

    async fn require_api_key(&self) -> KbResult<String> {
        resolve_voyage_api_key_async(&self.config, self.api_key_override.as_deref())
            .await
            .ok_or_else(|| {
                KbError::BadRequest(format!(
                    "missing Voyage API key in env `{}` or macOS Keychain ({:?})",
                    self.config.api_key_env, self.config.api_key_keychain_service
                ))
            })
    }

    async fn post_json(
        &self,
        url: &str,
        api_key: &str,
        body: &serde_json::Value,
    ) -> KbResult<String> {
        let resp = self
            .http
            .post(url)
            .bearer_auth(api_key)
            .json(body)
            .send()
            .await
            .map_err(|e| KbError::Internal(format!("Voyage HTTP request failed: {e}")))?;

        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();

        if status == 402 {
            let _ = self
                .spend
                .lock()
                .trip_billing_paused("Voyage API returned HTTP 402 Payment Required");
            return Err(KbError::BadRequest(
                "VOYAGE_BILLING_PAUSED: Voyage API returned HTTP 402 Payment Required".to_string(),
            ));
        }

        if !(200..300).contains(&status) {
            let snippet: String = text.trim().chars().take(240).collect();
            return Err(KbError::Internal(format!(
                "Voyage API returned HTTP {status}{}",
                if snippet.is_empty() {
                    String::new()
                } else {
                    format!(": {snippet}")
                }
            )));
        }

        Ok(text)
    }

    /// Call `POST /v1/embeddings` (`voyage-4-large`, `voyage-4`, `voyage-4-lite`).
    pub async fn embed(
        &self,
        items: &[VoyageEmbedItem],
        input_type: VoyageInputType,
        output_dimension: Option<usize>,
        model_override: Option<&str>,
    ) -> KbResult<VoyageEmbedResult> {
        let model = model_override.unwrap_or(&self.config.embed_model);
        let privacy_refs: Vec<(PrivacyLevel, Option<&str>)> = items
            .iter()
            .map(|i| (i.privacy, i.rel_path.as_deref()))
            .collect();
        self.preflight_guard(model, &privacy_refs)?;

        if items.is_empty() {
            return Ok(VoyageEmbedResult {
                vectors: Vec::new(),
                model: model.to_string(),
                total_tokens: 0,
                cost_usd: 0.0,
            });
        }

        let api_key = self.require_api_key().await?;
        let target_dim = output_dimension.unwrap_or(self.config.mrl_dim).max(1);
        let inputs: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        let payload = serde_json::json!({
            "model": model,
            "input": inputs,
            "input_type": input_type.as_str(),
            "output_dimension": target_dim,
            "truncation": true,
        });

        let url = self.endpoint_url("embeddings");
        let raw_body = self.post_json(&url, &api_key, &payload).await?;
        let mut parsed: VoyageEmbedResponse = serde_json::from_str(&raw_body)
            .map_err(|e| KbError::Internal(format!("invalid Voyage /v1/embeddings json: {e}")))?;

        if parsed.data.len() != items.len() {
            return Err(KbError::Internal(format!(
                "Voyage /v1/embeddings returned {} rows for {} inputs",
                parsed.data.len(),
                items.len()
            )));
        }
        parsed.data.sort_by_key(|row| row.index);

        let mut vectors = Vec::with_capacity(parsed.data.len());
        for (expected_idx, row) in parsed.data.into_iter().enumerate() {
            if row.index != expected_idx {
                return Err(KbError::Internal(format!(
                    "Voyage /v1/embeddings index mismatch: expected {expected_idx}, got {}",
                    row.index
                )));
            }
            vectors.push(finalize_mrl_vector(&row.embedding, target_dim)?);
        }

        let resolved_model = parsed.model.unwrap_or_else(|| model.to_string());
        let estimated_tokens: u64 = items.iter().map(|i| estimate_tokens(&i.text) as u64).sum();
        let total_tokens = parsed
            .usage
            .map(|u| u.total_tokens)
            .filter(|&t| t > 0)
            .unwrap_or(estimated_tokens);
        let cost_usd =
            (total_tokens as f64 / 1_000_000.0) * voyage_usd_per_1m_tokens(&resolved_model);
        self.spend
            .lock()
            .record_raw(&resolved_model, "voyage_embed", total_tokens, 0, cost_usd)?;

        Ok(VoyageEmbedResult {
            vectors,
            model: resolved_model,
            total_tokens,
            cost_usd,
        })
    }

    /// Call `POST /v1/contextualizedembeddings` (`voyage-context-3`) with grouped document chunks.
    pub async fn embed_contextualized(
        &self,
        documents: &[VoyageContextDocument],
        input_type: VoyageInputType,
        output_dimension: Option<usize>,
        model_override: Option<&str>,
    ) -> KbResult<VoyageContextEmbedResult> {
        let model = model_override.unwrap_or(&self.config.context_embed_model);
        let privacy_refs: Vec<(PrivacyLevel, Option<&str>)> = documents
            .iter()
            .map(|d| (d.privacy, d.rel_path.as_deref()))
            .collect();
        self.preflight_guard(model, &privacy_refs)?;

        if documents.is_empty() {
            return Ok(VoyageContextEmbedResult {
                document_vectors: Vec::new(),
                model: model.to_string(),
                total_tokens: 0,
                cost_usd: 0.0,
            });
        }

        let api_key = self.require_api_key().await?;
        let target_dim = output_dimension.unwrap_or(self.config.mrl_dim).max(1);
        let inputs: Vec<&[String]> = documents.iter().map(|d| d.chunks.as_slice()).collect();
        let payload = serde_json::json!({
            "model": model,
            "inputs": inputs,
            "input_type": input_type.as_str(),
            "output_dimension": target_dim,
        });

        let url = self.endpoint_url("contextualizedembeddings");
        let raw_body = self.post_json(&url, &api_key, &payload).await?;
        let mut parsed: VoyageContextResponse = serde_json::from_str(&raw_body).map_err(|e| {
            KbError::Internal(format!(
                "invalid Voyage /v1/contextualizedembeddings json: {e}"
            ))
        })?;

        if parsed.data.len() != documents.len() {
            return Err(KbError::Internal(format!(
                "Voyage /v1/contextualizedembeddings returned {} docs for {} inputs",
                parsed.data.len(),
                documents.len()
            )));
        }
        parsed.data.sort_by_key(|doc| doc.index);

        let mut document_vectors = Vec::with_capacity(parsed.data.len());
        for (doc_idx, mut doc_row) in parsed.data.into_iter().enumerate() {
            if doc_row.index != doc_idx {
                return Err(KbError::Internal(format!(
                    "Voyage /v1/contextualizedembeddings doc index mismatch: expected {doc_idx}, got {}",
                    doc_row.index
                )));
            }
            let expected_chunks = documents[doc_idx].chunks.len();
            if doc_row.data.len() != expected_chunks {
                return Err(KbError::Internal(format!(
                    "Voyage /v1/contextualizedembeddings doc {doc_idx} returned {} chunk vectors for {expected_chunks} chunks",
                    doc_row.data.len()
                )));
            }
            doc_row.data.sort_by_key(|c| c.index);
            let mut chunk_vecs = Vec::with_capacity(doc_row.data.len());
            for (chunk_idx, row) in doc_row.data.into_iter().enumerate() {
                if row.index != chunk_idx {
                    return Err(KbError::Internal(format!(
                        "Voyage /v1/contextualizedembeddings chunk index mismatch: expected {chunk_idx}, got {}",
                        row.index
                    )));
                }
                chunk_vecs.push(finalize_mrl_vector(&row.embedding, target_dim)?);
            }
            document_vectors.push(chunk_vecs);
        }

        let resolved_model = parsed.model.unwrap_or_else(|| model.to_string());
        let estimated_tokens: u64 = documents
            .iter()
            .flat_map(|d| d.chunks.iter())
            .map(|c| estimate_tokens(c) as u64)
            .sum();
        let total_tokens = parsed
            .usage
            .map(|u| u.total_tokens)
            .filter(|&t| t > 0)
            .unwrap_or(estimated_tokens);
        let cost_usd =
            (total_tokens as f64 / 1_000_000.0) * voyage_usd_per_1m_tokens(&resolved_model);
        self.spend.lock().record_raw(
            &resolved_model,
            "voyage_context_embed",
            total_tokens,
            0,
            cost_usd,
        )?;

        Ok(VoyageContextEmbedResult {
            document_vectors,
            model: resolved_model,
            total_tokens,
            cost_usd,
        })
    }

    /// Call `POST /v1/rerank` (`rerank-2.5` / `rerank-2.5-lite`).
    /// Rejects fail-closed with ZERO network call if `query_privacy == LocalOnly` OR any candidate
    /// is `LocalOnly` or matched by `.kb/local_only.ignore`.
    pub async fn rerank(
        &self,
        query: &str,
        query_privacy: PrivacyLevel,
        candidates: &[RerankCandidate],
        top_k: Option<usize>,
        model_override: Option<&str>,
    ) -> KbResult<VoyageRerankResult> {
        let model = model_override.unwrap_or(&self.config.rerank_model);
        let mut privacy_refs: Vec<(PrivacyLevel, Option<&str>)> =
            Vec::with_capacity(candidates.len() + 1);
        privacy_refs.push((query_privacy, None));
        for c in candidates {
            privacy_refs.push((c.privacy, Some(c.rel_path.as_str())));
        }
        self.preflight_guard(model, &privacy_refs)?;

        if candidates.is_empty() {
            return Ok(VoyageRerankResult {
                scores: Vec::new(),
                model: model.to_string(),
                total_tokens: 0,
                cost_usd: 0.0,
            });
        }

        let api_key = self.require_api_key().await?;
        let documents: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        let mut payload = serde_json::json!({
            "model": model,
            "query": query,
            "documents": documents,
            "truncation": true,
        });
        if let Some(k) = top_k {
            payload["top_k"] = serde_json::json!(k);
        }

        let url = self.endpoint_url("rerank");
        let raw_body = self.post_json(&url, &api_key, &payload).await?;
        let parsed: VoyageRerankResponse = serde_json::from_str(&raw_body)
            .map_err(|e| KbError::Internal(format!("invalid Voyage /v1/rerank json: {e}")))?;

        let mut indexed: Vec<(usize, RerankScore)> = Vec::with_capacity(parsed.data.len());
        for row in parsed.data {
            let Some(cand) = candidates.get(row.index) else {
                return Err(KbError::Internal(format!(
                    "Voyage /v1/rerank returned out-of-bounds index {} for {} candidates",
                    row.index,
                    candidates.len()
                )));
            };
            if !row.relevance_score.is_finite() {
                return Err(KbError::Internal(
                    "Voyage /v1/rerank returned non-finite relevance_score".into(),
                ));
            }
            indexed.push((
                row.index,
                RerankScore {
                    chunk_id: cand.chunk_id.clone(),
                    score: row.relevance_score.clamp(0.0, 1.0),
                    from_cloud: true,
                },
            ));
        }
        indexed.sort_by(|(idx_a, a), (idx_b, b)| {
            cmp_score_desc(a.score, b.score).then_with(|| idx_a.cmp(idx_b))
        });

        let resolved_model = parsed.model.unwrap_or_else(|| model.to_string());
        let estimated_tokens: u64 = (estimate_tokens(query) as u64)
            + candidates
                .iter()
                .map(|c| estimate_tokens(&c.text) as u64)
                .sum::<u64>();
        let total_tokens = parsed
            .usage
            .map(|u| u.total_tokens)
            .filter(|&t| t > 0)
            .unwrap_or(estimated_tokens);
        let cost_usd =
            (total_tokens as f64 / 1_000_000.0) * voyage_usd_per_1m_tokens(&resolved_model);
        self.spend.lock().record_raw(
            &resolved_model,
            "voyage_rerank",
            total_tokens,
            0,
            cost_usd,
        )?;

        Ok(VoyageRerankResult {
            scores: indexed.into_iter().map(|(_, s)| s).collect(),
            model: resolved_model,
            total_tokens,
            cost_usd,
        })
    }
}

fn build_http_client(timeout_ms: u64, http2_prior_knowledge: bool) -> KbResult<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .http2_adaptive_window(true)
        .timeout(Duration::from_millis(timeout_ms.max(100)));
    if http2_prior_knowledge {
        builder = builder.http2_prior_knowledge();
    }
    builder
        .build()
        .map_err(|e| KbError::Internal(format!("failed to build Voyage HTTP/2 client: {e}")))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::post;
    use axum::{Json, Router};
    use kb_core::{DocStatus, TrustTier};
    use tempfile::TempDir;

    use super::*;

    #[derive(Clone)]
    struct MockVoyageState {
        hits: Arc<AtomicUsize>,
        expected_key: String,
        force_402: Arc<std::sync::atomic::AtomicBool>,
        last_bodies: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    }

    async fn handle_embeddings(
        State(state): State<MockVoyageState>,
        headers: HeaderMap,
        Json(body): Json<serde_json::Value>,
    ) -> (StatusCode, Json<serde_json::Value>) {
        state.hits.fetch_add(1, Ordering::SeqCst);
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != format!("Bearer {}", state.expected_key) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "detail": "bad api key" })),
            );
        }
        if state.force_402.load(Ordering::SeqCst) {
            return (
                StatusCode::PAYMENT_REQUIRED,
                Json(serde_json::json!({ "detail": "payment required" })),
            );
        }
        state
            .last_bodies
            .lock()
            .push(("embeddings".into(), body.clone()));
        let inputs = body["input"].as_array().cloned().unwrap_or_default();
        let dim = body["output_dimension"].as_u64().unwrap_or(4) as usize;
        // Return indices in reverse order to verify sorting by `index`.
        let mut data = Vec::new();
        for idx in (0..inputs.len()).rev() {
            let mut vec = vec![0.0f32; dim];
            vec[0] = (idx + 1) as f32 * 3.0;
            if dim > 1 {
                vec[1] = 4.0;
            }
            data.push(serde_json::json!({
                "object": "embedding",
                "index": idx,
                "embedding": vec,
            }));
        }
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "object": "list",
                "model": body["model"].as_str().unwrap_or("voyage-4-large"),
                "data": data,
                "usage": { "total_tokens": 1000 }
            })),
        )
    }

    async fn handle_context_embeddings(
        State(state): State<MockVoyageState>,
        headers: HeaderMap,
        Json(body): Json<serde_json::Value>,
    ) -> (StatusCode, Json<serde_json::Value>) {
        state.hits.fetch_add(1, Ordering::SeqCst);
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != format!("Bearer {}", state.expected_key) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "detail": "bad api key" })),
            );
        }
        state
            .last_bodies
            .lock()
            .push(("contextualizedembeddings".into(), body.clone()));
        let docs = body["inputs"].as_array().cloned().unwrap_or_default();
        let dim = body["output_dimension"].as_u64().unwrap_or(4) as usize;
        let mut doc_rows = Vec::new();
        for (doc_idx, doc_val) in docs.iter().enumerate().rev() {
            let chunks = doc_val.as_array().cloned().unwrap_or_default();
            let mut chunk_rows = Vec::new();
            for chunk_idx in (0..chunks.len()).rev() {
                let mut vec = vec![0.0f32; dim];
                vec[0] = (doc_idx + 1) as f32;
                if dim > 1 {
                    vec[1] = (chunk_idx + 1) as f32;
                }
                chunk_rows.push(serde_json::json!({
                    "object": "embedding",
                    "index": chunk_idx,
                    "embedding": vec,
                }));
            }
            doc_rows.push(serde_json::json!({
                "object": "list",
                "index": doc_idx,
                "data": chunk_rows,
            }));
        }
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "object": "list",
                "model": body["model"].as_str().unwrap_or("voyage-context-3"),
                "data": doc_rows,
                "usage": { "total_tokens": 2000 }
            })),
        )
    }

    async fn handle_rerank(
        State(state): State<MockVoyageState>,
        headers: HeaderMap,
        Json(body): Json<serde_json::Value>,
    ) -> (StatusCode, Json<serde_json::Value>) {
        state.hits.fetch_add(1, Ordering::SeqCst);
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != format!("Bearer {}", state.expected_key) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "detail": "bad api key" })),
            );
        }
        state
            .last_bodies
            .lock()
            .push(("rerank".into(), body.clone()));
        let docs = body["documents"].as_array().cloned().unwrap_or_default();
        let mut rows: Vec<serde_json::Value> = docs
            .iter()
            .enumerate()
            .map(|(idx, d)| {
                let text = d.as_str().unwrap_or("");
                let score = if text.contains("RaBitQ") { 0.94 } else { 0.21 };
                serde_json::json!({
                    "index": idx,
                    "relevance_score": score,
                })
            })
            .collect();
        if let Some(top_k) = body["top_k"].as_u64() {
            rows.sort_by(|a, b| {
                let sa = a["relevance_score"].as_f64().unwrap_or(0.0);
                let sb = b["relevance_score"].as_f64().unwrap_or(0.0);
                sb.total_cmp(&sa)
            });
            rows.truncate(top_k as usize);
        }
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "object": "list",
                "model": body["model"].as_str().unwrap_or("rerank-2.5"),
                "data": rows,
                "usage": { "total_tokens": 500 }
            })),
        )
    }

    async fn spawn_mock_voyage_server(expected_key: &str) -> (String, MockVoyageState) {
        let state = MockVoyageState {
            hits: Arc::new(AtomicUsize::new(0)),
            expected_key: expected_key.to_string(),
            force_402: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_bodies: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/embeddings", post(handle_embeddings))
            .route(
                "/v1/contextualizedembeddings",
                post(handle_context_embeddings),
            )
            .route("/v1/rerank", post(handle_rerank))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/v1"), state)
    }

    #[tokio::test]
    async fn voyage_http2_client_exercises_all_three_endpoints_and_records_spend() {
        let dir = TempDir::new().unwrap();
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let (base_url, state) = spawn_mock_voyage_server("pa-secret-voyage-test-key").await;

        let cfg = TierCConfig {
            enabled: true,
            api_base_url: base_url,
            mrl_dim: 8,
            ..Default::default()
        };
        let client = VoyageClient::new(cfg, PolicyConfig::default(), Arc::clone(&spend))
            .unwrap()
            .with_http2_prior_knowledge()
            .unwrap()
            .with_api_key("pa-secret-voyage-test-key");

        // Secret must NEVER appear in Debug output.
        let dbg = format!("{client:?}");
        assert!(!dbg.contains("pa-secret-voyage-test-key"));
        assert!(dbg.contains("<redacted>"));

        // 1. POST /v1/embeddings
        let items = vec![
            VoyageEmbedItem::standard("first chunk", Some("wiki/a.md".into())),
            VoyageEmbedItem::standard("second chunk", Some("wiki/b.md".into())),
        ];
        let emb = client
            .embed(&items, VoyageInputType::Document, Some(8), None)
            .await
            .unwrap();
        assert_eq!(emb.vectors.len(), 2);
        assert_eq!(emb.vectors[0].len(), 8);
        assert!((emb.vectors[0][0] - 0.6).abs() < 1e-4);
        assert!((emb.vectors[0][1] - 0.8).abs() < 1e-4);
        assert_eq!(emb.model, "voyage-4-large");
        assert_eq!(emb.total_tokens, 1000);
        assert!((emb.cost_usd - 0.00012).abs() < 1e-9);

        // 2. POST /v1/contextualizedembeddings
        let docs = vec![
            VoyageContextDocument {
                chunks: vec!["doc1 c1".into(), "doc1 c2".into()],
                privacy: PrivacyLevel::Standard,
                rel_path: Some("wiki/doc1.md".into()),
            },
            VoyageContextDocument {
                chunks: vec!["doc2 c1".into()],
                privacy: PrivacyLevel::Standard,
                rel_path: Some("wiki/doc2.md".into()),
            },
        ];
        let ctx = client
            .embed_contextualized(&docs, VoyageInputType::Document, Some(8), None)
            .await
            .unwrap();
        assert_eq!(ctx.document_vectors.len(), 2);
        assert_eq!(ctx.document_vectors[0].len(), 2);
        assert_eq!(ctx.document_vectors[1].len(), 1);
        assert_eq!(ctx.model, "voyage-context-3");
        assert_eq!(ctx.total_tokens, 2000);

        // 3. POST /v1/rerank
        let cands = vec![
            RerankCandidate {
                chunk_id: "c1".into(),
                doc_id: "d1".into(),
                rel_path: "wiki/other.md".into(),
                section_path: "# Other".into(),
                text: "Unrelated note about coffee.".into(),
                prior_score: 0.5,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
            RerankCandidate {
                chunk_id: "c2".into(),
                doc_id: "d2".into(),
                rel_path: "wiki/lance.md".into(),
                section_path: "# LanceDB".into(),
                text: "LanceDB IVF_RQ RaBitQ quantization.".into(),
                prior_score: 0.4,
                status: DocStatus::Active,
                trust_tier: TrustTier::TrustedLocal,
                privacy: PrivacyLevel::Standard,
            },
        ];
        let rerank = client
            .rerank("RaBitQ", PrivacyLevel::Standard, &cands, Some(2), None)
            .await
            .unwrap();
        assert_eq!(rerank.scores.len(), 2);
        assert_eq!(rerank.scores[0].chunk_id, "c2");
        assert!(rerank.scores[0].from_cloud);
        assert!(rerank.scores[0].score > 0.9);
        assert_eq!(rerank.model, "rerank-2.5");
        assert_eq!(state.hits.load(Ordering::SeqCst), 3);

        let spend_status = spend.lock().status().unwrap();
        assert_eq!(spend_status.month_input_tokens, 3500);
        assert!(spend_status.month_usd > 0.0);
    }

    #[tokio::test]
    async fn voyage_blocks_local_only_and_fenced_paths_with_zero_network_egress() {
        let dir = TempDir::new().unwrap();
        let ignore_path = dir.path().join(".kb").join("local_only.ignore");
        std::fs::create_dir_all(ignore_path.parent().unwrap()).unwrap();
        std::fs::write(&ignore_path, "secrets/**\n").unwrap();

        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let (base_url, state) = spawn_mock_voyage_server("test-key").await;

        let cfg = TierCConfig {
            enabled: true,
            api_base_url: base_url,
            mrl_dim: 8,
            ..Default::default()
        };
        let client = VoyageClient::new(cfg, PolicyConfig::default(), spend)
            .unwrap()
            .with_api_key("test-key")
            .with_vault_privacy_fence(dir.path().to_path_buf(), ignore_path);

        // 1. Explicit PrivacyLevel::LocalOnly in embed -> blocked, ZERO network calls
        let mixed = vec![
            VoyageEmbedItem::standard("public", Some("wiki/public.md".into())),
            VoyageEmbedItem::local_only("top secret", Some("wiki/private.md".into())),
        ];
        let err = client
            .embed(&mixed, VoyageInputType::Document, Some(8), None)
            .await
            .unwrap_err();
        assert_eq!(err.code(), "POLICY_PRIVACY_BLOCKED");
        assert_eq!(state.hits.load(Ordering::SeqCst), 0);

        // 2. Path matched by `.kb/local_only.ignore` in contextualized embed -> blocked, ZERO calls
        let fenced_doc = vec![VoyageContextDocument {
            chunks: vec!["prod credentials".into()],
            privacy: PrivacyLevel::Standard,
            rel_path: Some("secrets/prod.md".into()),
        }];
        let err2 = client
            .embed_contextualized(&fenced_doc, VoyageInputType::Document, Some(8), None)
            .await
            .unwrap_err();
        assert_eq!(err2.code(), "POLICY_PRIVACY_BLOCKED");
        assert_eq!(state.hits.load(Ordering::SeqCst), 0);

        // 3. LocalOnly query or candidate in rerank -> blocked, ZERO calls
        let cand = RerankCandidate {
            chunk_id: "c1".into(),
            doc_id: "d1".into(),
            rel_path: "secrets/api.md".into(),
            section_path: "# Key".into(),
            text: "secret key".into(),
            prior_score: 0.5,
            status: DocStatus::Active,
            trust_tier: TrustTier::TrustedLocal,
            privacy: PrivacyLevel::Standard,
        };
        let err3 = client
            .rerank("query", PrivacyLevel::Standard, &[cand], None, None)
            .await
            .unwrap_err();
        assert_eq!(err3.code(), "POLICY_PRIVACY_BLOCKED");
        assert_eq!(state.hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn voyage_enforces_spend_breaker_before_network_and_trips_on_http_402() {
        let dir = TempDir::new().unwrap();
        let spend = Arc::new(Mutex::new(
            SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
        ));
        let (base_url, state) = spawn_mock_voyage_server("test-key").await;

        let cfg = TierCConfig {
            enabled: true,
            api_base_url: base_url,
            mrl_dim: 8,
            ..Default::default()
        };
        let client = VoyageClient::new(cfg, PolicyConfig::default(), Arc::clone(&spend))
            .unwrap()
            .with_api_key("test-key");

        let item = vec![VoyageEmbedItem::standard("hello", Some("wiki/a.md".into()))];

        // 1. HTTP 402 trips billing_paused breaker
        state.force_402.store(true, Ordering::SeqCst);
        let err_402 = client
            .embed(&item, VoyageInputType::Query, Some(8), None)
            .await
            .unwrap_err();
        assert!(err_402.to_string().contains("402"));
        assert!(spend.lock().status().unwrap().billing_paused);
        assert_eq!(state.hits.load(Ordering::SeqCst), 1);

        // 2. Subsequent call is blocked BEFORE network call (hits remains 1!)
        state.force_402.store(false, Ordering::SeqCst);
        let err_paused = client
            .embed(&item, VoyageInputType::Query, Some(8), None)
            .await
            .unwrap_err();
        assert!(err_paused.to_string().contains("SPEND_CAP_EXCEEDED"));
        assert_eq!(state.hits.load(Ordering::SeqCst), 1);

        // 3. Clear 402 breaker, exceed 10m burst cap ($2.00) -> blocked BEFORE network call!
        spend.lock().clear_billing_paused().unwrap();
        spend
            .lock()
            .record_raw("voyage-4-large", "voyage_embed", 20_000_000, 0, 2.40)
            .unwrap();
        let err_cap = client
            .embed(&item, VoyageInputType::Query, Some(8), None)
            .await
            .unwrap_err();
        assert!(err_cap.to_string().contains("SPEND_CAP_EXCEEDED"));
        assert_eq!(state.hits.load(Ordering::SeqCst), 1);
    }
}
