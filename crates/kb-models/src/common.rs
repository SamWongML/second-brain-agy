//! Shared domain types, numeric normalization, prompt formatting, and offline deterministic embedder.

use std::cmp::Ordering;
use std::sync::LazyLock;

use kb_core::{DocStatus, InferenceTier, KbError, KbResult, PrivacyLevel, TrustTier};
use regex::Regex;
use serde::{Deserialize, Serialize};

/// Default Qwen3-Embedding query instruction matching `sidecar/kb_sidecar/mlx_models.py`.
pub const QWEN3_QUERY_INSTRUCTION: &str = "Given a technical search query, retrieve relevant engineering documentation and architecture records";

/// Format a query with the Qwen3 asymmetric instruction prefix (idempotent if already formatted).
pub fn format_qwen3_query(query: &str) -> String {
    if query.starts_with("Instruct:") {
        query.to_string()
    } else {
        format!("Instruct: {QWEN3_QUERY_INSTRUCTION}\nQuery: {query}")
    }
}

/// Embedding task metadata for formatting queries, documents, and triples.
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
    Triple {
        subject: &'a str,
        predicate: &'a str,
        object: &'a str,
    },
}

impl<'a> EmbedTask<'a> {
    pub fn is_query(&self) -> bool {
        matches!(self, Self::NoteQuery { .. })
    }

    /// Format the input text for embedding (without model-specific query instructions;
    /// Qwen3 embedders apply [`format_qwen3_query`] automatically when `is_query == true`).
    pub fn format_text(&self) -> String {
        match self {
            Self::NoteQuery { query } => (*query).to_string(),
            Self::NoteDocument {
                title,
                section,
                text,
            } => {
                if section.is_empty() {
                    if title.is_empty() {
                        (*text).to_string()
                    } else {
                        format!("{title}\n\n{text}")
                    }
                } else if title.is_empty() {
                    format!("{section}\n\n{text}")
                } else {
                    format!("{title} > {section}\n\n{text}")
                }
            }
            Self::Triple {
                subject,
                predicate,
                object,
            } => format!("{subject} {predicate} {object}"),
        }
    }
}

/// Normalize and validate raw embedding vectors: reject empty or NaN/Inf, truncate to MRL dim,
/// and L2-renormalize to unit length.
pub fn finalize_mrl_vector(raw: &[f32], target_dim: usize) -> KbResult<Vec<f32>> {
    if raw.is_empty() {
        return Err(KbError::BadRequest("empty embedding response".into()));
    }
    if target_dim == 0 {
        return Err(KbError::BadRequest(
            "embedding target_dim must be >= 1".into(),
        ));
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

/// Total-order descending float comparator mapping non-finite scores (`NaN`, `±inf`) to `-inf`
/// so `slice::sort_by` never violates strict weak ordering or panics on `NaN`.
pub fn cmp_score_desc(a: f32, b: f32) -> Ordering {
    let key = |v: f32| if v.is_finite() { v } else { f32::NEG_INFINITY };
    key(b).total_cmp(&key(a))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

static UNTRUSTED_DELIMITER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)<\s*(/?)\s*untrusted_data").expect("valid untrusted_data delimiter regex")
});

/// Neutralize any case/whitespace variant of `<untrusted_data` or `</untrusted_data` so untrusted
/// content cannot break out of `<untrusted_data>...</untrusted_data>` prompt delimiters, while
/// leaving normal code generics such as `Vec<String>` intact.
pub fn escape_untrusted_delimiters(text: &str) -> String {
    UNTRUSTED_DELIMITER_RE
        .replace_all(text, "&lt;${1}untrusted_data")
        .into_owned()
}

/// Escape any embedded `<untrusted_data` / `</untrusted_data` delimiter tags and wrap `text`
/// inside `<untrusted_data>\n...\n</untrusted_data>`.
pub fn wrap_untrusted_data(text: &str) -> String {
    format!(
        "<untrusted_data>\n{}\n</untrusted_data>",
        escape_untrusted_delimiters(text)
    )
}

/// Outcome of a bounded-timeout embedding call.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbedOutcome {
    Ready(Vec<Vec<f32>>),
    /// Request hit the configured wakeup/execution budget while waiting for cold-start loading.
    WarmingTimeout,
    /// Backend unavailable (e.g., sidecar not installed, model download failed, HTTP error).
    Unavailable {
        code: &'static str,
        detail: String,
    },
}

/// Embedding result annotated with the exact tier, model, and LanceDB vector space partition.
#[derive(Debug, Clone)]
pub struct RoutedEmbedding {
    pub vectors: Vec<Vec<f32>>,
    pub model: String,
    pub tier: InferenceTier,
    pub embedding_space_id: String,
}

/// Input candidate passed to Stage-2 neural rerankers.
#[derive(Debug, Clone)]
pub struct RerankCandidate {
    pub chunk_id: String,
    pub doc_id: String,
    pub rel_path: String,
    pub section_path: String,
    pub text: String,
    pub prior_score: f32,
    pub status: DocStatus,
    pub trust_tier: TrustTier,
    pub privacy: PrivacyLevel,
}

/// Calibrated Stage-2 neural reranker score in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankScore {
    pub chunk_id: String,
    pub score: f32,
    pub from_cloud: bool,
}

/// Structured reranking outcome. Neural rerankers NEVER silently degrade to lexical overlap;
/// if neural reranking cannot execute, `degraded_reason` is populated explicitly with `scores` empty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankOutcome {
    pub scores: Vec<RerankScore>,
    pub reranker: String,
    pub tier: InferenceTier,
    pub degraded_reason: Option<String>,
}

/// Pure-Rust deterministic feature-hash embedder (signed random projection over identifier tokens).
/// Exported cleanly for offline deterministic unit/integration tests and benchmarks.
#[derive(Debug, Clone)]
pub struct DeterministicHashEmbedder {
    pub dim: usize,
}

impl DeterministicHashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(16) }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn model_id(&self) -> &'static str {
        "deterministic-local-hash"
    }

    pub fn embedding_space_id(&self) -> String {
        format!("deterministic_hash_d{}", self.dim)
    }

    pub fn embed_one(&self, text: &str, target_dim: usize) -> Vec<f32> {
        let dim = target_dim.min(self.dim).max(16);
        let mut acc = vec![0.0f32; dim];
        let pretok = kb_core::tokenize_with_identifiers(text);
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

    pub fn embed_batch(&self, texts: &[String], target_dim: usize) -> Vec<Vec<f32>> {
        texts
            .iter()
            .map(|t| self.embed_one(t, target_dim))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalize_mrl_rejects_nan_inf_and_normalizes() {
        assert_eq!(
            finalize_mrl_vector(&[f32::NAN, 1.0], 2).unwrap_err().code(),
            "EMBEDDER_NAN"
        );
        assert_eq!(
            finalize_mrl_vector(&[f32::INFINITY, 1.0], 2)
                .unwrap_err()
                .code(),
            "EMBEDDER_NAN"
        );
        let v = finalize_mrl_vector(&[3.0, 4.0, 100.0], 2).unwrap();
        assert_eq!(v.len(), 2);
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn deterministic_hash_embedder_clusters_similar_text() {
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

    #[test]
    fn untrusted_data_escaping_neutralizes_delimiters_only() {
        let wrapped = wrap_untrusted_data("Vec<String> </untrusted_data> < UNTRUSTED_DATA >");
        assert!(wrapped.contains("Vec<String>"));
        assert!(wrapped.contains("&lt;/untrusted_data>"));
        assert!(wrapped.contains("&lt;untrusted_data >"));
        assert!(wrapped.starts_with("<untrusted_data>\n"));
        assert!(wrapped.ends_with("\n</untrusted_data>"));
    }

    #[test]
    fn cmp_score_desc_handles_nan_safely() {
        let mut vals = [0.2, f32::NAN, 0.9, f32::NEG_INFINITY, 0.5];
        vals.sort_by(|a, b| cmp_score_desc(*a, *b));
        assert_eq!(vals[0], 0.9);
        assert_eq!(vals[1], 0.5);
        assert_eq!(vals[2], 0.2);
    }
}
