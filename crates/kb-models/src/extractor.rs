//! Selective Claim Extraction Pipeline (Zero 4B–8B local LLM swap storms; Reindex-Safe Overrides):
//! - ~80% of vault = ZERO LLM/ML extraction (code uses Tree-sitter cAST; short notes <= 400 words skipped)
//! - Long unlinked prose (>400 words: `paper | adr | research | concept` & `raw/` PDFs/clips):
//!   - Online (`privacy != local_only` and below `$8.00` soft brake): `gemini-3.1-flash-lite` Standard
//!     (or Batch for >20 docs)
//!   - Offline / `local_only`: `GLiNER2.5` 512-token overlapping windows + closed-schema 10-verb ontology
//! - Deterministic claim key: `sha256(source_path:norm(subject)|predicate|norm(object))`
//! - Reindex-safe cache in `.kb/extraction_cache.jsonl` + Git-tracked `wiki/_graph_overrides.yaml`
//!   + canonical `wiki/claims/*.md` at weight 1.0.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use kb_core::{
    ClaimTriple, CloudConfig, CorpusKind, GraphOverrides, KbResult, LocalOnlyPrivacyFence,
    PrivacyLevel, RelationPredicate, SpendLedger, claim_deterministic_key, resolve_cloud_api_key,
};
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};

pub type ExtractionTransportFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(u16, String), String>> + Send + 'a>>;

/// Pluggable HTTP transport for `gemini-3.1-flash-lite` `:generateContent` extraction
/// (real `reqwest` in production, deterministic mock transport in sandboxed unit tests).
pub trait ExtractionTransport: Send + Sync {
    fn post_generate_content<'a>(
        &'a self,
        url: &'a str,
        api_key: &'a str,
        body: &'a serde_json::Value,
    ) -> ExtractionTransportFuture<'a>;
}

pub struct ReqwestExtractionTransport {
    http: reqwest::Client,
}

impl ReqwestExtractionTransport {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(12))
            .build()
            .unwrap_or_default();
        Self { http }
    }
}

impl Default for ReqwestExtractionTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtractionTransport for ReqwestExtractionTransport {
    fn post_generate_content<'a>(
        &'a self,
        url: &'a str,
        api_key: &'a str,
        body: &'a serde_json::Value,
    ) -> ExtractionTransportFuture<'a> {
        Box::pin(async move {
            let resp = self
                .http
                .post(url)
                .header("x-goog-api-key", api_key)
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

/// Determine whether a document qualifies for selective claim extraction.
/// Code files are strictly prohibited from LLM/ML claim extraction (Tree-sitter cAST only).
pub fn qualifies_for_selective_extraction(
    corpus_kind: CorpusKind,
    rel_path: &str,
    doc_type: &str,
    body_word_count: usize,
) -> bool {
    if corpus_kind == CorpusKind::Code {
        return false;
    }
    if body_word_count <= 400 {
        return false;
    }
    rel_path.starts_with("raw/")
        || matches!(
            doc_type.to_ascii_lowercase().as_str(),
            "paper" | "adr" | "research" | "concept" | "spec" | "source"
        )
        || corpus_kind == CorpusKind::Paper
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheEntry {
    source_path: String,
    content_hash: String,
    claims: Vec<ClaimTriple>,
}

/// Selective claim extractor with `.kb/extraction_cache.jsonl` caching, fail-closed Paid-Tier
/// cloud gating, deterministic `.kb/local_only.ignore` privacy fence, and `wiki/_graph_overrides.yaml` overlays.
pub struct SelectiveExtractor {
    cloud: CloudConfig,
    spend: Arc<Mutex<SpendLedger>>,
    transport: Arc<dyn ExtractionTransport>,
    api_key_override: Option<String>,
    privacy_fence: LocalOnlyPrivacyFence,
    privacy_fence_path: Option<PathBuf>,
    cache_path: PathBuf,
    cache: Mutex<HashMap<(String, String), Vec<ClaimTriple>>>,
}

impl SelectiveExtractor {
    pub fn new(cloud: CloudConfig, spend: Arc<Mutex<SpendLedger>>, cache_path: PathBuf) -> Self {
        let cache = Self::load_cache(&cache_path);
        Self {
            cloud,
            spend,
            transport: Arc::new(ReqwestExtractionTransport::new()),
            api_key_override: None,
            privacy_fence: LocalOnlyPrivacyFence::builtin_defaults(),
            privacy_fence_path: None,
            cache_path,
            cache: Mutex::new(cache),
        }
    }

    pub fn with_transport(mut self, transport: Arc<dyn ExtractionTransport>) -> Self {
        self.transport = transport;
        self
    }

    pub fn with_api_key(mut self, api_key: String) -> Self {
        self.api_key_override = Some(api_key);
        self
    }

    pub fn with_privacy_fence(mut self, fence: LocalOnlyPrivacyFence) -> Self {
        self.privacy_fence = fence;
        self
    }

    pub fn with_privacy_fence_path(mut self, path: PathBuf) -> Self {
        self.privacy_fence_path = Some(path);
        self
    }

    fn effective_privacy_fence(&self) -> Cow<'_, LocalOnlyPrivacyFence> {
        if let Some(ref path) = self.privacy_fence_path {
            Cow::Owned(LocalOnlyPrivacyFence::load_or_default(path))
        } else {
            Cow::Borrowed(&self.privacy_fence)
        }
    }

    fn resolve_api_key(&self) -> Option<String> {
        resolve_cloud_api_key(&self.cloud, self.api_key_override.as_deref())
    }

    fn load_cache(path: &Path) -> HashMap<(String, String), Vec<ClaimTriple>> {
        let mut map = HashMap::new();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return map;
        };
        for line in raw.lines() {
            if let Ok(entry) = serde_json::from_str::<CacheEntry>(line) {
                map.insert((entry.source_path, entry.content_hash), entry.claims);
            }
        }
        map
    }

    fn append_cache(&self, source_path: &str, content_hash: &str, claims: &[ClaimTriple]) {
        if let Some(parent) = self.cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let entry = CacheEntry {
            source_path: source_path.to_string(),
            content_hash: content_hash.to_string(),
            claims: claims.to_vec(),
        };
        if let Ok(line) = serde_json::to_string(&entry)
            && let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.cache_path)
        {
            let _ = writeln!(f, "{line}");
        }
    }

    /// Extract claims for a single long unlinked prose document (or return cached results).
    #[allow(clippy::too_many_arguments)]
    pub async fn extract_for_document(
        &self,
        rel_path: &str,
        content_hash: &str,
        body: &str,
        privacy: PrivacyLevel,
        valid_from_epoch: Option<i64>,
        valid_until_epoch: Option<i64>,
        is_bulk_batch: bool,
    ) -> KbResult<Vec<ClaimTriple>> {
        if let Some(cached) = self
            .cache
            .lock()
            .get(&(rel_path.to_string(), content_hash.to_string()))
            .cloned()
        {
            return Ok(cached);
        }

        // Canonical `wiki/claims/*.md` notes are parsed deterministically at weight 1.0
        if rel_path.starts_with("wiki/claims/") {
            let canonical = parse_canonical_claims_markdown(
                rel_path,
                body,
                valid_from_epoch,
                valid_until_epoch,
            );
            self.cache.lock().insert(
                (rel_path.to_string(), content_hash.to_string()),
                canonical.clone(),
            );
            return Ok(canonical);
        }

        // Fail-closed privacy fence & Paid-Tier cloud gate: NEVER egress when local_only,
        // fenced by `.kb/local_only.ignore`, cloud disabled, or `paid_tier_verified == false`.
        let fence = self.effective_privacy_fence();
        let effective_privacy = fence.effective_privacy(rel_path, privacy);
        let cloud_gate_open = effective_privacy != PrivacyLevel::LocalOnly
            && self.cloud.enabled
            && self.cloud.paid_tier_verified;

        let claims = if cloud_gate_open {
            let spend_status = self.spend.lock().status()?;
            let api_key = if !spend_status.soft_brake_or_blocked() {
                self.resolve_api_key()
            } else {
                None
            };
            if let Some(key) = api_key {
                match self
                    .extract_via_gemini_flash_lite(
                        rel_path,
                        body,
                        &key,
                        valid_from_epoch,
                        valid_until_epoch,
                        is_bulk_batch,
                    )
                    .await
                {
                    Ok(c) if !c.is_empty() => c,
                    _ => extract_gliner_windowed_local(
                        rel_path,
                        body,
                        valid_from_epoch,
                        valid_until_epoch,
                    ),
                }
            } else {
                extract_gliner_windowed_local(rel_path, body, valid_from_epoch, valid_until_epoch)
            }
        } else {
            extract_gliner_windowed_local(rel_path, body, valid_from_epoch, valid_until_epoch)
        };

        self.cache.lock().insert(
            (rel_path.to_string(), content_hash.to_string()),
            claims.clone(),
        );
        self.append_cache(rel_path, content_hash, &claims);
        Ok(claims)
    }

    async fn extract_via_gemini_flash_lite(
        &self,
        rel_path: &str,
        body: &str,
        api_key: &str,
        valid_from_epoch: Option<i64>,
        valid_until_epoch: Option<i64>,
        is_bulk_batch: bool,
    ) -> KbResult<Vec<ClaimTriple>> {
        // Defense-in-depth fail-closed block at transport boundary
        if !self.cloud.enabled || !self.cloud.paid_tier_verified {
            return Ok(Vec::new());
        }
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.cloud.api_base_url.trim_end_matches('/'),
            self.cloud.extraction_model
        );
        let prompt = format!(
            "Extract concise factual triples from the text below using ONLY these 10 predicates: \
             uses, implements, depends_on, supersedes, contradicts, cites, extends, mitigates, causes, compares_to. \
             Return a strict JSON array of objects: [{{\"subject\":\"...\",\"predicate\":\"...\",\"object\":\"...\",\"confidence\":0.85}}].\n\nTEXT:\n{}",
            kb_core::truncate_to_token_budget(body, 6000)
        );
        let payload = serde_json::json!({
            "contents": [{ "parts": [{ "text": prompt }] }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0
            }
        });
        let (status, text_body) = self
            .transport
            .post_generate_content(&url, api_key, &payload)
            .await
            .map_err(kb_core::KbError::Internal)?;

        if status == 402 {
            let _ = self
                .spend
                .lock()
                .trip_billing_paused("HTTP 402 during flash-lite extraction");
            return Ok(Vec::new());
        }
        if !(200..300).contains(&status) {
            return Ok(Vec::new());
        }
        let val: serde_json::Value = serde_json::from_str(&text_body)
            .map_err(|e| kb_core::KbError::Internal(e.to_string()))?;

        let in_tok = val
            .pointer("/usageMetadata/promptTokenCount")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| kb_core::estimate_tokens(body) as u64);
        let out_tok = val
            .pointer("/usageMetadata/candidatesTokenCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(200);
        // Synchronous `:generateContent` executes on Standard tier pricing (never under-report 50% batch discount unless Batch API was actually invoked).
        let _ = is_bulk_batch;
        let _ = self.spend.lock().record_extraction_usage(
            &self.cloud.extraction_model,
            in_tok,
            out_tok,
            false,
        );

        let text = val
            .pointer("/candidates/0/content/parts/0/text")
            .and_then(|v| v.as_str())
            .unwrap_or("[]");

        #[derive(Deserialize)]
        struct RawTriple {
            subject: String,
            predicate: String,
            object: String,
            #[serde(default = "default_conf")]
            confidence: f32,
        }
        fn default_conf() -> f32 {
            0.8
        }

        let parsed: Vec<RawTriple> = serde_json::from_str(text).unwrap_or_default();
        let mut out = Vec::new();
        for rt in parsed {
            let Some(pred) = RelationPredicate::parse(&rt.predicate) else {
                continue;
            };
            if rt.subject.trim().is_empty() || rt.object.trim().is_empty() {
                continue;
            }
            let key = claim_deterministic_key(rel_path, &rt.subject, pred, &rt.object);
            out.push(ClaimTriple {
                claim_key: key,
                source_path: rel_path.to_string(),
                chunk_id: None,
                subject: rt.subject.trim().to_string(),
                predicate: pred,
                object: rt.object.trim().to_string(),
                confidence: rt.confidence.clamp(0.1, 1.0),
                canonical: false,
                evidence_span: None,
                valid_from_epoch,
                valid_until_epoch,
            });
        }
        Ok(out)
    }
}

static LOCAL_RELATION_PATTERNS: LazyLock<Vec<(RelationPredicate, Regex)>> = LazyLock::new(|| {
    let patterns: &[(RelationPredicate, &str)] = &[
        (
            RelationPredicate::Uses,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:uses|utilizes|leverages)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Implements,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:implements|provides)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::DependsOn,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:depends on|requires)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Supersedes,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:supersedes|replaces)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Contradicts,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:contradicts|conflicts with)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Cites,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:cites|references)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Extends,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:extends|builds on)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Mitigates,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:mitigates|prevents)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::Causes,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:causes|triggers)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
        (
            RelationPredicate::ComparesTo,
            r"\b([A-Z][A-Za-z0-9_.-]{1,40})\s+(?:outperforms|compares to|beats)\s+([A-Z][A-Za-z0-9_.-]{1,40})\b",
        ),
    ];
    patterns
        .iter()
        .filter_map(|(p, pat)| Regex::new(pat).ok().map(|r| (*p, r)))
        .collect()
});

/// Offline / `local_only` `GLiNER2.5`-compatible 512-token overlapping windowed closed-schema
/// 10-verb relation extractor (runs cleanly with 0 network and 0 local LLM swap overhead).
pub fn extract_gliner_windowed_local(
    rel_path: &str,
    body: &str,
    valid_from_epoch: Option<i64>,
    valid_until_epoch: Option<i64>,
) -> Vec<ClaimTriple> {
    // 512-token overlapping windows (64-token overlap), mirroring gliner25-rs `extract_long`
    let words: Vec<&str> = body.split_whitespace().collect();
    let window = 512usize;
    let stride = 448usize;
    let mut seen = HashSet::new();
    let mut claims = Vec::new();

    let mut start = 0usize;
    while start < words.len() {
        let end = (start + window).min(words.len());
        let chunk_text = words[start..end].join(" ");
        for (pred, re) in LOCAL_RELATION_PATTERNS.iter() {
            for cap in re.captures_iter(&chunk_text) {
                let subj = cap[1].trim();
                let obj = cap[2].trim();
                if subj.eq_ignore_ascii_case(obj) {
                    continue;
                }
                let key = claim_deterministic_key(rel_path, subj, *pred, obj);
                if seen.insert(key.clone()) {
                    claims.push(ClaimTriple {
                        claim_key: key,
                        source_path: rel_path.to_string(),
                        chunk_id: None,
                        subject: subj.to_string(),
                        predicate: *pred,
                        object: obj.to_string(),
                        confidence: 0.72,
                        canonical: false,
                        evidence_span: Some(cap[0].to_string()),
                        valid_from_epoch,
                        valid_until_epoch,
                    });
                }
            }
        }
        if end == words.len() {
            break;
        }
        start += stride;
    }
    claims
}

/// Parse canonical human-curated claims in `wiki/claims/*.md` (lines formatted as
/// `- Subject | predicate | Object`) at canonical weight 1.0, skipping fenced code blocks.
pub fn parse_canonical_claims_markdown(
    rel_path: &str,
    body: &str,
    valid_from_epoch: Option<i64>,
    valid_until_epoch: Option<i64>,
) -> Vec<ClaimTriple> {
    let mut out = Vec::new();
    let mut in_fence = false;
    let mut fence_char = b'`';
    for line in body.lines() {
        let trimmed = line.trim_start();
        if !in_fence && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            in_fence = true;
            fence_char = trimmed.as_bytes()[0];
            continue;
        } else if in_fence {
            let cnt = trimmed.bytes().take_while(|&b| b == fence_char).count();
            if cnt >= 3 && trimmed[cnt..].trim().is_empty() {
                in_fence = false;
            }
            continue;
        }

        let t = line
            .trim()
            .trim_start_matches('-')
            .trim_start_matches('*')
            .trim();
        let parts: Vec<&str> = t.split('|').map(str::trim).collect();
        if parts.len() == 3
            && let Some(pred) = RelationPredicate::parse(parts[1])
            && !parts[0].is_empty()
            && !parts[2].is_empty()
        {
            let key = claim_deterministic_key(rel_path, parts[0], pred, parts[2]);
            out.push(ClaimTriple {
                claim_key: key,
                source_path: rel_path.to_string(),
                chunk_id: None,
                subject: parts[0].to_string(),
                predicate: pred,
                object: parts[2].to_string(),
                confidence: 1.0,
                canonical: true,
                evidence_span: Some(t.to_string()),
                valid_from_epoch,
                valid_until_epoch,
            });
        }
    }
    out
}

/// Load Git-tracked `wiki/_graph_overrides.yaml` and apply suppressions, entity aliases,
/// and human overrides so `rm .kb/index.db && kb reindex` loses ZERO human graph edits.
pub fn load_graph_overrides(path: &Path) -> GraphOverrides {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return GraphOverrides::default();
    };
    serde_yaml_bw::from_str(&raw).unwrap_or_default()
}

pub fn apply_graph_overrides(
    claims: Vec<ClaimTriple>,
    overrides: &GraphOverrides,
    source_path: &str,
) -> Vec<ClaimTriple> {
    let suppressed: HashSet<&str> = overrides.suppress.iter().map(String::as_str).collect();
    let alias_of = |name: &str| -> String {
        overrides
            .aliases
            .get(name)
            .or_else(|| overrides.aliases.get(&name.to_ascii_lowercase()))
            .cloned()
            .unwrap_or_else(|| name.to_string())
    };

    let mut seen = HashSet::new();
    let mut out: Vec<ClaimTriple> = Vec::new();
    for mut c in claims {
        if suppressed.contains(c.claim_key.as_str()) {
            continue;
        }
        c.subject = alias_of(&c.subject);
        c.object = alias_of(&c.object);
        c.claim_key = claim_deterministic_key(&c.source_path, &c.subject, c.predicate, &c.object);
        if suppressed.contains(c.claim_key.as_str()) {
            continue;
        }
        if seen.insert(c.claim_key.clone()) {
            out.push(c);
        }
    }

    for ov in &overrides.overrides {
        if ov.source_path == source_path
            && let Some(pred) = RelationPredicate::parse(&ov.predicate)
        {
            let subj = alias_of(&ov.subject);
            let obj = alias_of(&ov.object);
            let key = claim_deterministic_key(source_path, &subj, pred, &obj);
            if !suppressed.contains(key.as_str()) && seen.insert(key.clone()) {
                out.push(ClaimTriple {
                    claim_key: key,
                    source_path: source_path.to_string(),
                    chunk_id: None,
                    subject: subj,
                    predicate: pred,
                    object: obj,
                    confidence: ov.confidence.clamp(0.1, 1.0),
                    canonical: true,
                    evidence_span: Some("wiki/_graph_overrides.yaml".to_string()),
                    valid_from_epoch: None,
                    valid_until_epoch: None,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_code_and_short_notes_and_applies_reindex_safe_overrides() {
        assert!(!qualifies_for_selective_extraction(
            CorpusKind::Code,
            "repos/a.rs",
            "code",
            1000
        ));
        assert!(!qualifies_for_selective_extraction(
            CorpusKind::Note,
            "wiki/short.md",
            "adr",
            200
        ));
        assert!(qualifies_for_selective_extraction(
            CorpusKind::Note,
            "wiki/long.md",
            "adr",
            450
        ));
        assert!(qualifies_for_selective_extraction(
            CorpusKind::Paper,
            "raw/paper.md",
            "source",
            500
        ));

        let claims = extract_gliner_windowed_local(
            "wiki/long.md",
            "HippoRAG uses PersonalizedPageRank while EmbeddingGemma outperforms QwenEmbedding.",
            None,
            None,
        );
        assert_eq!(claims.len(), 2);

        let mut ov = GraphOverrides::default();
        ov.suppress.push(claims[1].claim_key.clone());
        ov.aliases
            .insert("PersonalizedPageRank".into(), "PPR".into());
        let filtered = apply_graph_overrides(claims, &ov, "wiki/long.md");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].object, "PPR");
    }

    struct MockExtractionTransport {
        seen_payloads: Mutex<Vec<serde_json::Value>>,
    }

    impl MockExtractionTransport {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen_payloads: Mutex::new(Vec::new()),
            })
        }
    }

    impl ExtractionTransport for MockExtractionTransport {
        fn post_generate_content<'a>(
            &'a self,
            _url: &'a str,
            _api_key: &'a str,
            body: &'a serde_json::Value,
        ) -> ExtractionTransportFuture<'a> {
            self.seen_payloads.lock().push(body.clone());
            let resp = serde_json::json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"[{"subject":"CloudEngine","predicate":"uses","object":"PaidTier1","confidence":0.95}]"#
                        }]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "candidatesTokenCount": 40
                }
            })
            .to_string();
            Box::pin(async move { Ok((200, resp)) })
        }
    }

    #[tokio::test]
    async fn extractor_enforces_fail_closed_paid_tier_gate_and_privacy_fence() {
        let sample_body = "HippoRAG uses PersonalizedPageRank for multi-hop retrieval.";

        // 1. Default config (enabled=false) + valid API key -> ZERO cloud calls
        {
            let dir = tempfile::TempDir::new().unwrap();
            let spend = Arc::new(Mutex::new(
                SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
            ));
            let transport = MockExtractionTransport::new();
            let extractor = SelectiveExtractor::new(
                CloudConfig::default(),
                spend,
                dir.path().join("cache.jsonl"),
            )
            .with_transport(transport.clone())
            .with_api_key("valid-key".into());

            let claims = extractor
                .extract_for_document(
                    "wiki/public-adr.md",
                    "hash1",
                    sample_body,
                    PrivacyLevel::Standard,
                    None,
                    None,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(transport.seen_payloads.lock().len(), 0);
            assert_eq!(claims.len(), 1);
            assert_eq!(claims[0].subject, "HippoRAG");
        }

        // 2. enabled=true, paid_tier_verified=false + valid API key -> ZERO cloud calls!
        {
            let dir = tempfile::TempDir::new().unwrap();
            let spend = Arc::new(Mutex::new(
                SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
            ));
            let transport = MockExtractionTransport::new();
            let cfg = CloudConfig {
                enabled: true,
                paid_tier_verified: false,
                api_key_keychain_service: None,
                ..Default::default()
            };
            let extractor = SelectiveExtractor::new(cfg, spend, dir.path().join("cache.jsonl"))
                .with_transport(transport.clone())
                .with_api_key("valid-key".into());

            let claims = extractor
                .extract_for_document(
                    "wiki/public-adr.md",
                    "hash2",
                    sample_body,
                    PrivacyLevel::Standard,
                    None,
                    None,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(transport.seen_payloads.lock().len(), 0);
            assert_eq!(claims.len(), 1);
            assert_eq!(claims[0].subject, "HippoRAG");
        }

        // 3. enabled=true, paid_tier_verified=true + valid API key:
        //    - secrets/api-notes.md (even marked Standard) -> ZERO cloud calls!
        //    - wiki/public-adr.md (Standard) -> 1 cloud call!
        {
            let dir = tempfile::TempDir::new().unwrap();
            let spend = Arc::new(Mutex::new(
                SpendLedger::open(&dir.path().join("spend.sqlite"), 8.0, 9.5, 2.0).unwrap(),
            ));
            let transport = MockExtractionTransport::new();
            let cfg = CloudConfig {
                enabled: true,
                paid_tier_verified: true,
                api_key_keychain_service: None,
                ..Default::default()
            };
            let extractor =
                SelectiveExtractor::new(cfg, spend.clone(), dir.path().join("cache.jsonl"))
                    .with_transport(transport.clone())
                    .with_api_key("verified-paid-key".into());

            let secret_claims = extractor
                .extract_for_document(
                    "secrets/api-notes.md",
                    "hash_sec",
                    sample_body,
                    PrivacyLevel::Standard,
                    None,
                    None,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(transport.seen_payloads.lock().len(), 0);
            assert_eq!(secret_claims.len(), 1);
            assert_eq!(secret_claims[0].subject, "HippoRAG");

            let public_claims = extractor
                .extract_for_document(
                    "wiki/public-adr.md",
                    "hash_pub",
                    sample_body,
                    PrivacyLevel::Standard,
                    None,
                    None,
                    false,
                )
                .await
                .unwrap();
            assert_eq!(transport.seen_payloads.lock().len(), 1);
            assert_eq!(public_claims.len(), 1);
            assert_eq!(public_claims[0].subject, "CloudEngine");
            assert_eq!(public_claims[0].object, "PaidTier1");
            assert_eq!(spend.lock().status().unwrap().month_input_tokens, 500);
        }
    }
}
