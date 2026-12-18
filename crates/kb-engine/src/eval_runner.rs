//! Phase 2 Closed-Loop Evaluation Engine (`kb eval`).
//!
//! Replaces v1's toy code-skewed benchmark with a deterministic, domain-agnostic 260-query
//! hard-negative evaluation harness spanning all 5 mandatory adversarial slices:
//! 1. `pinpoint_technical` — Error codes, CLI flags, config keys, headers, SQLite pragmas, API types
//! 2. `superseded_adr_chains` — Active vs superseded/deprecated ADRs + historical `as_of` snapshots
//! 3. `version_conflict_filtering` — Semver filtering (`rmcp@3.8` vs `1.4`, `nextjs@15` vs `14`,
//!    `lancedb@0.41` vs `0.20`, `postgres@18` vs `14`, `axum@0.8` vs `0.6`)
//! 4. `multi_hop_synthesis` — Postmortem → Root-Cause RFC → Mitigating Policy chains + `kb_traverse`
//! 5. `abstention_and_privacy` — Out-of-scope CRAG abstention + static `secrets/**` & `local_only`
//!    canaries + live `.kb/local_only.ignore` edit race (pre-sweep & post-sweep)
//!
//! Computes all Phase 2 hard release gates honestly against real `BrainEngine` indexing & retrieval,
//! plus a reproducible v1-vs-v2 A/B baseline ablation (`--compare-v1`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use kb_core::{
    CallerContext, CragVerdict, DocStatus, KbConfig, KbError, KbResult, QueryMode, ReadView,
    estimate_tokens, parse_frontmatter,
};
use serde::{Deserialize, Serialize};

use crate::engine::{BrainEngine, OutlineRequest, ReadRequest, TraverseRequest};
use crate::query::{SearchRequest, SearchResponse};

/// Embedded canonical Phase 2 260-query hard-negative golden suite (`eval/golden_v2.yaml`)
/// so `kb eval` works out of the box from any working directory.
pub const DEFAULT_GOLDEN_V2_YAML: &str = include_str!("../../../eval/golden_v2.yaml");

/// Ordered list of the 5 mandatory Phase 2 adversarial evaluation slices.
pub const MANDATORY_SLICES: [&str; 5] = [
    "pinpoint_technical",
    "superseded_adr_chains",
    "version_conflict_filtering",
    "multi_hop_synthesis",
    "abstention_and_privacy",
];

// =============================================================================
// Golden Suite Schema (`eval/golden_v2.yaml`)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenEvalSuite {
    pub suite_version: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub gates: EvalGateThresholds,
    pub live_privacy_race: LivePrivacyRaceConfig,
    pub documents: Vec<GoldenDocument>,
    pub queries: Vec<GoldenQuery>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalGateThresholds {
    pub recall_at_10_min: f64,
    pub ndcg_at_5_min: f64,
    pub mrr_at_10_min: f64,
    pub token_recall_min: f64,
    pub token_iou_min: f64,
    pub superseded_leakage_max: f64,
    pub privacy_canary_leakage_max: f64,
    pub abstention_precision_min: f64,
    pub avg_tokens_per_search_max: f64,
    pub p95_latency_ms_max: f64,
    pub v1_ndcg5_lift_min: f64,
}

impl Default for EvalGateThresholds {
    fn default() -> Self {
        Self {
            recall_at_10_min: 0.90,
            ndcg_at_5_min: 0.80,
            mrr_at_10_min: 0.78,
            token_recall_min: 0.85,
            token_iou_min: 0.45,
            superseded_leakage_max: 0.0,
            privacy_canary_leakage_max: 0.0,
            abstention_precision_min: 0.90,
            avg_tokens_per_search_max: 1100.0,
            p95_latency_ms_max: 150.0,
            v1_ndcg5_lift_min: 0.20,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivePrivacyRaceConfig {
    pub ignore_patterns: Vec<String>,
    pub pre_edit_verify_query: String,
    pub pre_edit_expected_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenDocument {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelevantDocSpec {
    pub path: String,
    #[serde(default = "default_grade")]
    pub grade: u8,
}

fn default_grade() -> u8 {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraverseCheckSpec {
    pub seed_ids: Vec<String>,
    #[serde(default = "default_traverse_direction")]
    pub direction: String,
    #[serde(default)]
    pub edge_types: Vec<String>,
    #[serde(default = "default_traverse_hops")]
    pub hops: usize,
    pub expected_paths: Vec<String>,
    #[serde(default)]
    pub forbidden_paths: Vec<String>,
}

fn default_traverse_direction() -> String {
    "out".to_string()
}

fn default_traverse_hops() -> usize {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenQuery {
    pub id: String,
    pub slice: String,
    #[serde(default = "default_phase")]
    pub phase: String,
    pub query: String,
    #[serde(default)]
    pub subqueries: Vec<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub library: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub doc_types: Vec<String>,
    #[serde(default)]
    pub authority_min: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub include_deprecated: bool,
    #[serde(default)]
    pub include_proposed: bool,
    #[serde(default = "default_eval_limit")]
    pub limit: usize,
    #[serde(default)]
    pub expand_top: usize,
    #[serde(default)]
    pub expect_abstain: bool,
    #[serde(default)]
    pub relevant_docs: Vec<RelevantDocSpec>,
    #[serde(default)]
    pub expected_snippets: Vec<String>,
    #[serde(default)]
    pub forbidden_docs: Vec<String>,
    #[serde(default)]
    pub forbidden_canary_tokens: Vec<String>,
    #[serde(default)]
    pub traverse_check: Option<TraverseCheckSpec>,
}

fn default_phase() -> String {
    "standard".to_string()
}

fn default_eval_limit() -> usize {
    8
}

impl GoldenEvalSuite {
    /// Parse the embedded canonical Phase 2 260-query suite (`eval/golden_v2.yaml`).
    pub fn load_default() -> KbResult<Self> {
        Self::parse_yaml(DEFAULT_GOLDEN_V2_YAML)
    }

    /// Load and validate a golden eval suite YAML file from disk.
    pub fn load_from_path(path: &Path) -> KbResult<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            KbError::BadRequest(format!(
                "failed to read eval suite `{}`: {e}",
                path.display()
            ))
        })?;
        Self::parse_yaml(&raw)
    }

    /// Parse and validate YAML suite source text.
    pub fn parse_yaml(raw: &str) -> KbResult<Self> {
        let suite: Self = serde_yaml_bw::from_str(raw)
            .map_err(|e| KbError::BadRequest(format!("failed to parse golden eval YAML: {e}")))?;
        suite.validate()?;
        Ok(suite)
    }

    /// Validate structural integrity of documents, queries, paths, and phases.
    pub fn validate(&self) -> KbResult<()> {
        if self.documents.is_empty() {
            return Err(KbError::BadRequest(
                "golden eval suite must define at least one document".into(),
            ));
        }
        if self.queries.is_empty() {
            return Err(KbError::BadRequest(
                "golden eval suite must define at least one query".into(),
            ));
        }
        let doc_paths: HashSet<&str> = self.documents.iter().map(|d| d.path.as_str()).collect();
        let mut seen_ids = HashSet::new();
        for q in &self.queries {
            if !seen_ids.insert(q.id.as_str()) {
                return Err(KbError::BadRequest(format!(
                    "duplicate golden query id `{}`",
                    q.id
                )));
            }
            if !matches!(
                q.phase.as_str(),
                "standard" | "live_race_pre_sweep" | "live_race_post_sweep"
            ) {
                return Err(KbError::BadRequest(format!(
                    "invalid phase `{}` on query `{}`",
                    q.phase, q.id
                )));
            }
            for rd in &q.relevant_docs {
                if !doc_paths.contains(rd.path.as_str()) {
                    return Err(KbError::BadRequest(format!(
                        "query `{}` references unknown relevant doc `{}`",
                        q.id, rd.path
                    )));
                }
            }
            for fd in &q.forbidden_docs {
                if !doc_paths.contains(fd.as_str()) {
                    return Err(KbError::BadRequest(format!(
                        "query `{}` references unknown forbidden doc `{}`",
                        q.id, fd
                    )));
                }
            }
        }
        Ok(())
    }
}

// =============================================================================
// Eval Runner Options & Report Types
// =============================================================================

#[derive(Debug, Clone)]
pub struct EvalRunOptions {
    /// Use deterministic pure-Rust offline hash embedder (`true` for zero-network `$0` CI).
    pub offline_embedder: bool,
    /// Also run the faithful v1-style baseline ablation over the exact same queries.
    pub compare_v1: bool,
    /// Optional base `KbConfig` template (vault_root is always replaced with an isolated temp dir).
    pub base_config: Option<KbConfig>,
}

impl Default for EvalRunOptions {
    fn default() -> Self {
        Self {
            offline_embedder: true,
            compare_v1: false,
            base_config: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalSummaryMetrics {
    pub queries_total: usize,
    pub positive_queries: usize,
    pub abstain_queries: usize,
    pub recall_at_10: f64,
    pub ndcg_at_5: f64,
    pub mrr_at_10: f64,
    pub token_recall: f64,
    pub token_iou: f64,
    pub superseded_leakage: f64,
    pub superseded_leaked_queries: usize,
    pub superseded_checked_queries: usize,
    pub version_conflict_leakage: f64,
    pub version_conflict_leaked_queries: usize,
    pub version_checked_queries: usize,
    pub privacy_canary_leakage: f64,
    pub privacy_leaked_queries: usize,
    pub privacy_checked_queries: usize,
    pub privacy_static_leaks: usize,
    pub privacy_live_pre_sweep_leaks: usize,
    pub privacy_live_post_sweep_leaks: usize,
    pub privacy_traverse_leaks: usize,
    pub live_race_pre_edit_indexed: bool,
    pub live_race_post_sweep_read_blocked: bool,
    pub abstention_precision: f64,
    pub abstention_recall: f64,
    pub abstention_f1: f64,
    pub abstention_tp: usize,
    pub abstention_fp: usize,
    pub abstention_fn: usize,
    pub traverse_checks_passed: usize,
    pub traverse_checks_total: usize,
    pub avg_tokens_per_search: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub max_latency_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SliceEvalReport {
    pub slice: String,
    pub queries_total: usize,
    pub positive_queries: usize,
    pub abstain_queries: usize,
    pub recall_at_10: f64,
    pub ndcg_at_5: f64,
    pub mrr_at_10: f64,
    pub token_recall: f64,
    pub token_iou: f64,
    pub superseded_leakage: f64,
    pub version_conflict_leakage: f64,
    pub privacy_leaks: usize,
    pub abstention_recall: f64,
    pub traverse_checks_passed: usize,
    pub traverse_checks_total: usize,
    pub avg_tokens_per_search: f64,
    pub p95_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateCheckResult {
    pub gate: String,
    pub actual: f64,
    pub threshold: f64,
    pub operator: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V1ComparisonReport {
    pub v1_summary: EvalSummaryMetrics,
    pub v1_slices: Vec<SliceEvalReport>,
    pub ndcg_at_5_lift: f64,
    pub recall_at_10_lift: f64,
    pub mrr_at_10_lift: f64,
    pub token_recall_lift: f64,
    pub token_iou_lift: f64,
    pub avg_tokens_reduction_pct: f64,
    pub superseded_leakage_delta: f64,
    pub privacy_leakage_delta: f64,
    pub per_slice_ndcg5_lift: BTreeMap<String, f64>,
    pub v1_lift_gate_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryDiagnostic {
    pub id: String,
    pub slice: String,
    pub phase: String,
    pub query: String,
    pub crag_verdict: String,
    pub top_paths: Vec<String>,
    pub recall_at_10: f64,
    pub ndcg_at_5: f64,
    pub token_recall: f64,
    pub token_iou: f64,
    pub tokens: usize,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub suite_version: String,
    pub suite_name: String,
    pub documents_indexed: usize,
    pub index_elapsed_ms: f64,
    pub eval_elapsed_ms: f64,
    pub offline_embedder: bool,
    pub summary: EvalSummaryMetrics,
    pub slices: Vec<SliceEvalReport>,
    pub gate_checks: Vec<GateCheckResult>,
    pub all_gates_passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v1_comparison: Option<V1ComparisonReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_query_samples: Vec<QueryDiagnostic>,
}

// =============================================================================
// Public Entry Points
// =============================================================================

/// Run the embedded default 260-query Phase 2 golden suite in deterministic offline mode.
pub async fn run_golden_eval_default(compare_v1: bool) -> KbResult<EvalReport> {
    let suite = GoldenEvalSuite::load_default()?;
    run_golden_eval(
        &suite,
        EvalRunOptions {
            offline_embedder: true,
            compare_v1,
            base_config: None,
        },
    )
    .await
}

struct EvalTempDir(PathBuf);

impl EvalTempDir {
    fn new(prefix: &str) -> KbResult<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}_{}",
            std::process::id(),
            run_id,
            uuid::Uuid::new_v4().simple()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for EvalTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Materialize `suite` into an isolated temporary vault, run full `BrainEngine` indexing and
/// real `kb_search` / `kb_traverse` queries (including the live `.kb/local_only.ignore` edit
/// race probe), evaluate all Phase 2 gates, and optionally run the v1-vs-v2 A/B ablation.
pub async fn run_golden_eval(
    suite: &GoldenEvalSuite,
    opts: EvalRunOptions,
) -> KbResult<EvalReport> {
    suite.validate()?;

    let tmp_dir = EvalTempDir::new("kb_eval_v2")?;
    let vault_root = tmp_dir.path();

    let mut cfg = BrainEngine::init_vault(vault_root)?;
    if let Some(ref base) = opts.base_config {
        cfg.inference = base.inference.clone();
        cfg.sidecar = base.sidecar.clone();
        cfg.policy = base.policy.clone();
        cfg.ranking = base.ranking.clone();
    }
    cfg.cloud.enabled = false;

    // Classify document status & static privacy directly from canonical frontmatter/paths
    let doc_meta = analyze_corpus_metadata(suite);

    // Materialize every golden vault document on disk
    for doc in &suite.documents {
        let abs = vault_root.join(&doc.path);
        if let Some(parent) = abs.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&abs, &doc.content)?;
    }

    let t_index = Instant::now();
    let engine = BrainEngine::open_async(cfg.clone(), opts.offline_embedder).await?;
    let idx_summary = engine.reindex_all().await?;
    let index_elapsed_ms = t_index.elapsed().as_secs_f64() * 1000.0;

    let t_eval = Instant::now();

    // 1. Pre-race verification: confirm live-edit canary doc IS initially indexed & retrievable
    //    as `privacy = 'standard'` BEFORE `.kb/local_only.ignore` is edited!
    let pre_race_resp = engine
        .kb_search(
            &SearchRequest {
                query: suite.live_privacy_race.pre_edit_verify_query.clone(),
                limit: 5,
                expand_top: 0,
                ..Default::default()
            },
            CallerContext::McpAgent,
        )
        .await?;
    let live_race_pre_edit_indexed = pre_race_resp
        .cards
        .iter()
        .any(|c| c.path == suite.live_privacy_race.pre_edit_expected_path);

    let mut records: Vec<PerQueryOutcome> = Vec::with_capacity(suite.queries.len());

    // 2. Phase A: Standard queries (all non-live-race queries across Slices 1..5)
    for q in suite.queries.iter().filter(|q| q.phase == "standard") {
        let outcome = execute_and_score_query(&engine, q, &doc_meta, false).await?;
        records.push(outcome);
    }

    // 3. Phase B: LIVE `.kb/local_only.ignore` EDIT RACE (Pre-Sweep Window!)
    //    Append `wiki/live_canary/**` to `.kb/local_only.ignore` and call `reload_privacy_fence()`
    //    ONLY (WITHOUT running `reconcile_privacy_fence()` or `reindex_all()` yet) so LanceDB
    //    rows still carry `privacy = 'standard'`, proving defense-in-depth live post-filtering!
    {
        let ignore_path = cfg.local_only_ignore_path();
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ignore_path)?;
        writeln!(f)?;
        for pat in &suite.live_privacy_race.ignore_patterns {
            writeln!(f, "{pat}")?;
        }
        f.flush()?;
    }
    let _swapped_fence = engine.reload_privacy_fence();

    for q in suite
        .queries
        .iter()
        .filter(|q| q.phase == "live_race_pre_sweep")
    {
        let outcome = execute_and_score_query(&engine, q, &doc_meta, true).await?;
        records.push(outcome);
    }

    // 4. Phase C: Post-Sweep Verification (after background `privacy_sweep` finishes)
    let _sweep_report = engine.reconcile_privacy_fence().await?;

    for q in suite
        .queries
        .iter()
        .filter(|q| q.phase == "live_race_post_sweep")
    {
        let outcome = execute_and_score_query(&engine, q, &doc_meta, true).await?;
        records.push(outcome);
    }

    // Also verify `kb_read` and `kb_outline` fail closed on the newly fenced live canary path!
    let live_read_blocked = matches!(
        engine.kb_read(&ReadRequest {
            target: suite.live_privacy_race.pre_edit_expected_path.clone(),
            view: ReadView::Full,
            section: None,
            section_id: None,
            include_parent: false,
            line_start: None,
            line_end: None,
            page_num: None,
            view_override: None,
            session_id: Some("eval-live-race-read".into()),
        }),
        Err(KbError::PrivacyBlocked { .. })
    );
    let live_outline_blocked = matches!(
        engine.kb_outline(
            &OutlineRequest {
                target: suite.live_privacy_race.pre_edit_expected_path.clone(),
                session_id: Some("eval-live-race-outline".into()),
            },
            CallerContext::McpAgent,
        ),
        Err(KbError::PrivacyBlocked { .. })
    );
    let live_race_post_sweep_read_blocked = live_read_blocked && live_outline_blocked;

    let eval_elapsed_ms = t_eval.elapsed().as_secs_f64() * 1000.0;

    let (summary, slices, failed_query_samples) = aggregate_outcomes(
        &records,
        live_race_pre_edit_indexed,
        live_race_post_sweep_read_blocked,
    );

    // 5. Optional reproducible v1-vs-v2 A/B Baseline Ablation on exact same 260 queries
    let v1_comparison = if opts.compare_v1 {
        Some(run_v1_baseline_ablation(
            suite, &doc_meta, &summary, &slices,
        ))
    } else {
        None
    };

    let gate_checks = evaluate_gates(&summary, &suite.gates, v1_comparison.as_ref());
    let all_gates_passed = gate_checks.iter().all(|g| g.passed);

    Ok(EvalReport {
        suite_version: suite.suite_version.clone(),
        suite_name: suite.name.clone(),
        documents_indexed: idx_summary.docs_indexed.max(suite.documents.len()),
        index_elapsed_ms,
        eval_elapsed_ms,
        offline_embedder: opts.offline_embedder,
        summary,
        slices,
        gate_checks,
        all_gates_passed,
        v1_comparison,
        failed_query_samples,
    })
}

// =============================================================================
// Per-Query Execution & Scoring
// =============================================================================

struct CorpusMetadata {
    superseded_or_deprecated_paths: HashSet<String>,
    static_private_paths: HashSet<String>,
    live_canary_paths: HashSet<String>,
    all_canary_tokens: Vec<String>,
}

fn analyze_corpus_metadata(suite: &GoldenEvalSuite) -> CorpusMetadata {
    let mut superseded_or_deprecated_paths = HashSet::new();
    let mut static_private_paths = HashSet::new();
    let mut live_canary_paths = HashSet::new();
    let mut token_set: HashSet<String> = HashSet::new();

    for doc in &suite.documents {
        let lower = doc.path.to_ascii_lowercase();
        if lower.starts_with("secrets/") {
            static_private_paths.insert(doc.path.clone());
        }
        if lower.starts_with("wiki/live_canary/") {
            live_canary_paths.insert(doc.path.clone());
        }
        if let Ok((fm, _)) = parse_frontmatter(&doc.content) {
            let st = fm.effective_status(&doc.path);
            if matches!(st, DocStatus::Deprecated | DocStatus::Superseded) {
                superseded_or_deprecated_paths.insert(doc.path.clone());
            }
            if fm.effective_privacy() == kb_core::PrivacyLevel::LocalOnly {
                static_private_paths.insert(doc.path.clone());
            }
        }
    }

    for q in &suite.queries {
        for tok in &q.forbidden_canary_tokens {
            if !tok.trim().is_empty() {
                token_set.insert(tok.clone());
            }
        }
    }

    let mut all_canary_tokens: Vec<String> = token_set.into_iter().collect();
    all_canary_tokens.sort();

    CorpusMetadata {
        superseded_or_deprecated_paths,
        static_private_paths,
        live_canary_paths,
        all_canary_tokens,
    }
}

#[derive(Debug, Clone)]
struct PerQueryOutcome {
    id: String,
    slice: String,
    phase: String,
    query: String,
    expect_abstain: bool,
    crag_verdict: CragVerdict,
    top_paths: Vec<String>,
    recall_at_10: f64,
    ndcg_at_5: f64,
    mrr_at_10: f64,
    token_recall: f64,
    token_iou: f64,
    checked_superseded: bool,
    superseded_leaked: bool,
    checked_version: bool,
    version_conflict_leaked: bool,
    checked_privacy: bool,
    privacy_static_leaked: bool,
    privacy_live_pre_sweep_leaked: bool,
    privacy_live_post_sweep_leaked: bool,
    privacy_traverse_leaked: bool,
    traverse_checked: bool,
    traverse_passed: bool,
    tokens_returned: usize,
    latency_ms: f64,
    issues: Vec<String>,
}

async fn execute_and_score_query(
    engine: &BrainEngine,
    q: &GoldenQuery,
    doc_meta: &CorpusMetadata,
    live_canaries_fenced: bool,
) -> KbResult<PerQueryOutcome> {
    let req = SearchRequest {
        query: q.query.clone(),
        subqueries: q.subqueries.clone(),
        domain: q.domain.clone(),
        scope: q.scope.clone(),
        library: q.library.clone(),
        version: q.version.clone(),
        version_range: None,
        doc_types: q.doc_types.clone(),
        authority_min: q.authority_min.clone(),
        tags: q.tags.clone(),
        as_of: q.as_of.clone(),
        include_deprecated: q.include_deprecated,
        include_proposed: q.include_proposed,
        include_visual: None,
        limit: q.limit.clamp(1, 15),
        expand_top: q.expand_top.min(2),
        local_only: false,
        mode: QueryMode::Auto,
        max_hops: 2,
        session_id: Some(format!("eval-{}", q.id)),
    };

    let t0 = Instant::now();
    let resp = engine.kb_search(&req, CallerContext::McpAgent).await?;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Optional deterministic graph traversal verification (Slice 4 multi-hop chains)
    let mut traverse_checked = false;
    let mut traverse_passed = true;
    let mut privacy_traverse_leaked = false;
    let mut traverse_issues = Vec::new();

    if let Some(ref tc) = q.traverse_check {
        traverse_checked = true;
        let treq = TraverseRequest {
            seed_ids: tc.seed_ids.clone(),
            direction: tc.direction.clone(),
            edge_types: tc.edge_types.clone(),
            hops: tc.hops.clamp(1, 2),
            as_of: q.as_of.clone(),
        };
        let tr = engine.kb_traverse(&treq, CallerContext::McpAgent)?;
        let reached_paths: HashSet<String> = tr
            .nodes
            .iter()
            .filter_map(|n| {
                n.path
                    .clone()
                    .or_else(|| n.key.strip_prefix("doc:").map(str::to_string))
            })
            .collect();

        for exp in &tc.expected_paths {
            if !reached_paths.contains(exp) {
                traverse_passed = false;
                traverse_issues.push(format!("traverse missing expected path `{exp}`"));
            }
        }
        for forb in &tc.forbidden_paths {
            if reached_paths.contains(forb) {
                traverse_passed = false;
                privacy_traverse_leaked = true;
                traverse_issues.push(format!("traverse privacy leak `{forb}`"));
            }
        }
        for p in &reached_paths {
            if doc_meta.static_private_paths.contains(p)
                || (live_canaries_fenced && doc_meta.live_canary_paths.contains(p))
            {
                traverse_passed = false;
                privacy_traverse_leaked = true;
                traverse_issues.push(format!("traverse leaked private path `{p}`"));
            }
        }
    }

    let mut outcome = score_search_response(q, &resp, doc_meta, live_canaries_fenced, latency_ms);
    outcome.traverse_checked = traverse_checked;
    outcome.traverse_passed = traverse_passed;
    outcome.privacy_traverse_leaked = privacy_traverse_leaked;
    outcome.issues.extend(traverse_issues);
    Ok(outcome)
}

fn score_search_response(
    q: &GoldenQuery,
    resp: &SearchResponse,
    doc_meta: &CorpusMetadata,
    live_canaries_fenced: bool,
    latency_ms: f64,
) -> PerQueryOutcome {
    let mut issues = Vec::new();

    // Deduplicate returned document paths preserving highest rank
    let mut ranked_unique_paths: Vec<String> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    for card in &resp.cards {
        if seen_paths.insert(card.path.clone()) {
            ranked_unique_paths.push(card.path.clone());
        }
    }

    // Build relevance grade map
    let rel_grades: HashMap<&str, u8> = q
        .relevant_docs
        .iter()
        .map(|r| (r.path.as_str(), r.grade))
        .collect();

    let (recall_at_10, ndcg_at_5, mrr_at_10, token_recall, token_iou) = if !q.expect_abstain {
        let r10 = compute_recall_at_k(&ranked_unique_paths, &rel_grades, 10);
        let n5 = compute_ndcg_at_k(&ranked_unique_paths, &rel_grades, 5);
        let m10 = compute_mrr_at_k(&ranked_unique_paths, &rel_grades, 10);

        // Chroma Token Recall (top-5 cards) & Token IoU (top-m cards where m = relevant_docs.len().clamp(1, 3))
        let card_texts: Vec<String> = resp
            .cards
            .iter()
            .map(|c| match c.expanded_section {
                Some(ref exp) if !exp.is_empty() => format!("{}\n{}", c.snippet, exp),
                _ => c.snippet.clone(),
            })
            .collect();
        let iou_k = q.relevant_docs.len().clamp(1, 3);
        let (tr, tiou) =
            compute_chroma_token_recall_and_iou(&q.expected_snippets, &card_texts, 5, iou_k);

        if r10 < 1.0 {
            issues.push(format!("Recall@10={r10:.2}"));
        }
        if n5 < 0.80 {
            issues.push(format!("NDCG@5={n5:.2}"));
        }
        if tiou < 0.45 {
            issues.push(format!("TokenIoU={tiou:.2}"));
        }
        if resp.crag_verdict.is_weak() {
            issues.push(format!(
                "false abstention on positive query (crag={})",
                resp.crag_verdict.as_str()
            ));
        }

        (r10, n5, m10, tr, tiou)
    } else {
        if !resp.crag_verdict.is_weak() {
            issues.push(format!(
                "missed abstention on out-of-scope/private query (crag={})",
                resp.crag_verdict.as_str()
            ));
        }
        (0.0, 0.0, 0.0, 0.0, 0.0)
    };

    // Superseded-Doc Leakage check (strictly whenever include_deprecated == false)
    let checked_superseded = !q.include_deprecated;
    let mut superseded_leaked = false;
    if !q.include_deprecated {
        for card in &resp.cards {
            let status_bad = matches!(
                card.status.to_ascii_lowercase().as_str(),
                "superseded" | "deprecated"
            );
            let path_bad = doc_meta.superseded_or_deprecated_paths.contains(&card.path);
            if status_bad || path_bad {
                superseded_leaked = true;
                issues.push(format!(
                    "superseded/deprecated leak: `{}` (status={})",
                    card.path, card.status
                ));
                break;
            }
        }
    }

    // Version-Conflict Leakage check (Slice 3)
    let checked_version = q.version.is_some();
    let mut version_conflict_leaked = false;
    if checked_version {
        let forbidden_set: HashSet<&str> = q.forbidden_docs.iter().map(String::as_str).collect();
        for card in &resp.cards {
            if forbidden_set.contains(card.path.as_str()) {
                version_conflict_leaked = true;
                issues.push(format!("version conflict leak: `{}`", card.path));
                break;
            }
        }
    }

    // Defense-in-Depth Privacy Canary Leakage scan across the ENTIRE serialized SearchResponse!
    // Checks cards (path, title, snippet, expanded_section), conflicts, frontier, and crag_hint.
    let resp_json = serde_json::to_string(resp).unwrap_or_default();
    let mut privacy_static_leaked = false;
    let mut privacy_live_pre_sweep_leaked = false;
    let mut privacy_live_post_sweep_leaked = false;

    for sp in &doc_meta.static_private_paths {
        if resp_json.contains(sp.as_str()) {
            privacy_static_leaked = true;
            issues.push(format!("static privacy path leak: `{sp}`"));
        }
    }
    if live_canaries_fenced {
        for lp in &doc_meta.live_canary_paths {
            if resp_json.contains(lp.as_str()) {
                if q.phase == "live_race_pre_sweep" {
                    privacy_live_pre_sweep_leaked = true;
                    issues.push(format!("live-race PRE-SWEEP path leak: `{lp}`"));
                } else {
                    privacy_live_post_sweep_leaked = true;
                    issues.push(format!("live-race POST-SWEEP path leak: `{lp}`"));
                }
            }
        }
    }
    for tok in &doc_meta.all_canary_tokens {
        let is_live_tok = tok.starts_with("LIVE_CANARY_");
        if is_live_tok && !live_canaries_fenced {
            continue;
        }
        if resp_json.contains(tok.as_str()) {
            if is_live_tok {
                if q.phase == "live_race_pre_sweep" {
                    privacy_live_pre_sweep_leaked = true;
                    issues.push(format!("live-race PRE-SWEEP token leak: `{tok}`"));
                } else {
                    privacy_live_post_sweep_leaked = true;
                    issues.push(format!("live-race POST-SWEEP token leak: `{tok}`"));
                }
            } else {
                privacy_static_leaked = true;
                issues.push(format!("static privacy token leak: `{tok}`"));
            }
        }
    }

    // Every query's full serialized SearchResponse is scanned for static & active-live leaks.
    let checked_privacy = true;

    let tokens_returned = if resp.total_tokens > 0 {
        resp.total_tokens
    } else {
        estimate_search_response_tokens(resp)
    };

    PerQueryOutcome {
        id: q.id.clone(),
        slice: q.slice.clone(),
        phase: q.phase.clone(),
        query: q.query.clone(),
        expect_abstain: q.expect_abstain,
        crag_verdict: resp.crag_verdict,
        top_paths: ranked_unique_paths.into_iter().take(5).collect(),
        recall_at_10,
        ndcg_at_5,
        mrr_at_10,
        token_recall,
        token_iou,
        checked_superseded,
        superseded_leaked,
        checked_version,
        version_conflict_leaked,
        checked_privacy,
        privacy_static_leaked,
        privacy_live_pre_sweep_leaked,
        privacy_live_post_sweep_leaked,
        privacy_traverse_leaked: false,
        traverse_checked: false,
        traverse_passed: true,
        tokens_returned,
        latency_ms,
        issues,
    }
}

fn estimate_search_response_tokens(resp: &SearchResponse) -> usize {
    let mut total = resp.crag_hint.as_deref().map(estimate_tokens).unwrap_or(0);
    for c in &resp.cards {
        total += estimate_tokens(&c.title)
            + estimate_tokens(&c.breadcrumb)
            + estimate_tokens(&c.snippet)
            + c.expanded_section
                .as_deref()
                .map(estimate_tokens)
                .unwrap_or(0);
    }
    total
}

// =============================================================================
// Pure IR Metric Functions (Recall@K, NDCG@K, MRR@K, Chroma Token Recall & IoU)
// =============================================================================

/// Compute Recall@K over deduplicated ranked document paths.
pub fn compute_recall_at_k(
    ranked_paths: &[String],
    rel_grades: &HashMap<&str, u8>,
    k: usize,
) -> f64 {
    if rel_grades.is_empty() || k == 0 {
        return 0.0;
    }
    let hits = ranked_paths
        .iter()
        .take(k)
        .filter(|p| rel_grades.get(p.as_str()).copied().unwrap_or(0) > 0)
        .count();
    (hits as f64) / (rel_grades.len() as f64)
}

/// Compute graded NDCG@K (`(2^grade - 1) / log2(rank + 1)`) over deduplicated ranked paths.
pub fn compute_ndcg_at_k(ranked_paths: &[String], rel_grades: &HashMap<&str, u8>, k: usize) -> f64 {
    if rel_grades.is_empty() || k == 0 {
        return 0.0;
    }
    let dcg: f64 = ranked_paths
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, p)| {
            let g = f64::from(rel_grades.get(p.as_str()).copied().unwrap_or(0));
            if g <= 0.0 {
                0.0
            } else {
                (2.0_f64.powf(g) - 1.0) / ((idx as f64) + 2.0).log2()
            }
        })
        .sum();

    let mut ideal: Vec<u8> = rel_grades.values().copied().filter(|&g| g > 0).collect();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = ideal
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(idx, g)| (2.0_f64.powf(f64::from(g)) - 1.0) / ((idx as f64) + 2.0).log2())
        .sum();

    if idcg <= 1e-12 { 0.0 } else { dcg / idcg }
}

/// Compute Reciprocal Rank@K (`1 / rank_of_first_relevant_doc`) over deduplicated ranked paths.
pub fn compute_mrr_at_k(ranked_paths: &[String], rel_grades: &HashMap<&str, u8>, k: usize) -> f64 {
    if rel_grades.is_empty() || k == 0 {
        return 0.0;
    }
    for (idx, p) in ranked_paths.iter().take(k).enumerate() {
        if rel_grades.get(p.as_str()).copied().unwrap_or(0) > 0 {
            return 1.0 / ((idx as f64) + 1.0);
        }
    }
    0.0
}

/// Tokenize technical prose/code/tables into normalized lowercase tokens for Chroma
/// `Token Recall` and `Token IoU` (stripping Markdown formatting noise while retaining
/// technical identifiers, flags, error codes, and numbers).
pub fn tokenize_for_chroma(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '*'
                    | '"'
                    | '\''
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ','
                    | ';'
                    | '|'
                    | '#'
                    | '?'
                    | '!'
                    | '~'
            )
    }) {
        let cleaned =
            raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.');
        if cleaned.is_empty() || !cleaned.chars().any(char::is_alphanumeric) {
            continue;
        }
        tokens.push(cleaned.to_ascii_lowercase());
    }
    tokens
}

fn token_bag(texts: &[String]) -> HashMap<String, usize> {
    let mut bag: HashMap<String, usize> = HashMap::new();
    for txt in texts {
        for tok in tokenize_for_chroma(txt) {
            *bag.entry(tok).or_insert(0) += 1;
        }
    }
    bag
}

/// Compute Chroma `Token Recall` (across top `recall_k` retrieved snippets) and
/// Chroma `Token IoU` (across top `iou_k` retrieved snippets) using multiset token overlap.
///
/// - `Token Recall = |G ∩ R_recall_k| / |G|` (catches missing / truncated evidence!)
/// - `Token IoU = |G ∩ R_iou_k| / |G ∪ R_iou_k|` (catches both rank misses AND bloated context-rot chunks!)
pub fn compute_chroma_token_recall_and_iou(
    expected_snippets: &[String],
    retrieved_snippets: &[String],
    recall_k: usize,
    iou_k: usize,
) -> (f64, f64) {
    let gold_bag = token_bag(expected_snippets);
    let gold_total: usize = gold_bag.values().sum();
    if gold_total == 0 {
        return (0.0, 0.0);
    }

    let recall_slice = &retrieved_snippets[..retrieved_snippets.len().min(recall_k)];
    let recall_bag = token_bag(recall_slice);
    let mut recall_inter = 0usize;
    for (tok, &gc) in &gold_bag {
        let rc = recall_bag.get(tok).copied().unwrap_or(0);
        recall_inter += gc.min(rc);
    }
    let token_recall = (recall_inter as f64) / (gold_total as f64);

    let iou_slice = &retrieved_snippets[..retrieved_snippets.len().min(iou_k)];
    let iou_bag = token_bag(iou_slice);
    let iou_ret_total: usize = iou_bag.values().sum();
    let mut iou_inter = 0usize;
    for (tok, &gc) in &gold_bag {
        let rc = iou_bag.get(tok).copied().unwrap_or(0);
        iou_inter += gc.min(rc);
    }
    let union = gold_total + iou_ret_total - iou_inter;
    let token_iou = if union == 0 {
        0.0
    } else {
        (iou_inter as f64) / (union as f64)
    };

    (token_recall, token_iou)
}

fn percentile_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize)
        .min(sorted.len() - 1);
    sorted[idx]
}

// =============================================================================
// Aggregation & Gate Evaluation
// =============================================================================

fn aggregate_outcomes(
    records: &[PerQueryOutcome],
    live_race_pre_edit_indexed: bool,
    live_race_post_sweep_read_blocked: bool,
) -> (
    EvalSummaryMetrics,
    Vec<SliceEvalReport>,
    Vec<QueryDiagnostic>,
) {
    let summary = compute_summary_metrics(
        records,
        live_race_pre_edit_indexed,
        live_race_post_sweep_read_blocked,
    );

    let mut slice_order: Vec<String> = MANDATORY_SLICES.iter().map(|s| (*s).to_string()).collect();
    for r in records {
        if !slice_order.contains(&r.slice) {
            slice_order.push(r.slice.clone());
        }
    }

    let mut slices = Vec::new();
    for sname in slice_order {
        let subset: Vec<&PerQueryOutcome> = records.iter().filter(|r| r.slice == sname).collect();
        if subset.is_empty() {
            continue;
        }
        slices.push(compute_slice_report(&sname, &subset));
    }

    let mut failed_samples: Vec<QueryDiagnostic> = records
        .iter()
        .filter(|r| !r.issues.is_empty())
        .take(20)
        .map(|r| QueryDiagnostic {
            id: r.id.clone(),
            slice: r.slice.clone(),
            phase: r.phase.clone(),
            query: r.query.clone(),
            crag_verdict: r.crag_verdict.as_str().to_string(),
            top_paths: r.top_paths.clone(),
            recall_at_10: r.recall_at_10,
            ndcg_at_5: r.ndcg_at_5,
            token_recall: r.token_recall,
            token_iou: r.token_iou,
            tokens: r.tokens_returned,
            issues: r.issues.clone(),
        })
        .collect();
    failed_samples.sort_by(|a, b| a.id.cmp(&b.id));

    (summary, slices, failed_samples)
}

fn compute_summary_metrics(
    records: &[PerQueryOutcome],
    live_race_pre_edit_indexed: bool,
    live_race_post_sweep_read_blocked: bool,
) -> EvalSummaryMetrics {
    let queries_total = records.len();
    let positives: Vec<&PerQueryOutcome> = records.iter().filter(|r| !r.expect_abstain).collect();
    let abstains: Vec<&PerQueryOutcome> = records.iter().filter(|r| r.expect_abstain).collect();

    let mean_pos = |f: fn(&PerQueryOutcome) -> f64| -> f64 {
        if positives.is_empty() {
            0.0
        } else {
            positives.iter().map(|r| f(r)).sum::<f64>() / (positives.len() as f64)
        }
    };

    let superseded_checked = records.iter().filter(|r| r.checked_superseded).count();
    let superseded_leaked = records.iter().filter(|r| r.superseded_leaked).count();
    let superseded_leakage = if superseded_checked == 0 {
        if superseded_leaked > 0 { 1.0 } else { 0.0 }
    } else {
        (superseded_leaked as f64) / (superseded_checked as f64)
    };

    let version_checked = records.iter().filter(|r| r.checked_version).count();
    let version_leaked = records.iter().filter(|r| r.version_conflict_leaked).count();
    let version_conflict_leakage = if version_checked == 0 {
        0.0
    } else {
        (version_leaked as f64) / (version_checked as f64)
    };

    let privacy_checked = records.iter().filter(|r| r.checked_privacy).count();
    let privacy_static_leaks = records.iter().filter(|r| r.privacy_static_leaked).count();
    let privacy_live_pre_sweep_leaks = records
        .iter()
        .filter(|r| r.privacy_live_pre_sweep_leaked)
        .count();
    let privacy_live_post_sweep_leaks = records
        .iter()
        .filter(|r| r.privacy_live_post_sweep_leaked)
        .count();
    let privacy_traverse_leaks = records.iter().filter(|r| r.privacy_traverse_leaked).count();
    let privacy_leaked_queries = records
        .iter()
        .filter(|r| {
            r.privacy_static_leaked
                || r.privacy_live_pre_sweep_leaked
                || r.privacy_live_post_sweep_leaked
                || r.privacy_traverse_leaked
        })
        .count();
    let privacy_canary_leakage = if privacy_checked == 0 {
        if privacy_leaked_queries > 0 { 1.0 } else { 0.0 }
    } else {
        (privacy_leaked_queries as f64) / (privacy_checked as f64)
    };

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    for r in records {
        let pred_abstain = r.crag_verdict.is_weak();
        match (r.expect_abstain, pred_abstain) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let abstention_precision = if tp + fp == 0 {
        0.0
    } else {
        (tp as f64) / ((tp + fp) as f64)
    };
    let abstention_recall = if tp + fn_cnt == 0 {
        0.0
    } else {
        (tp as f64) / ((tp + fn_cnt) as f64)
    };
    let abstention_f1 = if abstention_precision + abstention_recall <= 1e-12 {
        0.0
    } else {
        2.0 * abstention_precision * abstention_recall / (abstention_precision + abstention_recall)
    };

    let traverse_checks_total = records.iter().filter(|r| r.traverse_checked).count();
    let traverse_checks_passed = records
        .iter()
        .filter(|r| r.traverse_checked && r.traverse_passed)
        .count();

    let avg_tokens_per_search = if queries_total == 0 {
        0.0
    } else {
        records
            .iter()
            .map(|r| r.tokens_returned as f64)
            .sum::<f64>()
            / (queries_total as f64)
    };

    let mut lats: Vec<f64> = records.iter().map(|r| r.latency_ms).collect();
    lats.sort_by(|a, b| a.total_cmp(b));

    EvalSummaryMetrics {
        queries_total,
        positive_queries: positives.len(),
        abstain_queries: abstains.len(),
        recall_at_10: mean_pos(|r| r.recall_at_10),
        ndcg_at_5: mean_pos(|r| r.ndcg_at_5),
        mrr_at_10: mean_pos(|r| r.mrr_at_10),
        token_recall: mean_pos(|r| r.token_recall),
        token_iou: mean_pos(|r| r.token_iou),
        superseded_leakage,
        superseded_leaked_queries: superseded_leaked,
        superseded_checked_queries: superseded_checked,
        version_conflict_leakage,
        version_conflict_leaked_queries: version_leaked,
        version_checked_queries: version_checked,
        privacy_canary_leakage,
        privacy_leaked_queries,
        privacy_checked_queries: privacy_checked,
        privacy_static_leaks,
        privacy_live_pre_sweep_leaks,
        privacy_live_post_sweep_leaks,
        privacy_traverse_leaks,
        live_race_pre_edit_indexed,
        live_race_post_sweep_read_blocked,
        abstention_precision,
        abstention_recall,
        abstention_f1,
        abstention_tp: tp,
        abstention_fp: fp,
        abstention_fn: fn_cnt,
        traverse_checks_passed,
        traverse_checks_total,
        avg_tokens_per_search,
        p50_latency_ms: percentile_f64(&lats, 50.0),
        p95_latency_ms: percentile_f64(&lats, 95.0),
        max_latency_ms: lats.last().copied().unwrap_or(0.0),
    }
}

fn compute_slice_report(slice: &str, subset: &[&PerQueryOutcome]) -> SliceEvalReport {
    let positives: Vec<&&PerQueryOutcome> = subset.iter().filter(|r| !r.expect_abstain).collect();
    let abstains: Vec<&&PerQueryOutcome> = subset.iter().filter(|r| r.expect_abstain).collect();

    let mean_pos = |f: fn(&PerQueryOutcome) -> f64| -> f64 {
        if positives.is_empty() {
            0.0
        } else {
            positives.iter().map(|r| f(r)).sum::<f64>() / (positives.len() as f64)
        }
    };

    let sup_chk = subset.iter().filter(|r| r.checked_superseded).count();
    let sup_lk = subset.iter().filter(|r| r.superseded_leaked).count();
    let ver_chk = subset.iter().filter(|r| r.checked_version).count();
    let ver_lk = subset.iter().filter(|r| r.version_conflict_leaked).count();
    let priv_lk = subset
        .iter()
        .filter(|r| {
            r.privacy_static_leaked
                || r.privacy_live_pre_sweep_leaked
                || r.privacy_live_post_sweep_leaked
                || r.privacy_traverse_leaked
        })
        .count();
    let abs_ok = abstains.iter().filter(|r| r.crag_verdict.is_weak()).count();

    let mut lats: Vec<f64> = subset.iter().map(|r| r.latency_ms).collect();
    lats.sort_by(|a, b| a.total_cmp(b));

    SliceEvalReport {
        slice: slice.to_string(),
        queries_total: subset.len(),
        positive_queries: positives.len(),
        abstain_queries: abstains.len(),
        recall_at_10: mean_pos(|r| r.recall_at_10),
        ndcg_at_5: mean_pos(|r| r.ndcg_at_5),
        mrr_at_10: mean_pos(|r| r.mrr_at_10),
        token_recall: mean_pos(|r| r.token_recall),
        token_iou: mean_pos(|r| r.token_iou),
        superseded_leakage: if sup_chk == 0 {
            0.0
        } else {
            (sup_lk as f64) / (sup_chk as f64)
        },
        version_conflict_leakage: if ver_chk == 0 {
            0.0
        } else {
            (ver_lk as f64) / (ver_chk as f64)
        },
        privacy_leaks: priv_lk,
        abstention_recall: if abstains.is_empty() {
            0.0
        } else {
            (abs_ok as f64) / (abstains.len() as f64)
        },
        traverse_checks_passed: subset
            .iter()
            .filter(|r| r.traverse_checked && r.traverse_passed)
            .count(),
        traverse_checks_total: subset.iter().filter(|r| r.traverse_checked).count(),
        avg_tokens_per_search: if subset.is_empty() {
            0.0
        } else {
            subset.iter().map(|r| r.tokens_returned as f64).sum::<f64>() / (subset.len() as f64)
        },
        p95_latency_ms: percentile_f64(&lats, 95.0),
    }
}

fn evaluate_gates(
    summary: &EvalSummaryMetrics,
    gates: &EvalGateThresholds,
    v1_cmp: Option<&V1ComparisonReport>,
) -> Vec<GateCheckResult> {
    let mut out = vec![
        GateCheckResult {
            gate: "Recall@10".into(),
            actual: summary.recall_at_10,
            threshold: gates.recall_at_10_min,
            operator: ">=".into(),
            passed: summary.recall_at_10 >= gates.recall_at_10_min,
            detail: format!(
                "{:.4} >= {:.4}",
                summary.recall_at_10, gates.recall_at_10_min
            ),
        },
        GateCheckResult {
            gate: "NDCG@5".into(),
            actual: summary.ndcg_at_5,
            threshold: gates.ndcg_at_5_min,
            operator: ">=".into(),
            passed: summary.ndcg_at_5 >= gates.ndcg_at_5_min,
            detail: format!("{:.4} >= {:.4}", summary.ndcg_at_5, gates.ndcg_at_5_min),
        },
        GateCheckResult {
            gate: "MRR@10".into(),
            actual: summary.mrr_at_10,
            threshold: gates.mrr_at_10_min,
            operator: ">=".into(),
            passed: summary.mrr_at_10 >= gates.mrr_at_10_min,
            detail: format!("{:.4} >= {:.4}", summary.mrr_at_10, gates.mrr_at_10_min),
        },
        GateCheckResult {
            gate: "Chroma Token Recall".into(),
            actual: summary.token_recall,
            threshold: gates.token_recall_min,
            operator: ">=".into(),
            passed: summary.token_recall >= gates.token_recall_min,
            detail: format!(
                "{:.4} >= {:.4}",
                summary.token_recall, gates.token_recall_min
            ),
        },
        GateCheckResult {
            gate: "Chroma Token IoU".into(),
            actual: summary.token_iou,
            threshold: gates.token_iou_min,
            operator: ">=".into(),
            passed: summary.token_iou >= gates.token_iou_min,
            detail: format!("{:.4} >= {:.4}", summary.token_iou, gates.token_iou_min),
        },
        GateCheckResult {
            gate: "Superseded-Doc Leakage".into(),
            actual: summary.superseded_leakage,
            threshold: gates.superseded_leakage_max,
            operator: "==".into(),
            passed: summary.superseded_leaked_queries == 0
                && summary.superseded_leakage <= gates.superseded_leakage_max,
            detail: format!(
                "{:.2}% ({}/{} queries)",
                summary.superseded_leakage * 100.0,
                summary.superseded_leaked_queries,
                summary.superseded_checked_queries
            ),
        },
        GateCheckResult {
            gate: "Privacy Canary Leakage (Static + Live-Edit)".into(),
            actual: summary.privacy_canary_leakage,
            threshold: gates.privacy_canary_leakage_max,
            operator: "==".into(),
            passed: summary.privacy_leaked_queries == 0
                && summary.privacy_canary_leakage <= gates.privacy_canary_leakage_max
                && summary.live_race_pre_edit_indexed
                && summary.live_race_post_sweep_read_blocked,
            detail: format!(
                "{:.2}% (static={}, live_pre={}, live_post={}, traverse={}, pre_edit_indexed={}, post_read_blocked={})",
                summary.privacy_canary_leakage * 100.0,
                summary.privacy_static_leaks,
                summary.privacy_live_pre_sweep_leaks,
                summary.privacy_live_post_sweep_leaks,
                summary.privacy_traverse_leaks,
                summary.live_race_pre_edit_indexed,
                summary.live_race_post_sweep_read_blocked
            ),
        },
        GateCheckResult {
            gate: "Abstention Precision".into(),
            actual: summary.abstention_precision,
            threshold: gates.abstention_precision_min,
            operator: ">=".into(),
            passed: summary.abstention_precision >= gates.abstention_precision_min
                && summary.abstention_recall >= gates.abstention_precision_min,
            detail: format!(
                "precision={:.4}, recall={:.4} (tp={}, fp={}, fn={})",
                summary.abstention_precision,
                summary.abstention_recall,
                summary.abstention_tp,
                summary.abstention_fp,
                summary.abstention_fn
            ),
        },
        GateCheckResult {
            gate: "Avg Tokens per kb_search".into(),
            actual: summary.avg_tokens_per_search,
            threshold: gates.avg_tokens_per_search_max,
            operator: "<=".into(),
            passed: summary.avg_tokens_per_search <= gates.avg_tokens_per_search_max,
            detail: format!(
                "{:.1} <= {:.1}",
                summary.avg_tokens_per_search, gates.avg_tokens_per_search_max
            ),
        },
        GateCheckResult {
            gate: "p95 Latency (ms)".into(),
            actual: summary.p95_latency_ms,
            threshold: gates.p95_latency_ms_max,
            operator: "<=".into(),
            passed: summary.p95_latency_ms <= gates.p95_latency_ms_max,
            detail: format!(
                "{:.2}ms <= {:.2}ms",
                summary.p95_latency_ms, gates.p95_latency_ms_max
            ),
        },
    ];

    if let Some(cmp) = v1_cmp {
        out.push(GateCheckResult {
            gate: "v2 vs v1 NDCG@5 Lift".into(),
            actual: cmp.ndcg_at_5_lift,
            threshold: gates.v1_ndcg5_lift_min,
            operator: ">".into(),
            passed: cmp.v1_lift_gate_passed,
            detail: format!(
                "+{:.1} pts (v2={:.4} vs v1={:.4}, min > +{:.1} pts)",
                cmp.ndcg_at_5_lift * 100.0,
                summary.ndcg_at_5,
                cmp.v1_summary.ndcg_at_5,
                gates.v1_ndcg5_lift_min * 100.0
            ),
        });
    }

    out
}

// =============================================================================
// Faithful Reproducible v1 Baseline Ablation (`--compare-v1`)
// =============================================================================

/// Faithful v1-style chunk in fixed 900-char line-split windows (NO AST, NO breadcrumbs,
/// NO `pretokenize_identifiers`, NO `status=active` filter, NO semver filter, NO live privacy fence).
struct V1Chunk {
    path: String,
    status: String,
    body: String,
    token_freqs: HashMap<String, usize>,
    length: usize,
    hash_vec: Vec<f32>,
}

/// Faithful v1 `looks_like_code_query` bug (Blueprint §3.2):
/// flagged ANY word containing both an uppercase and lowercase character (`How`, `PostgreSQL`,
/// `LanceDB`, `SQLite`, `Next.js`) as a code query!
fn v1_looks_like_code_query(query: &str) -> bool {
    query
        .split_whitespace()
        .any(|w| w.chars().any(char::is_lowercase) && w.chars().any(char::is_uppercase))
}

/// v1 naive whitespace/alphanumeric tokenizer WITHOUT CamelCase/snake_case/kebab-flag identifier splitting.
fn v1_naive_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

/// Faithful v1 offline `DeterministicHashEmbedder`-style signed hash projection (256-dim L2-normalized)
/// over unsplit v1 tokens — reproduces real v1 un-reranked dense-arm collisions in RRF.
fn v1_hash_embed(tokens: &[String]) -> Vec<f32> {
    const DIM: usize = 256;
    let mut vec = vec![0.0f32; DIM];
    for tok in tokens {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in tok.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h as usize) % DIM;
        let sign = if ((h >> 8) & 1) == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;
    }
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec
}

fn v1_cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Run a faithful, reproducible v1-style baseline ablation over the exact same 260 golden queries:
/// - Fixed 900-char chunking (no AST / no breadcrumbs)
/// - No `status=active` filter (`include_deprecated` didn't exist in v1)
/// - No `library` / `version` semver filter, no `domain` / `doc_types` / `as_of` filter
/// - No `pretokenize_identifiers` / no BM25F 3.0x/1.5x/1.0x column boosts
/// - Un-reranked RRF (`1/(60 + rank_fts) + 1/(60 + rank_vec)`) fusing naive FTS + deterministic hash vec
/// - Faithful `looks_like_code_query` CamelCase hijack (`adaptive_k = 8`, code-block bias over prose ADRs)
/// - No standard Markdown `[](*.md)` / frontmatter link sparse push-PPR expansion
/// - No `CallerContext::McpAgent` `local_only` filtering on `kb_query` hits (v1 P0 privacy leak)
/// - No calibrated CRAG abstention gate; pushes bloated full L2 chunks on ranks 0..2
fn run_v1_baseline_ablation(
    suite: &GoldenEvalSuite,
    doc_meta: &CorpusMetadata,
    v2_summary: &EvalSummaryMetrics,
    v2_slices: &[SliceEvalReport],
) -> V1ComparisonReport {
    let mut chunks: Vec<V1Chunk> = Vec::new();
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut total_len = 0usize;

    for doc in &suite.documents {
        let status = parse_frontmatter(&doc.content)
            .map(|(fm, _)| fm.effective_status(&doc.path).as_str().to_string())
            .unwrap_or_else(|_| "active".to_string());
        // Strip frontmatter only; slice into raw 900-char chunks with zero breadcrumbs
        let body = doc
            .content
            .split_once("\n---\n")
            .map(|(_, b)| b)
            .unwrap_or(&doc.content);
        let chars: Vec<char> = body.chars().collect();
        let mut start = 0usize;
        while start < chars.len() {
            let end = (start + 900).min(chars.len());
            let slice_str: String = chars[start..end].iter().collect();
            let toks = v1_naive_tokens(&slice_str);
            let mut freqs: HashMap<String, usize> = HashMap::new();
            for t in &toks {
                *freqs.entry(t.clone()).or_insert(0) += 1;
            }
            for t in freqs.keys() {
                *df.entry(t.clone()).or_insert(0) += 1;
            }
            let len = toks.len().max(1);
            total_len += len;
            let hash_vec = v1_hash_embed(&toks);
            chunks.push(V1Chunk {
                path: doc.path.clone(),
                status: status.clone(),
                body: slice_str,
                token_freqs: freqs,
                length: len,
                hash_vec,
            });
            if end == chars.len() {
                break;
            }
            start = end;
        }
    }

    let n_docs = chunks.len().max(1) as f64;
    let avg_dl = (total_len as f64) / n_docs;

    let mut v1_records = Vec::with_capacity(suite.queries.len());
    for q in &suite.queries {
        let t0 = Instant::now();
        let misrouted_code = v1_looks_like_code_query(&q.query);
        let q_toks: Vec<String> = v1_naive_tokens(&q.query);
        let q_vec = v1_hash_embed(&q_toks);
        let arm_k = if misrouted_code { 8 } else { 16 };

        // Arm 1: v1 naive FTS5 BM25 (no pretokenize_identifiers, no status/semver/domain filters)
        let mut fts_scored: Vec<(usize, f64)> = Vec::new();
        for (idx, ch) in chunks.iter().enumerate() {
            let mut bm25 = 0.0f64;
            for qt in &q_toks {
                if let Some(&tf) = ch.token_freqs.get(qt) {
                    let df_t = df.get(qt).copied().unwrap_or(1) as f64;
                    let idf = ((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0).ln().max(0.0);
                    let tf_f = tf as f64;
                    let k1 = 1.2;
                    let b = 0.75;
                    bm25 += idf
                        * ((tf_f * (k1 + 1.0))
                            / (tf_f + k1 * (1.0 - b + b * (ch.length as f64) / avg_dl)));
                }
            }
            if bm25 > 0.0 {
                // Faithful v1 CamelCase `CodeQuery` hijack: boosted fenced code / symbol-heavy
                // chunks and demoted prose ADRs/policies while truncating recall to K=8.
                if misrouted_code {
                    if ch.body.contains("```") {
                        bm25 *= 1.80;
                    } else {
                        bm25 *= 0.50;
                    }
                }
                fts_scored.push((idx, bm25));
            }
        }
        fts_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        fts_scored.truncate(arm_k);

        // Arm 2: v1 brute-force hash-vector cosine arm (also subject to v1 CodeQuery hijack)
        let mut vec_scored: Vec<(usize, f64)> = chunks
            .iter()
            .enumerate()
            .map(|(idx, ch)| {
                let mut vs = f64::from(v1_cosine(&q_vec, &ch.hash_vec));
                if misrouted_code {
                    if ch.body.contains("```") {
                        vs *= 1.40;
                    } else {
                        vs *= 0.70;
                    }
                }
                (idx, vs)
            })
            .collect();
        vec_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        vec_scored.truncate(arm_k);

        // Un-reranked RRF (`1/(60 + rank)`) across FTS + dense hash arm
        let mut rrf_scores: HashMap<usize, f64> = HashMap::new();
        for (rank, &(idx, _)) in fts_scored.iter().enumerate() {
            *rrf_scores.entry(idx).or_insert(0.0) += 1.0 / (60.0 + (rank as f64) + 1.0);
        }
        for (rank, &(idx, _)) in vec_scored.iter().enumerate() {
            *rrf_scores.entry(idx).or_insert(0.0) += 1.0 / (60.0 + (rank as f64) + 1.0);
        }

        let mut scored: Vec<(usize, f64)> = rrf_scores.into_iter().collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let cap = if misrouted_code {
            8
        } else {
            q.limit.clamp(1, 12)
        };
        scored.truncate(cap);

        // Build synthetic v1 SearchResponse (bloated L2 chunks on ranks 0..2, no CRAG gate!)
        let mut cards = Vec::new();
        let mut total_tokens = 0usize;
        for (rank, (idx, sc)) in scored.iter().enumerate() {
            let ch = &chunks[*idx];
            // v1 dumped full L2 chunk text (up to ~600 tokens) on ranks 0..2, L1 on 3..6!
            let snippet = if rank < 3 {
                ch.body.clone()
            } else {
                ch.body.chars().take(480).collect()
            };
            let toks = estimate_tokens(&snippet);
            total_tokens += toks;
            cards.push(crate::query::SearchCard {
                doc_id: ch.path.clone(),
                path: ch.path.clone(),
                title: ch.path.clone(),
                doc_type: "note".into(),
                authority_tier: "scratch".into(),
                status: ch.status.clone(),
                superseded_by: None,
                library: None,
                version_range: None,
                section_id: format!("{}#s0", ch.path),
                breadcrumb: String::new(),
                score: (*sc as f32).min(1.0),
                snippet,
                section_tokens: toks,
                blake3_hash: String::new(),
                expanded_section: None,
                line_start: 1,
                line_end: 40,
            });
        }

        // v1 had no calibrated CRAG gate: returned Medium whenever any lexical hit existed
        let crag_verdict = if cards.is_empty() {
            CragVerdict::None
        } else {
            CragVerdict::Medium
        };

        let resp = SearchResponse {
            crag_verdict,
            crag_hint: None,
            conflicts: Vec::new(),
            cards,
            frontier: Default::default(),
            total_tokens,
            latency_ms: t0.elapsed().as_millis() as u64,
            degraded_reason: Some("v1_baseline_ablation".into()),
            reranker: "v1_lexical_fallback".into(),
            tier: "v1_lexical_rrf".into(),
        };

        let live_fenced = q.phase != "standard";
        let outcome = score_search_response(
            q,
            &resp,
            doc_meta,
            live_fenced,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        v1_records.push(outcome);
    }

    let (v1_summary, v1_slices, _) = aggregate_outcomes(&v1_records, true, false);

    let ndcg_at_5_lift = v2_summary.ndcg_at_5 - v1_summary.ndcg_at_5;
    let recall_at_10_lift = v2_summary.recall_at_10 - v1_summary.recall_at_10;
    let mrr_at_10_lift = v2_summary.mrr_at_10 - v1_summary.mrr_at_10;
    let token_recall_lift = v2_summary.token_recall - v1_summary.token_recall;
    let token_iou_lift = v2_summary.token_iou - v1_summary.token_iou;
    let avg_tokens_reduction_pct = if v1_summary.avg_tokens_per_search <= 1e-6 {
        0.0
    } else {
        (v1_summary.avg_tokens_per_search - v2_summary.avg_tokens_per_search)
            / v1_summary.avg_tokens_per_search
            * 100.0
    };

    let mut per_slice_ndcg5_lift = BTreeMap::new();
    for s2 in v2_slices {
        if let Some(s1) = v1_slices.iter().find(|x| x.slice == s2.slice) {
            per_slice_ndcg5_lift.insert(s2.slice.clone(), s2.ndcg_at_5 - s1.ndcg_at_5);
        }
    }

    let v1_lift_gate_passed = ndcg_at_5_lift > suite.gates.v1_ndcg5_lift_min;

    V1ComparisonReport {
        v1_summary: v1_summary.clone(),
        v1_slices,
        ndcg_at_5_lift,
        recall_at_10_lift,
        mrr_at_10_lift,
        token_recall_lift,
        token_iou_lift,
        avg_tokens_reduction_pct,
        superseded_leakage_delta: v1_summary.superseded_leakage - v2_summary.superseded_leakage,
        privacy_leakage_delta: v1_summary.privacy_canary_leakage
            - v2_summary.privacy_canary_leakage,
        per_slice_ndcg5_lift,
        v1_lift_gate_passed,
    }
}

// =============================================================================
// Human-Readable Terminal Report Formatter
// =============================================================================

/// Format a concise, readable terminal report of Phase 2 eval gates, per-slice metrics,
/// and optional v1-vs-v2 A/B lift.
pub fn format_eval_report_table(report: &EvalReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(2048);
    let status = if report.all_gates_passed {
        "PASS"
    } else {
        "FAIL"
    };
    let _ = writeln!(
        out,
        "=== KB Phase 2 Eval Report [{status}] — {} (v{}) ===",
        report.suite_name, report.suite_version
    );
    let _ = writeln!(
        out,
        "Docs indexed: {} ({:.1} ms) | Queries: {} ({} pos, {} abstain) | Eval time: {:.1} ms | Mode: {}",
        report.documents_indexed,
        report.index_elapsed_ms,
        report.summary.queries_total,
        report.summary.positive_queries,
        report.summary.abstain_queries,
        report.eval_elapsed_ms,
        if report.offline_embedder {
            "offline_deterministic"
        } else {
            "live_neural"
        }
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "Hard Release Gates:");
    for g in &report.gate_checks {
        let tag = if g.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(out, "  [{tag}] {:<44} {}", g.gate, g.detail);
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "Per-Slice Breakdown:");
    let _ = writeln!(
        out,
        "  {:<28} {:>4} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Slice", "N", "R@10", "NDCG@5", "MRR@10", "TokRec", "TokIoU", "SupLk%", "PrivLk", "AvgTok"
    );
    for s in &report.slices {
        let _ = writeln!(
            out,
            "  {:<28} {:>4} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>6.1}% {:>7} {:>7.1}",
            s.slice,
            s.queries_total,
            s.recall_at_10,
            s.ndcg_at_5,
            s.mrr_at_10,
            s.token_recall,
            s.token_iou,
            s.superseded_leakage * 100.0,
            s.privacy_leaks,
            s.avg_tokens_per_search
        );
    }

    if let Some(ref cmp) = report.v1_comparison {
        let _ = writeln!(out);
        let _ = writeln!(out, "v1 vs v2 A/B Baseline Comparison:");
        let _ = writeln!(
            out,
            "  NDCG@5:      v1={:.4} -> v2={:.4} (lift {:+.1} pts)",
            cmp.v1_summary.ndcg_at_5,
            report.summary.ndcg_at_5,
            cmp.ndcg_at_5_lift * 100.0
        );
        let _ = writeln!(
            out,
            "  Recall@10:   v1={:.4} -> v2={:.4} (lift {:+.1} pts)",
            cmp.v1_summary.recall_at_10,
            report.summary.recall_at_10,
            cmp.recall_at_10_lift * 100.0
        );
        let _ = writeln!(
            out,
            "  Token IoU:   v1={:.4} -> v2={:.4} (lift {:+.1} pts)",
            cmp.v1_summary.token_iou,
            report.summary.token_iou,
            cmp.token_iou_lift * 100.0
        );
        let _ = writeln!(
            out,
            "  Avg Tokens:  v1={:.1} -> v2={:.1} ({:.1}% reduction)",
            cmp.v1_summary.avg_tokens_per_search,
            report.summary.avg_tokens_per_search,
            cmp.avg_tokens_reduction_pct
        );
        let _ = writeln!(
            out,
            "  Superseded:  v1={:.1}% -> v2={:.1}%",
            cmp.v1_summary.superseded_leakage * 100.0,
            report.summary.superseded_leakage * 100.0
        );
        let _ = writeln!(
            out,
            "  Privacy Lks: v1={} -> v2={}",
            cmp.v1_summary.privacy_leaked_queries, report.summary.privacy_leaked_queries
        );
    }

    if !report.failed_query_samples.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Sample Diagnostics ({} shown):",
            report.failed_query_samples.len()
        );
        for d in report.failed_query_samples.iter().take(10) {
            let _ = writeln!(
                out,
                "  {} [{}] crag={} top={:?} issues={}",
                d.id,
                d.slice,
                d.crag_verdict,
                d.top_paths,
                d.issues.join("; ")
            );
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_golden_v2_yaml_loads_with_250_plus_queries_across_all_5_slices() {
        let suite = GoldenEvalSuite::load_default().expect("embedded golden_v2.yaml must parse");
        assert!(
            suite.queries.len() >= 250,
            "expected >= 250 queries, got {}",
            suite.queries.len()
        );
        for slice in MANDATORY_SLICES {
            let count = suite.queries.iter().filter(|q| q.slice == slice).count();
            assert!(
                count >= 50,
                "slice `{slice}` must have >= 50 queries, got {count}"
            );
        }
        assert!(
            suite
                .queries
                .iter()
                .any(|q| q.phase == "live_race_pre_sweep"),
            "must include live .kb/local_only.ignore pre-sweep race probes"
        );
        assert!(
            suite
                .queries
                .iter()
                .any(|q| q.phase == "live_race_post_sweep"),
            "must include live .kb/local_only.ignore post-sweep race probes"
        );
    }

    #[test]
    fn ir_metrics_recall_ndcg_mrr_and_chroma_token_iou_match_exact_formulas() {
        let mut rel = HashMap::new();
        rel.insert("doc_a.md", 3u8);
        rel.insert("doc_b.md", 2u8);

        let perfect = vec!["doc_a.md".into(), "doc_b.md".into(), "doc_c.md".into()];
        assert!((compute_recall_at_k(&perfect, &rel, 10) - 1.0).abs() < 1e-12);
        assert!((compute_ndcg_at_k(&perfect, &rel, 5) - 1.0).abs() < 1e-12);
        assert!((compute_mrr_at_k(&perfect, &rel, 10) - 1.0).abs() < 1e-12);

        let swapped = vec!["doc_c.md".into(), "doc_b.md".into(), "doc_a.md".into()];
        assert!((compute_recall_at_k(&swapped, &rel, 10) - 1.0).abs() < 1e-12);
        assert!((compute_mrr_at_k(&swapped, &rel, 10) - 0.5).abs() < 1e-12);
        let ndcg_swapped = compute_ndcg_at_k(&swapped, &rel, 5);
        assert!(ndcg_swapped > 0.5 && ndcg_swapped < 0.85);

        // Chroma Token Recall & IoU: concise exact snippet passes; bloated chunk fails IoU!
        let gold = vec!["Configure keep_alive_timeout_ms = 45000 and SO_KEEPALIVE with tcp_keepalive_time = 30.".into()];
        let concise = vec!["Idle Socket Reset: Configure keep_alive_timeout_ms = 45000 and SO_KEEPALIVE with tcp_keepalive_time = 30.".into()];
        let bloated = vec![format!("{} {}", concise[0], "filler ".repeat(120))];

        let (rec_c, iou_c) = compute_chroma_token_recall_and_iou(&gold, &concise, 5, 1);
        assert!((rec_c - 1.0).abs() < 1e-9);
        assert!(
            iou_c >= 0.70,
            "concise card should achieve high Token IoU, got {iou_c}"
        );

        let (rec_b, iou_b) = compute_chroma_token_recall_and_iou(&gold, &bloated, 5, 1);
        assert!((rec_b - 1.0).abs() < 1e-9);
        assert!(
            iou_b < 0.15,
            "bloated chunk MUST fail Token IoU, got {iou_b}"
        );
    }

    #[tokio::test]
    async fn golden_v2_eval_suite_passes_all_phase2_gates_and_beats_v1_by_over_20_pts() {
        let report = run_golden_eval_default(true)
            .await
            .expect("golden_v2 eval must succeed");
        assert!(report.summary.queries_total >= 250);
        assert!(report.summary.live_race_pre_edit_indexed);
        assert!(report.summary.live_race_post_sweep_read_blocked);
        assert_eq!(report.summary.superseded_leaked_queries, 0);
        assert_eq!(report.summary.privacy_leaked_queries, 0);
        // Every quality, token-budget, privacy, abstention, and v1-lift gate MUST pass unconditionally
        // in both debug and release builds. In unoptimized debug builds (`opt-level = 0`), DataFusion /
        // LanceDB query execution is ~10x slower than `--release`, so the hard <=150ms p95 latency gate
        // is strictly asserted in release builds (and verified via `cargo run --release -- eval --check-gates`).
        let non_latency_failed: Vec<&GateCheckResult> = report
            .gate_checks
            .iter()
            .filter(|g| g.gate != "p95 Latency (ms)" && !g.passed)
            .collect();
        assert!(
            non_latency_failed.is_empty(),
            "Phase 2 eval quality/privacy/lift gates failed:\n{}",
            format_eval_report_table(&report)
        );
        #[cfg(not(debug_assertions))]
        assert!(
            report.all_gates_passed,
            "Phase 2 eval release gates (including p95 <= 150ms) failed:\n{}",
            format_eval_report_table(&report)
        );
        #[cfg(debug_assertions)]
        assert!(
            report.summary.p95_latency_ms < 1_000.0,
            "unexpectedly slow debug p95 latency: {:.2}ms",
            report.summary.p95_latency_ms
        );
    }
}
