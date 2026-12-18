//! Phase 2 Closed-Loop Evaluation (`kb eval`) and Behavioral Gap Reporting (`kb gaps`) CLI handlers.

use std::path::PathBuf;

use anyhow::Result;
use kb_core::KbConfig;
use kb_engine::eval_runner::{
    EvalReport, EvalRunOptions, GoldenEvalSuite, format_eval_report_table, run_golden_eval,
};
use kb_store::DocGapReport;

/// Options passed from `kb eval [--suite <path>] [--json] [--check-gates] [--compare-v1]`.
#[derive(Debug, Clone)]
pub struct EvalCliArgs {
    pub suite_path: Option<PathBuf>,
    pub json: bool,
    pub compare_v1: bool,
    pub live_models: bool,
}

/// Execute `kb eval` over `eval/golden_v2.yaml` (or a custom `--suite` YAML path), print either
/// pretty JSON or a structured terminal table, and return the full [`EvalReport`].
pub async fn execute_eval_command(cfg: Option<KbConfig>, args: EvalCliArgs) -> Result<EvalReport> {
    let suite = match args.suite_path {
        Some(ref path) => GoldenEvalSuite::load_from_path(path)?,
        None => GoldenEvalSuite::load_default()?,
    };

    let report = run_golden_eval(
        &suite,
        EvalRunOptions {
            offline_embedder: !args.live_models,
            compare_v1: args.compare_v1,
            base_config: cfg,
        },
    )
    .await?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_eval_report_table(&report));
    }

    Ok(report)
}

/// Format a human-readable summary of [`DocGapReport`] for `kb gaps` (non-`--json` mode).
pub fn format_doc_gaps_table(report: &DocGapReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "=== KB Behavioral Telemetry & Documentation Gaps (last {} days) ===",
        report.window_days
    );
    let _ = writeln!(
        out,
        "Events: {} | Searches: {} | Opens (outline/read): {} | Avg latency: {:.1} ms | Avg tokens: {:.1}",
        report.total_events,
        report.total_searches,
        report.total_opens,
        report.avg_search_latency_ms,
        report.avg_search_tokens_returned
    );
    let _ = writeln!(
        out,
        "Re-query reformulation rate ({}s window): {:.1}% ({} re-queries)",
        report.requery_window_secs,
        report.requery_reformulation_rate * 100.0,
        report.requery_count
    );

    let _ = writeln!(out);
    if report.low_conversion_docs.is_empty() {
        let _ = writeln!(
            out,
            "Low-Conversion Clickbait Cards (<5% opens): none flagged"
        );
    } else {
        let _ = writeln!(
            out,
            "Low-Conversion Clickbait Cards ({} flagged):",
            report.low_conversion_docs.len()
        );
        let _ = writeln!(
            out,
            "  {:<44} {:>8} {:>8} {:>8}",
            "Document", "Top3Imp", "Opens", "Conv%"
        );
        for d in &report.low_conversion_docs {
            let label = d.rel_path.as_deref().unwrap_or(&d.doc_id);
            let _ = writeln!(
                out,
                "  {:<44} {:>8} {:>8} {:>7.1}%",
                label,
                d.top3_impressions,
                d.opens,
                d.conversion_rate * 100.0
            );
        }
    }

    let _ = writeln!(out);
    if report.missing_doc_clusters.is_empty() {
        let _ = writeln!(
            out,
            "Missing Documentation Backlog (weak/zero-hit queries={}): none",
            report.total_weak_or_zero_hit_queries
        );
    } else {
        let _ = writeln!(
            out,
            "Ranked Missing Documentation Backlog ({} clusters from {} weak/zero-hit queries):",
            report.missing_doc_clusters.len(),
            report.total_weak_or_zero_hit_queries
        );
        for (idx, c) in report.missing_doc_clusters.iter().enumerate() {
            let _ = writeln!(
                out,
                "  {}. [count={}, low_crag={}, zero_hit={}] \"{}\" (keywords: {})",
                idx + 1,
                c.query_count,
                c.low_crag_count,
                c.zero_hit_count,
                c.representative_query,
                c.keywords.join(", ")
            );
        }
    }

    out
}
