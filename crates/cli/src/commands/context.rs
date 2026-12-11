// SPDX-License-Identifier: AGPL-3.0-only

//! `kat0-nex0 context` subcommand handler (`bench`, `bench-retrieval`).

use std::process::ExitCode;

use clap::Subcommand;
use kat0_nex0_context::{
    ContextBenchmarkReport, LLMLINGUA2_MULTILINGUAL_SPEC, RetrievalBenchmarkReport,
    run_context_benchmark, run_retrieval_benchmark,
};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_store::with_in_memory_store;

#[derive(Debug, Subcommand)]
pub(crate) enum ContextAction {
    /// Run the reproducible multilingual Context Optimization benchmark (Baseline vs Structural vs Local LLMLingua-2).
    Bench {
        /// Number of timed iterations per strategy (1..=50).
        #[arg(long, default_value_t = 5)]
        iterations: usize,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run the reproducible Context Retrieval benchmark (Recall@5, Precision@5, MRR, and end-to-end fact coverage).
    BenchRetrieval {
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

pub(crate) async fn run_context(action: ContextAction) -> Result<ExitCode, CoreError> {
    match action {
        ContextAction::Bench { iterations, json } => {
            let report = tokio::task::spawn_blocking(move || run_context_benchmark(iterations))
                .await
                .map_err(|err| {
                    CoreError::Compression(format!("benchmark worker failed: {err}"))
                })??;
            if json {
                let rendered = serde_json::to_string_pretty(&report).map_err(|err| {
                    CoreError::Compression(format!("failed to serialize benchmark: {err}"))
                })?;
                println!("{rendered}");
            } else {
                print!("{}", format_context_benchmark(&report));
            }
        }
        ContextAction::BenchRetrieval { json } => {
            let report =
                tokio::task::spawn_blocking(|| with_in_memory_store(run_retrieval_benchmark))
                    .await
                    .map_err(|err| {
                        CoreError::Storage(format!("retrieval benchmark worker failed: {err}"))
                    })??;
            if json {
                let rendered = serde_json::to_string_pretty(&report).map_err(|err| {
                    CoreError::Storage(format!("failed to serialize retrieval benchmark: {err}"))
                })?;
                println!("{rendered}");
            } else {
                print!("{}", format_retrieval_benchmark(&report));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn format_context_benchmark(report: &ContextBenchmarkReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "kat0-nex0 context bench ({} corpus cases x {} iterations)\n",
        report.corpus_cases, report.iterations
    ));
    out.push_str(&format!(
        "Reference model spec: {} (license={}, window={} tok, est_disk={} MiB, est_ram={} MiB)\n",
        LLMLINGUA2_MULTILINGUAL_SPEC.model_id,
        LLMLINGUA2_MULTILINGUAL_SPEC.spdx_license,
        LLMLINGUA2_MULTILINGUAL_SPEC.max_sequence_tokens,
        LLMLINGUA2_MULTILINGUAL_SPEC.disk_footprint_mb,
        LLMLINGUA2_MULTILINGUAL_SPEC.peak_ram_mb,
    ));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    for s in &report.strategies {
        let rss = s.peak_rss_kb.map_or_else(
            || "n/a".to_owned(),
            |kb| format!("{:.1} MiB", kb as f64 / 1024.0),
        );
        out.push_str(&format!(
            "- {}\n  tokens: {} -> {} (net savings: {:.1}%)\n  breakdown (disjoint): checkpoint={}, dedup={}, fts5/ref={}, mcp_prog={}, compression={}\n  latency: avg={:.2}ms, p95={:.2}ms | peak_rss={} | critical_preserved={:.1}% | fallbacks={}\n",
            s.strategy_name,
            s.baseline_tokens,
            s.final_tokens,
            s.net_savings_pct,
            s.savings.checkpoint_saved_tokens,
            s.savings.dedup_saved_tokens,
            s.savings.fts5_and_ref_saved_tokens,
            s.savings.mcp_progressive_saved_tokens,
            s.savings.compression_saved_tokens,
            s.avg_latency_ms,
            s.p95_latency_ms,
            rss,
            s.critical_preservation_pct,
            s.fallback_count,
        ));
    }
    out
}

fn format_retrieval_benchmark(report: &RetrievalBenchmarkReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "kat0-nex0 context bench-retrieval ({} scenarios, top-k={})\n",
        report.scenario_count, report.top_k
    ));
    out.push_str(&format!(
        "Aggregate IR metrics: Recall@{}={:.1}% | Precision@{}={:.1}% | MRR={:.3}\n",
        report.top_k,
        report.mean_recall_at_k * 100.0,
        report.top_k,
        report.mean_precision_at_k * 100.0,
        report.mean_mrr,
    ));
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("Per-scenario retrieval breakdown:\n");
    for case in &report.cases {
        out.push_str(&format!(
            "- {} ({})\n  hits={}/{} (returned={}) | Recall@{}={:.1}% | Precision@{}={:.1}% | RR={:.3}\n  fact_coverage: without_retrieval={:.1}% -> with_retrieval={:.1}%\n",
            case.case_id,
            case.description,
            case.hits_in_top_k,
            case.relevant_count,
            case.retrieved_count,
            report.top_k,
            case.recall_at_k * 100.0,
            report.top_k,
            case.precision_at_k * 100.0,
            case.reciprocal_rank,
            case.fact_coverage_without_retrieval_pct,
            case.fact_coverage_with_retrieval_pct,
        ));
    }
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("End-to-end comparison (Context Optimization vs Context Retrieval):\n");
    for strat in &report.end_to_end {
        out.push_str(&format!(
            "- {}\n  delivered_tokens={} (savings={:.1}%) | mean_fact_coverage={:.1}%\n",
            strat.strategy_name,
            strat.total_delivered_tokens,
            strat.net_savings_pct,
            strat.mean_fact_coverage_pct,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_benchmark_table_renders_strategies() -> Result<(), Box<dyn std::error::Error>> {
        let bench = run_context_benchmark(2)?;
        let table = format_context_benchmark(&bench);
        assert!(table.contains("Baseline (no optimization)"));
        assert!(table.contains("Structural + Local LLMLingua-2"));
        assert!(table.contains("critical_preserved=100.0%"));
        Ok(())
    }

    #[test]
    fn retrieval_benchmark_measures_high_recall_mrr_and_end_to_end_coverage()
    -> Result<(), Box<dyn std::error::Error>> {
        let report = with_in_memory_store(run_retrieval_benchmark)?;
        assert_eq!(report.top_k, 5);
        assert_eq!(report.scenario_count, 4);
        assert!(
            report.mean_recall_at_k >= 0.90,
            "expected mean Recall@5 >= 0.90, got {:.3}",
            report.mean_recall_at_k
        );
        assert!(
            report.mean_mrr >= 0.80,
            "expected mean MRR >= 0.80, got {:.3}",
            report.mean_mrr
        );
        assert_eq!(report.end_to_end.len(), 3);
        let without_ret = &report.end_to_end[1];
        let with_ret = &report.end_to_end[2];
        assert!(
            with_ret.mean_fact_coverage_pct > without_ret.mean_fact_coverage_pct,
            "retrieval must strictly improve pre-checkpoint golden fact coverage ({:.1}% vs {:.1}%)",
            with_ret.mean_fact_coverage_pct,
            without_ret.mean_fact_coverage_pct
        );
        assert!(
            with_ret.mean_fact_coverage_pct >= 90.0,
            "expected >= 90% fact coverage with retrieval, got {:.1}%",
            with_ret.mean_fact_coverage_pct
        );
        let rendered = format_retrieval_benchmark(&report);
        assert!(rendered.contains("Recall@5="));
        assert!(rendered.contains("MRR="));
        assert!(rendered.contains("Optimized WITH retrieval"));
        Ok(())
    }
}
