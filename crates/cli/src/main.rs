// SPDX-License-Identifier: AGPL-3.0-only

//! `kat0-nex0` CLI binary and ACP entry point (Layer 3 adapter).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use directories::BaseDirs;
use kat0_nex0_acp::{AcpServer, DebugTraceRecord, TwoHopDebugLog, read_session_trace_records};
use kat0_nex0_context::{
    ContextBenchmarkReport, HandoffBuilder, LLMLINGUA2_MULTILINGUAL_SPEC, NoopCompressor,
    RetrievalBenchmarkReport, count_tokens, run_context_benchmark, run_retrieval_benchmark,
};
use kat0_nex0_core::config::{Nex0Config, SUPPORTED_SCHEMA_VERSION};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, PermissionDecision, TrustScope};
use kat0_nex0_core::redaction::{SecretRedactor, SharedRedactor, WireTracer};
use kat0_nex0_core::session::{SessionId, TokenBudget};
use kat0_nex0_core::traits::CredentialProvider;
use kat0_nex0_mcp::{
    BrokerBindTarget, BrokerCredentialResolver, DenyOnAskPrompter, EnvCredentialProvider,
    McpBrokerService, McpBrokerServiceConfig, McpDiscoveryMode, McpPolicyEvaluator,
    NoopToolEventRecorder, PROGRESSIVE_CALL_TOOL, PROGRESSIVE_DESCRIBE_TOOL,
    PROGRESSIVE_SEARCH_TOOL, ToolRegistry, build_local_upstream_client,
    detect_duplicate_mcp_configs, serve_stdio_bridge,
};
use kat0_nex0_runtimes::{
    AgentRegistry, DiscoveryFailure, RuntimeCatalogEntry, RuntimeProbeReport,
    probe_configured_runtimes,
};
use kat0_nex0_store::{AsyncSqliteStore, StoreHealth, with_in_memory_store};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "kat0-nex0",
    version,
    about = "Session-centric multi-agent orchestrator for Zed and ACP clients"
)]
struct Cli {
    /// Optional explicit path to kat0-nex0.toml (defaults to ~/.config/kat0-nex0/kat0-nex0.toml).
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Optional explicit path to the local SQLite database (defaults to ~/.local/share/kat0-nex0/kat0-nex0.db).
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    /// Emit secret-redacted protocol wire traces to stderr for ACP/App Server/MCP debugging.
    #[arg(long, global = true)]
    trace_wire: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Validate configuration, local SQLite WAL/FTS5 store, local MCP readiness, and native runtimes.
    Doctor,
    /// Start the Agent Client Protocol (ACP) stdio server for Zed and compatible clients.
    Acp {
        /// Opt-in two-hop debug traffic inspector (disabled by default; writes 0600 rotating JSONL in ~/.local/share/kat0-nex0/traces/).
        #[arg(long)]
        debug_log: bool,
        /// Optional explicit directory for --debug-log rotating JSONL traces.
        #[arg(long)]
        debug_log_dir: Option<PathBuf>,
    },
    /// Inspect configured external runtimes.
    Agents {
        #[command(subcommand)]
        action: AgentsAction,
    },
    /// Inspect discovered models across runtimes.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Inspect local MCP server configuration and manage persisted MCP tool grants.
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Internal isolated STDIO bridge exposing kat0-nex0's local MCP broker.
    #[command(hide = true)]
    McpBridge,
    /// Inspect persisted logical sessions.
    Session {
        #[command(subcommand)]
        action: SessionAction,
    },
    /// Run Context Optimization Engine diagnostics and reproducible benchmarks.
    Context {
        #[command(subcommand)]
        action: ContextAction,
    },
    /// Manage explicit workspace trust authorizations.
    Workspace {
        #[command(subcommand)]
        action: WorkspaceAction,
    },
}

#[derive(Debug, Subcommand)]
enum McpAction {
    /// List configured local MCP servers and access mode.
    List,
    /// List persisted MCP tool grants for a workspace.
    Grants {
        /// Path to the workspace directory.
        #[arg(long)]
        workspace: PathBuf,
    },
    /// Revoke persisted MCP tool grants for a workspace.
    Revoke {
        /// Path to the workspace directory.
        #[arg(long)]
        workspace: PathBuf,
        /// Specific tool name to revoke (required unless --all is passed).
        #[arg(long)]
        tool: Option<String>,
        /// Revoke every persisted MCP tool grant for the workspace.
        #[arg(long)]
        all: bool,
    },
}

#[derive(Debug, Subcommand)]
enum AgentsAction {
    /// List configured runtimes from kat0-nex0.toml.
    List,
    /// Probe enabled runtimes in parallel for binary availability and versions.
    Discover,
    /// Show detailed status of configured runtimes.
    Status,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List dynamically discovered models across all enabled runtimes.
    List {
        /// Bypass SQLite model_cache and force live parallel discovery.
        #[arg(long)]
        refresh: bool,
    },
}

#[derive(Debug, Subcommand)]
enum SessionAction {
    /// List stored logical sessions.
    List,
    /// Inspect a logical session's runtimes, checkpoints, tasks, workspace drift, and events.
    Show {
        /// Logical session identifier to inspect.
        session_id: String,
        /// Maximum number of recent events to display.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Inspect two-hop redacted traffic traces recorded by `kat0-nex0 acp --debug-log`.
    Trace {
        /// Logical session identifier to correlate across both protocol hops.
        session_id: String,
        /// Maximum number of recent correlated trace frames to display.
        #[arg(long, default_value_t = 100)]
        limit: usize,
        /// Optional explicit traces directory (defaults to ~/.local/share/kat0-nex0/traces/).
        #[arg(long)]
        traces_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ContextAction {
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

#[derive(Debug, Subcommand)]
enum WorkspaceAction {
    /// List persisted workspace trust records.
    List,
    /// Grant persistent trust to a canonical project directory.
    Trust {
        /// Path to the workspace directory to authorize.
        path: PathBuf,
    },
    /// Revoke persisted trust for a project directory.
    Revoke {
        /// Path to the workspace directory to revoke.
        path: PathBuf,
    },
    /// Inspect immutable permission audit records (isolated from LLM context).
    Audit {
        /// Optional workspace directory filter.
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Maximum number of recent audit entries to display.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
}

struct AppPaths {
    config_path: PathBuf,
    db_path: PathBuf,
    traces_dir: PathBuf,
}

fn resolve_paths(cli: &Cli) -> Result<AppPaths, CoreError> {
    let base = BaseDirs::new()
        .ok_or_else(|| CoreError::InvalidPath("could not resolve user base directories".into()))?;
    let config_path = cli
        .config
        .clone()
        .unwrap_or_else(|| base.config_dir().join("kat0-nex0").join("kat0-nex0.toml"));
    let db_path = cli
        .db
        .clone()
        .unwrap_or_else(|| base.data_local_dir().join("kat0-nex0").join("kat0-nex0.db"));
    let traces_dir = base.data_local_dir().join("kat0-nex0").join("traces");
    Ok(AppPaths {
        config_path,
        db_path,
        traces_dir,
    })
}

fn load_config(path: &Path) -> Result<(Nex0Config, bool), CoreError> {
    if !path.exists() {
        let cfg = Nex0Config::default();
        cfg.validate()?;
        return Ok((cfg, false));
    }
    let raw = std::fs::read_to_string(path).map_err(|err| {
        CoreError::InvalidConfig(format!("failed to read '{}': {err}", path.display()))
    })?;
    let cfg = Nex0Config::from_toml_str(&raw)?;
    if cfg.has_any_token_command() {
        verify_config_not_group_or_world_writable(path)?;
    }
    Ok((cfg, true))
}

#[cfg(unix)]
fn verify_config_not_group_or_world_writable(path: &Path) -> Result<(), CoreError> {
    use std::os::unix::fs::PermissionsExt;

    let meta = std::fs::metadata(path).map_err(|err| {
        CoreError::InvalidConfig(format!(
            "failed to inspect permissions on config '{}': {err}",
            path.display()
        ))
    })?;
    let mode = meta.permissions().mode();
    if (mode & 0o022) != 0 {
        return Err(CoreError::InvalidConfig(format!(
            "config '{}' defines token_command but is group/world-writable (mode {:04o}); restrict to 0600 or 0644",
            path.display(),
            mode & 0o7777
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_config_not_group_or_world_writable(_path: &Path) -> Result<(), CoreError> {
    Ok(())
}

fn build_redactor_and_tracer(
    config: &Nex0Config,
    enabled: bool,
    creds: &dyn CredentialProvider,
) -> Result<(SharedRedactor, WireTracer), CoreError> {
    let mut redactor = SecretRedactor::new();
    for server in config.mcp.servers.values() {
        if let Some(env_key) = &server.token_env
            && let Ok(secret) = creds.resolve(env_key)
        {
            redactor.register(secret);
        }
    }
    let shared = SharedRedactor::new(redactor);
    let tracer = WireTracer::new(enabled, config.limits.max_trace_line_bytes, shared.clone())?;
    Ok((shared, tracer))
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn canonicalize_workspace(path: &Path) -> Result<CanonicalWorkspaceRoot, CoreError> {
    let canonical = std::fs::canonicalize(path).map_err(|err| {
        CoreError::InvalidPath(format!(
            "failed to canonicalize '{}': {err}",
            path.display()
        ))
    })?;
    if !canonical.is_dir() {
        return Err(CoreError::InvalidPath(format!(
            "'{}' is not a directory",
            canonical.display()
        )));
    }
    let as_str = canonical
        .to_str()
        .ok_or_else(|| CoreError::InvalidPath("workspace path is not valid UTF-8".into()))?;
    CanonicalWorkspaceRoot::new(as_str)
}

fn print_store_health(db_path: &Path, health: &StoreHealth) {
    let perms = if health.permissions_restricted {
        "owner-only"
    } else {
        "unrestricted-warn"
    };
    println!(
        "[ok]   store:  {} (journal={}, fts5={}, schema=v{}, perms={perms})",
        db_path.display(),
        health.journal_mode,
        health.fts5_ready,
        health.schema_version,
    );
}

fn print_runtime_reports(reports: &[RuntimeProbeReport]) -> bool {
    let mut any_enabled_available = false;
    println!("[info] runtimes:");
    for report in reports {
        if report.available {
            any_enabled_available = true;
            println!(
                "       [ok]   {:<12} ({:?}) -> {} [{}]",
                report.name,
                report.runtime_type,
                report.command,
                report.version.as_deref().unwrap_or("unknown version")
            );
        } else if !report.enabled {
            println!(
                "       [skip] {:<12} ({:?}) -> disabled",
                report.name, report.runtime_type
            );
        } else {
            println!(
                "       [warn] {:<12} ({:?}) -> {} ({})",
                report.name,
                report.runtime_type,
                report.command,
                report.detail.as_deref().unwrap_or("unavailable")
            );
        }
    }
    any_enabled_available
}

fn print_unified_catalog(entries: &[RuntimeCatalogEntry], failures: &[DiscoveryFailure]) {
    let mut printed_any = false;
    for entry in entries {
        let source = if entry.from_cache { "cache" } else { "live" };
        for model in &entry.catalog.models {
            printed_any = true;
            let reasoning = if model.reasoning_options.is_empty() {
                "-".to_owned()
            } else {
                model
                    .reasoning_options
                    .iter()
                    .map(|opt| opt.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            println!(
                "{}\t{}\t{}\treasoning={reasoning}\tsource={source}",
                model.qualified_id(),
                model.provider,
                model.display_name,
            );
        }
    }
    if !printed_any {
        println!("No models discovered from enabled runtimes.");
    }
    for failure in failures {
        eprintln!("[warn] {}: {}", failure.runtime_id, failure.reason);
    }
}

async fn format_session_show(
    store: &AsyncSqliteStore,
    session_id: &SessionId,
    limit: usize,
) -> Result<String, CoreError> {
    let sessions = store.list_sessions().await?;
    if !sessions.contains(session_id) {
        return Err(CoreError::Storage(format!(
            "logical session '{session_id}' not found"
        )));
    }

    let workspace = store.get_session_workspace(session_id.clone()).await?;
    let runtime_sessions = store.list_runtime_sessions(session_id.clone()).await?;
    let checkpoints = store.list_checkpoints(session_id.clone()).await?;
    let tasks = store.list_tasks(session_id.clone()).await?;
    let snapshot = store.latest_workspace_snapshot(session_id.clone()).await?;
    let metrics = store.list_token_metrics(session_id.clone()).await?;
    let events = store.list_events_after(session_id.clone(), None).await?;

    let mut out = String::new();
    out.push_str(&format!("Session: {session_id}\n"));
    out.push_str(&format!(
        "Workspace: {}\n",
        workspace
            .as_ref()
            .map(|w| w.as_str())
            .unwrap_or("(unspecified)")
    ));

    out.push_str("Runtime sessions:\n");
    if runtime_sessions.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for (handle, status) in &runtime_sessions {
            out.push_str(&format!(
                "  - {} -> {} [{}]\n",
                handle.runtime_id, handle.native_session_id, status
            ));
        }
    }

    out.push_str("Checkpoints:\n");
    if checkpoints.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for cp in &checkpoints {
            out.push_str(&format!(
                "  - {} -> event #{}\n",
                cp.runtime_id, cp.last_confirmed_event_id.0
            ));
        }
    }

    out.push_str("Tasks:\n");
    if tasks.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for task in &tasks {
            out.push_str(&format!(
                "  - [{}] {}: {}\n",
                task.status.as_str(),
                task.task_id,
                task.title
            ));
        }
    }

    out.push_str("Latest workspace snapshot:\n");
    if let Some(snap) = &snapshot {
        for line in snap.render_summary().lines() {
            out.push_str(&format!("  {line}\n"));
        }
    } else {
        out.push_str("  (none)\n");
    }

    out.push_str("Token metrics (estimated handoff vs real runtime usage):\n");
    if metrics.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for m in &metrics {
            let real_in = m
                .real_input_tokens
                .map_or_else(|| "n/a".to_owned(), |v| v.to_string());
            let real_out = m
                .real_output_tokens
                .map_or_else(|| "n/a".to_owned(), |v| v.to_string());
            let rss = m.peak_rss_kb.map_or_else(
                || "n/a".to_owned(),
                |kb| format!("{:.1}MiB", kb as f64 / 1024.0),
            );
            let target_label = format_runtime_model(&m.runtime_id, m.model_id.as_deref());
            out.push_str(&format!(
                "  - {} @ {}: est_handoff={}->{} tok ({}->{} B), saved[cp={}, dedup={}, ref={}, mcp={}, comp={}], real_runtime=[in={}, out={}], backend={}, comp_ms={}, rss={}, fallback={}\n",
                m.turn_id.as_str(),
                target_label,
                m.estimated_original_tokens,
                m.estimated_final_tokens,
                m.estimated_original_bytes,
                m.estimated_final_bytes,
                m.savings.checkpoint_saved_tokens,
                m.savings.dedup_saved_tokens,
                m.savings.fts5_and_ref_saved_tokens,
                m.savings.mcp_progressive_saved_tokens,
                m.savings.compression_saved_tokens,
                real_in,
                real_out,
                m.compressor_backend,
                m.compression_ms,
                rss,
                m.used_fallback,
            ));
        }
    }

    let total_events = events.len();
    let est_tokens: usize = events.iter().map(|e| count_tokens(&e.content)).sum();
    let skip = total_events.saturating_sub(limit);
    out.push_str(&format!(
        "Events (showing {} of {total_events}, ~{est_tokens} est. tokens):\n",
        total_events - skip
    ));
    for ev in events.into_iter().skip(skip) {
        let single_line = ev.content.replace(['\r', '\n'], " ");
        let preview = truncate_utf8_preview(&single_line, 120);
        let origin_label = format_runtime_model(&ev.runtime_id, ev.model_id.as_deref());
        out.push_str(&format!(
            "  #{} [{}|{}] @ {}: {}\n",
            ev.event_id.0,
            ev.kind.as_str(),
            ev.criticality.as_str(),
            origin_label,
            preview
        ));
    }

    Ok(out)
}

fn format_session_trace(
    session_id: &SessionId,
    traces_dir: &Path,
    records: &[DebugTraceRecord],
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Two-hop trace for session '{}' (dir: {})\n",
        session_id.as_str(),
        traces_dir.display()
    ));
    if records.is_empty() {
        out.push_str(
            "  (no correlated trace records found; launch with `kat0-nex0 acp --debug-log` to capture traffic)\n",
        );
        return out;
    }
    for rec in records {
        let arrow = if rec.direction == "outbound" {
            "-->"
        } else {
            "<--"
        };
        let method = rec.method.as_deref().unwrap_or("-");
        let tp = rec.traceparent.as_deref().unwrap_or("-");
        let payload_str = serde_json::to_string(&rec.payload).unwrap_or_default();
        let preview = truncate_utf8_preview(&payload_str, 160);
        out.push_str(&format!(
            "  [{}] {} {} method={} traceparent={} {}\n",
            rec.timestamp_ms, rec.channel, arrow, method, tp, preview
        ));
    }
    out
}

fn format_runtime_model(
    runtime_id: &kat0_nex0_core::session::RuntimeId,
    model_id: Option<&str>,
) -> String {
    match model_id.filter(|m| !m.trim().is_empty()) {
        Some(model) => format!("{runtime_id}/{model}"),
        None => runtime_id.as_str().to_owned(),
    }
}

async fn format_workspace_audit(
    store: &AsyncSqliteStore,
    workspace_root: Option<CanonicalWorkspaceRoot>,
    limit: usize,
) -> Result<String, CoreError> {
    let entries = store.list_permission_audit(workspace_root, limit).await?;
    if entries.is_empty() {
        return Ok("No permission audit records found.\n".to_owned());
    }
    let mut out = String::new();
    for entry in entries {
        out.push_str(&format!(
            "#{}\t{}\t{}\t{}\t{}\n",
            entry.audit_id.unwrap_or(0),
            entry.recorded_at_ms,
            entry.scope,
            entry.action,
            entry.workspace_root.as_str()
        ));
    }
    Ok(out)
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

fn truncate_utf8_preview(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    &input[..end]
}

async fn run_doctor(paths: &AppPaths, trace_wire: bool) -> Result<bool, CoreError> {
    println!("kat0-nex0 doctor");
    println!("----------------");

    let (config, from_file) = load_config(&paths.config_path)?;
    if from_file {
        println!(
            "[ok]   config: {} (schema v{}/{SUPPORTED_SCHEMA_VERSION})",
            paths.config_path.display(),
            config.schema_version
        );
    } else {
        println!(
            "[info] config: {} not found; using validated defaults (schema v{}/{SUPPORTED_SCHEMA_VERSION})",
            paths.config_path.display(),
            config.schema_version
        );
    }
    println!(
        "[ok]   limits: max_message_bytes={}, max_tool_output_bytes={}, max_trace_line_bytes={}",
        config.limits.max_message_bytes,
        config.limits.max_tool_output_bytes,
        config.limits.max_trace_line_bytes,
    );

    let creds = EnvCredentialProvider;
    let (_redactor, tracer) = build_redactor_and_tracer(&config, trace_wire, &creds)?;
    println!(
        "[ok]   trace:  wire={}",
        if tracer.is_enabled() {
            "enabled (redacted)"
        } else {
            "disabled"
        }
    );

    let store = AsyncSqliteStore::open(&paths.db_path).await?;
    let health = store.health_check().await?;
    print_store_health(&paths.db_path, &health);

    let budget = TokenBudget::new(config.context.max_handoff_tokens)?;
    let _builder = HandoffBuilder::new(budget, config.context.deduplicate);
    let _baseline = NoopCompressor;
    println!(
        "[ok]   context: strategy={}, max_handoff_tokens={}, compression={} ({}, fallback={}, ref_window={})",
        config.context.strategy,
        budget.max_tokens(),
        config.context.compression.engine,
        config.context.compression.backend,
        config.context.compression.fallback,
        LLMLINGUA2_MULTILINGUAL_SPEC.max_sequence_tokens,
    );

    let broker_bind = BrokerBindTarget::ephemeral_loopback();
    let cred_resolver = BrokerCredentialResolver::default();
    let policy_eval = McpPolicyEvaluator::new(config.permissions.mcp.clone());
    let default_unknown =
        policy_eval.evaluate_call("unknown", false, false, PermissionDecision::Allow);
    println!(
        "[ok]   mcp:    enabled={}, mode={}, broker={broker_bind:?}, discovery={}, unknown_tool={default_unknown:?}",
        config.mcp.enabled,
        config.mcp.access_mode.as_str(),
        config.mcp.tool_discovery,
    );
    if config.mcp.tool_discovery == "progressive" {
        println!(
            "       progressive tools: {PROGRESSIVE_SEARCH_TOOL}, {PROGRESSIVE_DESCRIBE_TOOL}, {PROGRESSIVE_CALL_TOOL}"
        );
    }
    if config.mcp.servers.is_empty() {
        println!("       servers: none configured (local MCPs and MCPHub are optional)");
    } else {
        for (name, server) in &config.mcp.servers {
            let cred_status = cred_resolver.describe_sources(server);
            let target = server
                .url
                .as_deref()
                .or(server.command.as_deref())
                .unwrap_or("(unconfigured)");
            println!(
                "       server '{name}': role={}, transport={}, target={target}, enabled={}, creds=[{cred_status}]",
                server.role.as_str(),
                server.transport,
                server.enabled,
            );
        }
        let duplicates = detect_duplicate_mcp_configs(&config.mcp.servers);
        for dup in duplicates {
            println!(
                "       [warn] duplicate global MCP '{}' in {} ({}): {}",
                dup.entry_name,
                dup.runtime_or_editor,
                dup.config_path.display(),
                dup.detail
            );
        }
    }

    let reports = probe_configured_runtimes(&config).await;
    let any_enabled_available = print_runtime_reports(&reports);
    println!(
        "[info] prerequisites: ACP Registry installs 'kat0-nex0' only — external runtimes ('codex', 'agy') must be installed and authenticated separately via their official CLIs ('codex login', 'agy login')."
    );
    for report in &reports {
        if report.enabled && !report.available {
            println!(
                "       [hint] install '{}' on PATH and run '{} login' to enable the '{}' runtime",
                report.command, report.command, report.name
            );
        }
    }

    Ok(health.fts5_ready && health.permissions_restricted && any_enabled_available)
}

async fn run(cli: Cli) -> Result<ExitCode, CoreError> {
    let paths = resolve_paths(&cli)?;
    match cli.command {
        Commands::Doctor => {
            let healthy = run_doctor(&paths, cli.trace_wire).await?;
            if healthy {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }
        Commands::Acp {
            debug_log,
            debug_log_dir,
        } => {
            let (config, _) = load_config(&paths.config_path)?;
            let creds = EnvCredentialProvider;
            let (redactor, mut tracer) =
                build_redactor_and_tracer(&config, cli.trace_wire, &creds)?;
            if debug_log {
                let target_dir = debug_log_dir.unwrap_or_else(|| paths.traces_dir.clone());
                let sink = TwoHopDebugLog::open(target_dir, redactor.clone())?;
                tracer = tracer.with_sink(Arc::new(sink));
            }
            let store = AsyncSqliteStore::open(&paths.db_path).await?;
            let registry =
                AgentRegistry::from_config(&config, tracer.clone(), Some(store.clone()))?;
            let server = AcpServer::with_mcp_paths(
                config,
                store,
                registry,
                redactor,
                tracer,
                Some(paths.config_path),
                Some(paths.db_path),
            );
            server.serve_stdio().await?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Mcp { action } => {
            let (config, _) = load_config(&paths.config_path)?;
            match action {
                McpAction::List => {
                    let cred_resolver = BrokerCredentialResolver::default();
                    println!(
                        "mode={}\tenabled={}\tdiscovery={}",
                        config.mcp.access_mode.as_str(),
                        config.mcp.enabled,
                        config.mcp.tool_discovery
                    );
                    if config.mcp.servers.is_empty() {
                        println!("No local MCP servers configured.");
                    } else {
                        for (name, server) in &config.mcp.servers {
                            let target = server
                                .url
                                .as_deref()
                                .or(server.command.as_deref())
                                .unwrap_or("-");
                            println!(
                                "{name}\trole={}\ttransport={}\tenabled={}\t{target}\tcreds={}",
                                server.role.as_str(),
                                server.transport,
                                server.enabled,
                                cred_resolver.describe_sources(server)
                            );
                        }
                    }
                }
                McpAction::Grants { workspace } => {
                    let store = AsyncSqliteStore::open(&paths.db_path).await?;
                    let root = canonicalize_workspace(&workspace)?;
                    let grants = store.list_mcp_tool_grants(root.clone()).await?;
                    if grants.is_empty() {
                        println!("No MCP tool grants stored for {}.", root.as_str());
                    } else {
                        for grant in grants {
                            println!(
                                "{}\t{}\t{}",
                                grant.tool_name,
                                grant.decision.as_str(),
                                grant.workspace_root.as_str()
                            );
                        }
                    }
                }
                McpAction::Revoke {
                    workspace,
                    tool,
                    all,
                } => {
                    let store = AsyncSqliteStore::open(&paths.db_path).await?;
                    let root = canonicalize_workspace(&workspace)?;
                    if all {
                        let count = store
                            .revoke_all_mcp_tool_grants(root.clone(), now_epoch_ms())
                            .await?;
                        println!("Revoked {count} MCP tool grant(s) for {}.", root.as_str());
                    } else if let Some(tool_name) = tool {
                        let removed = store
                            .revoke_mcp_tool_grant(root.clone(), tool_name.clone(), now_epoch_ms())
                            .await?;
                        if removed {
                            println!(
                                "Revoked MCP tool grant '{tool_name}' for {}.",
                                root.as_str()
                            );
                        } else {
                            println!(
                                "No MCP tool grant '{tool_name}' found for {}.",
                                root.as_str()
                            );
                        }
                    } else {
                        return Err(CoreError::InvalidConfig(
                            "specify either --tool <name> or --all".to_owned(),
                        ));
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::McpBridge => {
            let (config, _) = load_config(&paths.config_path)?;
            let store = AsyncSqliteStore::open(&paths.db_path).await?;
            let cred_resolver = BrokerCredentialResolver::default();
            let redactor = SharedRedactor::default();

            let mut clients = Vec::new();
            for (name, server_cfg) in &config.mcp.servers {
                if !server_cfg.enabled {
                    continue;
                }
                let client = build_local_upstream_client(
                    name,
                    server_cfg,
                    config.limits.max_message_bytes,
                    &cred_resolver,
                    &redactor,
                )
                .await?;
                clients.push(client);
            }

            let registry = ToolRegistry::new(clients);
            if config.mcp.auto_discover {
                let _ = registry.refresh().await;
            }

            let service = McpBrokerService::new(
                registry.clone(),
                McpBrokerServiceConfig {
                    discovery_mode: McpDiscoveryMode::from_config_str(&config.mcp.tool_discovery),
                    permissions: config.permissions.mcp.clone(),
                    limits: config.limits,
                },
                redactor,
                Some(store),
                None,
                Arc::new(DenyOnAskPrompter),
                Arc::new(NoopToolEventRecorder),
            );
            let res = serve_stdio_bridge(service).await;
            registry.shutdown_all().await;
            res?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Agents { action } => {
            let (config, _) = load_config(&paths.config_path)?;
            match action {
                AgentsAction::List => {
                    for (name, cfg) in &config.agents {
                        println!(
                            "{name}\t{:?}\tenabled={}\t{} {}",
                            cfg.runtime_type,
                            cfg.enabled,
                            cfg.command,
                            cfg.args.join(" ")
                        );
                    }
                }
                AgentsAction::Discover | AgentsAction::Status => {
                    let reports = probe_configured_runtimes(&config).await;
                    for report in reports {
                        let state = if !report.enabled {
                            "disabled"
                        } else if report.available {
                            "available"
                        } else {
                            "unavailable"
                        };
                        println!(
                            "{}\t{}\t{}\t{}",
                            report.name,
                            state,
                            report.command,
                            report
                                .version
                                .or(report.detail)
                                .unwrap_or_else(|| "-".to_owned())
                        );
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Models {
            action: ModelsAction::List { refresh },
        } => {
            let (config, _) = load_config(&paths.config_path)?;
            let creds = EnvCredentialProvider;
            let (_redactor, tracer) = build_redactor_and_tracer(&config, cli.trace_wire, &creds)?;
            let store = AsyncSqliteStore::open(&paths.db_path).await?;
            let registry = AgentRegistry::from_config(&config, tracer, Some(store))?;
            let catalog = registry.discover_all(refresh).await;
            print_unified_catalog(&catalog.runtimes, &catalog.failures);
            registry.shutdown_all().await;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Session { action } => {
            let store = AsyncSqliteStore::open(&paths.db_path).await?;
            match action {
                SessionAction::List => {
                    let sessions = store.list_sessions().await?;
                    if sessions.is_empty() {
                        println!("No logical sessions stored yet.");
                    } else {
                        for id in sessions {
                            println!("{id}");
                        }
                    }
                }
                SessionAction::Show { session_id, limit } => {
                    let id = SessionId::new(&session_id)?;
                    let report = format_session_show(&store, &id, limit).await?;
                    print!("{report}");
                }
                SessionAction::Trace {
                    session_id,
                    limit,
                    traces_dir,
                } => {
                    let id = SessionId::new(&session_id)?;
                    let dir = traces_dir.unwrap_or_else(|| paths.traces_dir.clone());
                    let records = read_session_trace_records(&dir, id.as_str(), limit)?;
                    print!("{}", format_session_trace(&id, &dir, &records));
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Context { action } => {
            match action {
                ContextAction::Bench { iterations, json } => {
                    let report =
                        tokio::task::spawn_blocking(move || run_context_benchmark(iterations))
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
                    let report = tokio::task::spawn_blocking(|| {
                        with_in_memory_store(run_retrieval_benchmark)
                    })
                    .await
                    .map_err(|err| {
                        CoreError::Storage(format!("retrieval benchmark worker failed: {err}"))
                    })??;
                    if json {
                        let rendered = serde_json::to_string_pretty(&report).map_err(|err| {
                            CoreError::Storage(format!(
                                "failed to serialize retrieval benchmark: {err}"
                            ))
                        })?;
                        println!("{rendered}");
                    } else {
                        print!("{}", format_retrieval_benchmark(&report));
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Workspace { action } => {
            let store = AsyncSqliteStore::open(&paths.db_path).await?;
            match action {
                WorkspaceAction::List => {
                    let records = store.list_workspace_trusts().await?;
                    if records.is_empty() {
                        println!("No trusted workspaces registered.");
                    } else {
                        for record in records {
                            println!(
                                "{}\t{}",
                                record.scope.as_str(),
                                record.workspace_root.as_str()
                            );
                        }
                    }
                }
                WorkspaceAction::Trust { path } => {
                    let root = canonicalize_workspace(&path)?;
                    store
                        .set_workspace_trust(root.clone(), TrustScope::Persistent, now_epoch_ms())
                        .await?;
                    println!("Trusted workspace (persistent): {}", root.as_str());
                }
                WorkspaceAction::Revoke { path } => {
                    let root = canonicalize_workspace(&path)?;
                    let revoked = store
                        .revoke_workspace_trust(root.clone(), now_epoch_ms())
                        .await?;
                    if revoked {
                        println!("Revoked workspace trust: {}", root.as_str());
                    } else {
                        println!("Workspace was not trusted: {}", root.as_str());
                    }
                }
                WorkspaceAction::Audit { workspace, limit } => {
                    let filter_root = match workspace {
                        Some(path) => Some(canonicalize_workspace(&path)?),
                        None => None,
                    };
                    let report = format_workspace_audit(&store, filter_root, limit).await?;
                    print!("{report}");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match run(cli).await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use secrecy::SecretString;
    use tempfile::TempDir;

    use super::*;

    struct StaticCredentialProvider {
        expected_key: &'static str,
        secret: &'static str,
    }

    impl CredentialProvider for StaticCredentialProvider {
        fn resolve(&self, key: &str) -> Result<SecretString, CoreError> {
            if key == self.expected_key {
                Ok(SecretString::from(self.secret))
            } else {
                Err(CoreError::Credential("missing".to_owned()))
            }
        }

        fn is_available(&self, key: &str) -> bool {
            key == self.expected_key
        }
    }

    #[test]
    fn canonicalize_workspace_accepts_existing_dir_and_rejects_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let root = canonicalize_workspace(dir.path())?;
        assert!(root.as_str().starts_with('/'));

        let file = dir.path().join("sample.txt");
        std::fs::write(&file, b"hello")?;
        assert!(canonicalize_workspace(&file).is_err());
        Ok(())
    }

    #[test]
    fn wire_tracer_redacts_configured_mcp_secret() -> Result<(), Box<dyn std::error::Error>> {
        use std::collections::BTreeMap;

        use kat0_nex0_core::config::{McpServerConfig, McpServerRole};
        use kat0_nex0_core::redaction::WireDirection;

        let mut cfg = Nex0Config::default();
        cfg.mcp.servers.insert(
            "mcphub".to_owned(),
            McpServerConfig {
                enabled: true,
                role: McpServerRole::Broker,
                transport: "streamable-http".to_owned(),
                url: Some("http://127.0.0.1:3000/mcp".to_owned()),
                command: None,
                args: Vec::new(),
                env: BTreeMap::new(),
                token_env: Some("MCPHUB_TOKEN".to_owned()),
                token_file: None,
                keyring_service: None,
                keyring_account: None,
                token_command: None,
            },
        );
        let creds = StaticCredentialProvider {
            expected_key: "MCPHUB_TOKEN",
            secret: "tok_live_mcphub_secret_999",
        };
        let (_redactor, tracer) = build_redactor_and_tracer(&cfg, true, &creds)?;
        let line = tracer
            .format_frame(
                "mcp",
                WireDirection::Inbound,
                "Bearer tok_live_mcphub_secret_999",
            )
            .ok_or("expected formatted wire trace")?;
        assert!(!line.contains("tok_live_mcphub_secret_999"));
        assert!(line.contains("[REDACTED]"));
        Ok(())
    }

    #[test]
    fn describe_server_credentials_lists_gui_sources_without_leaking_values() {
        use std::collections::BTreeMap;

        use kat0_nex0_core::config::{McpServerConfig, McpServerRole};

        let server = McpServerConfig {
            enabled: true,
            role: McpServerRole::Broker,
            transport: "streamable-http".to_owned(),
            url: Some("http://127.0.0.1:3000/mcp".to_owned()),
            command: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            token_env: Some("MCPHUB_TOKEN".to_owned()),
            token_file: None,
            keyring_service: Some("kat0-nex0".to_owned()),
            keyring_account: Some("mcphub".to_owned()),
            token_command: Some(vec!["pass".to_owned(), "show".to_owned()]),
        };
        let resolver = BrokerCredentialResolver::default();
        let summary = resolver.describe_sources(&server);
        assert!(summary.contains("env:MCPHUB_TOKEN="));
        assert!(summary.contains("keyring:kat0-nex0/mcphub=configured"));
        assert!(summary.contains("token_command:pass=configured"));
    }

    #[tokio::test]
    async fn format_session_show_renders_runtimes_checkpoints_tasks_and_events()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::runtime::NativeSessionHandle;
        use kat0_nex0_core::session::{
            Checkpoint, Criticality, EventKind, RuntimeId, TaskItem, TaskStatus, TurnId,
            WorkspaceSnapshot,
        };
        use kat0_nex0_core::traits::NewSessionEvent;

        let store = AsyncSqliteStore::open_in_memory().await?;
        let sid = SessionId::new("sess-show-1")?;
        let codex = RuntimeId::new("codex")?;
        let ws = CanonicalWorkspaceRoot::new("/workspace/demo")?;
        store
            .ensure_session(sid.clone(), Some(ws), 1_700_000_000_000)
            .await?;
        store
            .upsert_runtime_session(
                sid.clone(),
                NativeSessionHandle {
                    runtime_id: codex.clone(),
                    native_session_id: "thread-42".to_owned(),
                },
                "active",
                1_700_000_000_010,
            )
            .await?;
        let ev = store
            .append_event(NewSessionEvent {
                session_id: sid.clone(),
                turn_id: TurnId::new("turn-1")?,
                runtime_id: codex.clone(),
                model_id: None,
                kind: EventKind::UserPrompt,
                criticality: Criticality::Critical,
                content: "Implement session show".to_owned(),
                created_at_ms: 1_700_000_000_020,
            })
            .await?;
        store
            .set_checkpoint(Checkpoint {
                session_id: sid.clone(),
                runtime_id: codex,
                last_confirmed_event_id: ev.event_id,
                updated_at_ms: 1_700_000_000_030,
            })
            .await?;
        store
            .upsert_task(TaskItem {
                task_id: "t-1".to_owned(),
                session_id: sid.clone(),
                title: "Verify handoff".to_owned(),
                status: TaskStatus::InProgress,
                updated_at_ms: 1_700_000_000_040,
            })
            .await?;
        store
            .record_workspace_snapshot(WorkspaceSnapshot::new(
                sid.clone(),
                TurnId::new("turn-1")?,
                Some("deadbee".to_owned()),
                " M src/main.rs".to_owned(),
                " 1 file changed".to_owned(),
                1_700_000_000_050,
            ))
            .await?;

        let rendered = format_session_show(&store, &sid, 10).await?;
        assert!(rendered.contains("Session: sess-show-1"));
        assert!(rendered.contains("Workspace: /workspace/demo"));
        assert!(rendered.contains("codex -> thread-42 [active]"));
        assert!(rendered.contains("codex -> event #1"));
        assert!(rendered.contains("[in_progress] t-1: Verify handoff"));
        assert!(rendered.contains("HEAD: deadbee"));
        assert!(rendered.contains("Implement session show"));
        Ok(())
    }

    #[tokio::test]
    async fn format_workspace_audit_renders_isolated_permission_entries()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let ws = CanonicalWorkspaceRoot::new("/workspace/audit-demo")?;
        store
            .set_workspace_trust(ws.clone(), TrustScope::Persistent, 1_700_000_000_000)
            .await?;
        store
            .revoke_workspace_trust(ws.clone(), 1_700_000_000_100)
            .await?;

        let rendered = format_workspace_audit(&store, Some(ws), 10).await?;
        assert!(rendered.contains("revoke"));
        assert!(rendered.contains("grant"));
        assert!(rendered.contains("/workspace/audit-demo"));
        Ok(())
    }

    #[tokio::test]
    async fn format_session_show_renders_token_metrics_and_context_benchmark_table()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::session::{
            Criticality, EventKind, RuntimeId, TokenMetricRecord, TokenSavingsBreakdown, TurnId,
        };
        use kat0_nex0_core::traits::NewSessionEvent;

        let store = AsyncSqliteStore::open_in_memory().await?;
        let sid = SessionId::new("sess-metrics-cli")?;
        store
            .ensure_session(sid.clone(), None, 1_700_000_000_000)
            .await?;
        let agy = RuntimeId::new("antigravity")?;
        store
            .append_event(NewSessionEvent {
                session_id: sid.clone(),
                turn_id: TurnId::new("turn-2")?,
                runtime_id: agy.clone(),
                model_id: Some("gemini-4-neon".to_owned()),
                kind: EventKind::AssistantMessage,
                criticality: Criticality::Compressible,
                content: "Answered by Gemini 4 Neon".to_owned(),
                created_at_ms: 1_700_000_000_080,
            })
            .await?;
        store
            .record_token_metric(TokenMetricRecord {
                metric_id: None,
                session_id: sid.clone(),
                runtime_id: agy,
                model_id: Some("gemini-4-neon".to_owned()),
                turn_id: TurnId::new("turn-2")?,
                estimated_original_bytes: 2_000,
                estimated_final_bytes: 900,
                estimated_original_tokens: 500,
                estimated_final_tokens: 220,
                savings: TokenSavingsBreakdown {
                    baseline_full_history_tokens: 1_000,
                    checkpoint_saved_tokens: 500,
                    dedup_saved_tokens: 80,
                    fts5_and_ref_saved_tokens: 0,
                    mcp_progressive_saved_tokens: 120,
                    compression_saved_tokens: 80,
                },
                real_input_tokens: Some(310),
                real_output_tokens: Some(64),
                compression_ms: 2,
                peak_rss_kb: Some(40_960),
                used_fallback: false,
                compressor_backend: "llmlingua-2-local".to_owned(),
                recorded_at_ms: 1_700_000_000_100,
            })
            .await?;

        let rendered = format_session_show(&store, &sid, 10).await?;
        assert!(rendered.contains("Token metrics (estimated handoff vs real runtime usage):"));
        assert!(rendered.contains("turn-2 @ antigravity/gemini-4-neon:"));
        assert!(rendered.contains("[assistant_message|compressible] @ antigravity/gemini-4-neon:"));
        assert!(rendered.contains("est_handoff=500->220 tok"));
        assert!(rendered.contains("real_runtime=[in=310, out=64]"));
        assert!(rendered.contains("backend=llmlingua-2-local"));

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

    #[test]
    fn resolve_paths_defaults_to_kat0_nex0_config_and_db() -> Result<(), Box<dyn std::error::Error>>
    {
        let cli = Cli {
            config: None,
            db: None,
            trace_wire: false,
            command: Commands::Doctor,
        };
        let paths = resolve_paths(&cli)?;
        assert!(paths.config_path.ends_with("kat0-nex0/kat0-nex0.toml"));
        assert!(paths.db_path.ends_with("kat0-nex0/kat0-nex0.db"));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn stage1_load_config_rejects_world_writable_config_with_token_command()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new()?;
        let cfg_path = dir.path().join("kat0-nex0.toml");
        std::fs::write(
            &cfg_path,
            r#"
schema_version = 2
[mcp.servers.hub]
transport = "streamable-http"
url = "http://127.0.0.1:3000/mcp"
token_command = ["pass", "show", "hub/token"]
"#,
        )?;
        std::fs::set_permissions(&cfg_path, std::fs::Permissions::from_mode(0o666))?;
        assert!(
            load_config(&cfg_path).is_err(),
            "group/world-writable config with token_command must be rejected"
        );

        std::fs::set_permissions(&cfg_path, std::fs::Permissions::from_mode(0o600))?;
        let (cfg, existed) = load_config(&cfg_path)?;
        assert!(existed);
        assert!(cfg.has_any_token_command());
        Ok(())
    }
}
