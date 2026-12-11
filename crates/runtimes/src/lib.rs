// SPDX-License-Identifier: AGPL-3.0-only

//! Native Runtime Manager (Layer 2).
//!
//! Invokes official installed runtime binaries (`codex`, `agy`, future `opencode`)
//! directly via `tokio::process::Command` with separated arguments (never a shell)
//! and Unix process-group isolation with graceful `SIGTERM -> grace -> SIGKILL`
//! cleanup without `unsafe`.

#![forbid(unsafe_code)]

mod adapters;
pub mod jsonrpc;
mod registry;
mod sandbox;
mod supervisor;
mod workspace;

pub use registry::{AgentRegistry, DiscoveryFailure, RuntimeCatalogEntry, UnifiedCatalog};
pub use sandbox::{DEFAULT_COMMAND_TIMEOUT, WorkspaceSandbox};
pub use workspace::{capture_workspace_snapshot, resolve_linked_git_worktree};

use std::process::Stdio;
use std::time::Duration;

use kat0_nex0_core::config::{AgentConfig, Nex0Config, RuntimeType};
use tokio::task::JoinSet;

use crate::supervisor::{
    ChildEnvPolicy, DEFAULT_SHUTDOWN_GRACE, ManagedProcess, ProcessRunError, ProcessSpawnSpec,
};

pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// Result of probing a configured native runtime executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeProbeReport {
    /// Configured logical agent name (for example `codex`, `antigravity`).
    pub name: String,
    /// Protocol adapter type.
    pub runtime_type: RuntimeType,
    /// Configured command or path.
    pub command: String,
    /// Configured startup arguments.
    pub args: Vec<String>,
    /// Whether this runtime is enabled in `kat0-nex0.toml`.
    pub enabled: bool,
    /// Whether the binary executed `--version` cleanly within timeout.
    pub available: bool,
    /// First line of reported version output, when available.
    pub version: Option<String>,
    /// Diagnostic detail when unavailable.
    pub detail: Option<String>,
}

/// Probes a single configured runtime binary using `--version` without a shell.
pub(crate) async fn probe_runtime_with_timeout(
    name: String,
    cfg: AgentConfig,
    blocked_env_vars: Vec<String>,
    timeout: Duration,
    grace: Duration,
) -> RuntimeProbeReport {
    if !cfg.enabled {
        return RuntimeProbeReport {
            name,
            runtime_type: cfg.runtime_type,
            command: cfg.command,
            args: cfg.args,
            enabled: false,
            available: false,
            version: None,
            detail: Some("disabled in configuration".to_owned()),
        };
    }

    let version_arg = vec!["--version".to_owned()];
    let process = match ManagedProcess::spawn_with_policy(ProcessSpawnSpec {
        program: &cfg.command,
        args: &version_arg,
        current_dir: None,
        env_policy: ChildEnvPolicy::InheritExcluding(&blocked_env_vars),
        extra_env: &[],
        stdin: Stdio::null(),
        stdout: Stdio::piped(),
        stderr: Stdio::piped(),
    })
    .await
    {
        Ok(proc_handle) => proc_handle,
        Err(err) => {
            return RuntimeProbeReport {
                name,
                runtime_type: cfg.runtime_type,
                command: cfg.command,
                args: cfg.args,
                enabled: true,
                available: false,
                version: None,
                detail: Some(format!("failed to spawn '{}': {err}", err.kind())),
            };
        }
    };

    match process
        .wait_with_output_timeout(timeout, grace, PROBE_MAX_OUTPUT_BYTES)
        .await
    {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let first_line = stdout
                .lines()
                .chain(stderr.lines())
                .map(str::trim)
                .find(|line| !line.is_empty())
                .map(str::to_owned);

            if output.status.success() {
                RuntimeProbeReport {
                    name,
                    runtime_type: cfg.runtime_type,
                    command: cfg.command,
                    args: cfg.args,
                    enabled: true,
                    available: true,
                    version: first_line,
                    detail: None,
                }
            } else {
                RuntimeProbeReport {
                    name,
                    runtime_type: cfg.runtime_type,
                    command: cfg.command,
                    args: cfg.args,
                    enabled: true,
                    available: false,
                    version: first_line,
                    detail: Some(format!("exited with status {}", output.status)),
                }
            }
        }
        Err(ProcessRunError::Io(err)) => RuntimeProbeReport {
            name,
            runtime_type: cfg.runtime_type,
            command: cfg.command,
            args: cfg.args,
            enabled: true,
            available: false,
            version: None,
            detail: Some(format!("I/O error waiting for binary: {err}")),
        },
        Err(ProcessRunError::TimedOut { shutdown }) => RuntimeProbeReport {
            name,
            runtime_type: cfg.runtime_type,
            command: cfg.command,
            args: cfg.args,
            enabled: true,
            available: false,
            version: None,
            detail: Some(format!(
                "timed out after {}ms (cleanup: {shutdown:?})",
                timeout.as_millis()
            )),
        },
    }
}

/// Probes all configured runtimes in parallel and returns reports sorted by name.
pub async fn probe_configured_runtimes(config: &Nex0Config) -> Vec<RuntimeProbeReport> {
    let blocked_env_vars = config.configured_secret_env_vars();
    let mut set = JoinSet::new();
    for (name, cfg) in &config.agents {
        set.spawn(probe_runtime_with_timeout(
            name.clone(),
            cfg.clone(),
            blocked_env_vars.clone(),
            PROBE_TIMEOUT,
            DEFAULT_SHUTDOWN_GRACE,
        ));
    }

    let mut reports = Vec::with_capacity(config.agents.len());
    while let Some(joined) = set.join_next().await {
        if let Ok(report) = joined {
            reports.push(report);
        }
    }
    reports.sort_by(|a, b| a.name.cmp(&b.name));
    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn missing_binary_reports_unavailable_cleanly() {
        let cfg = AgentConfig {
            enabled: true,
            runtime_type: RuntimeType::Acp,
            command: "kat0-nex0-nonexistent-binary-test".to_owned(),
            args: vec!["acp".to_owned()],
            discover_models: true,
        };
        let report = probe_runtime_with_timeout(
            "missing".to_owned(),
            cfg,
            Vec::new(),
            PROBE_TIMEOUT,
            DEFAULT_SHUTDOWN_GRACE,
        )
        .await;
        assert!(!report.available);
        assert!(report.detail.is_some());
    }

    #[tokio::test]
    async fn disabled_runtime_skips_execution() {
        let cfg = AgentConfig {
            enabled: false,
            runtime_type: RuntimeType::Acp,
            command: "opencode".to_owned(),
            args: vec!["acp".to_owned()],
            discover_models: true,
        };
        let report = probe_runtime_with_timeout(
            "opencode".to_owned(),
            cfg,
            Vec::new(),
            PROBE_TIMEOUT,
            DEFAULT_SHUTDOWN_GRACE,
        )
        .await;
        assert!(!report.enabled);
        assert!(!report.available);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn graceful_shutdown_terminates_process_on_sigterm()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::supervisor::{ShutdownStage, process_group_alive};

        let args = vec!["-c".to_owned(), "sleep 30".to_owned()];
        let mut proc_handle =
            ManagedProcess::spawn("sh", &args, Stdio::null(), Stdio::null(), Stdio::null()).await?;
        let pgid = proc_handle.pgid().ok_or("expected child pgid")?;

        let stage = proc_handle
            .shutdown_gracefully(Duration::from_secs(2))
            .await;
        assert_eq!(stage, ShutdownStage::TerminatedGracefully);
        assert!(!process_group_alive(pgid));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn graceful_shutdown_escalates_to_sigkill_and_leaves_no_orphans()
    -> Result<(), Box<dyn std::error::Error>> {
        use tokio::io::AsyncReadExt;

        use crate::supervisor::ShutdownStage;

        // Ignore SIGTERM and spawn a background grandchild inheriting stdout inside the same
        // process group. If the grandchild survived SIGKILL, it would keep stdout open.
        let args = vec![
            "-c".to_owned(),
            "trap '' TERM; sleep 30 & echo ready; wait".to_owned(),
        ];
        let mut proc_handle =
            ManagedProcess::spawn("sh", &args, Stdio::null(), Stdio::piped(), Stdio::null())
                .await?;
        let mut stdout = proc_handle.take_stdout().ok_or("expected piped stdout")?;

        // Wait until the shell prints "ready", proving the trap is installed and grandchild spawned.
        let mut ready_buf = [0_u8; 6];
        stdout.read_exact(&mut ready_buf).await?;
        assert_eq!(&ready_buf, b"ready\n");

        let stage = proc_handle
            .shutdown_gracefully(Duration::from_millis(120))
            .await;
        assert_eq!(stage, ShutdownStage::ForceKilled);

        // Once both leader and grandchild are killed by the kernel, all inherited write ends of
        // stdout close immediately and EOF arrives without waiting for sleep 30.
        let mut tail = Vec::new();
        let eof_read =
            tokio::time::timeout(Duration::from_secs(1), stdout.read_to_end(&mut tail)).await?;
        assert_eq!(eof_read?, 0);
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timed_out_managed_process_terminates_cleanly() -> Result<(), Box<dyn std::error::Error>>
    {
        let args = vec!["10".to_owned()];
        let handle = ManagedProcess::spawn(
            "sleep",
            &args,
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await?;
        let res = handle
            .wait_with_output_timeout(
                Duration::from_millis(60),
                Duration::from_millis(200),
                PROBE_MAX_OUTPUT_BYTES,
            )
            .await;
        assert!(matches!(res, Err(ProcessRunError::TimedOut { .. })));
        Ok(())
    }

    #[tokio::test]
    async fn read_bounded_line_enforces_frame_limit_and_handles_eof()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::config::PayloadLimits;
        use kat0_nex0_core::error::CoreError;
        use tokio::io::BufReader;

        let limits = PayloadLimits {
            max_message_bytes: 16,
            max_tool_output_bytes: 128,
            max_trace_line_bytes: 64,
            ..PayloadLimits::default()
        };
        let input = b"short-line\r\nthis-line-exceeds-sixteen-bytes\nok\n";
        let mut reader = BufReader::new(&input[..]);

        assert_eq!(
            crate::jsonrpc::read_bounded_line(&mut reader, limits).await?,
            Some("short-line".to_owned())
        );
        assert!(matches!(
            crate::jsonrpc::read_bounded_line(&mut reader, limits).await,
            Err(CoreError::BudgetExceeded { .. })
        ));
        assert_eq!(
            crate::jsonrpc::read_bounded_line(&mut reader, limits).await?,
            Some("ok".to_owned())
        );
        assert_eq!(
            crate::jsonrpc::read_bounded_line(&mut reader, limits).await?,
            None
        );
        Ok(())
    }

    #[tokio::test]
    async fn registry_discovers_in_parallel_caches_by_version_and_degrades_on_failure()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use kat0_nex0_core::error::CoreError;
        use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
        use kat0_nex0_core::runtime::CachedCatalogRecord;
        use kat0_nex0_core::runtime::{
            BoxFuture, ModelDescriptor, NativeSessionHandle, PromptInput, RuntimeAdapter,
            RuntimeCapabilities, RuntimeCatalog, TurnEventSink, TurnOutcome,
        };
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnState};
        use kat0_nex0_core::traits::CatalogCache;
        use std::collections::HashMap;
        use tokio::sync::Mutex;

        #[derive(Default)]
        struct InMemoryCatalogCache {
            entries: Mutex<HashMap<RuntimeId, CachedCatalogRecord>>,
        }

        impl CatalogCache for InMemoryCatalogCache {
            fn get_cached_catalog(
                &self,
                runtime_id: RuntimeId,
            ) -> BoxFuture<'_, Result<Option<CachedCatalogRecord>, CoreError>> {
                Box::pin(async move { Ok(self.entries.lock().await.get(&runtime_id).cloned()) })
            }

            fn put_cached_catalog(
                &self,
                record: CachedCatalogRecord,
            ) -> BoxFuture<'_, Result<(), CoreError>> {
                Box::pin(async move {
                    self.entries
                        .lock()
                        .await
                        .insert(record.runtime_id.clone(), record);
                    Ok(())
                })
            }
        }

        struct StubAdapter {
            id: RuntimeId,
            version: Mutex<String>,
            fail_discovery: bool,
            discover_calls: AtomicUsize,
            shutdown_calls: AtomicUsize,
        }

        impl RuntimeAdapter for StubAdapter {
            fn runtime_id(&self) -> &RuntimeId {
                &self.id
            }

            fn binary_version(&self) -> BoxFuture<'_, Result<String, CoreError>> {
                Box::pin(async move { Ok(self.version.lock().await.clone()) })
            }

            fn discover_models(&self) -> BoxFuture<'_, Result<RuntimeCatalog, CoreError>> {
                Box::pin(async move {
                    self.discover_calls.fetch_add(1, Ordering::SeqCst);
                    if self.fail_discovery {
                        return Err(CoreError::Runtime("simulated offline runtime".to_owned()));
                    }
                    let ver = self.version.lock().await.clone();
                    Ok(RuntimeCatalog {
                        runtime_id: self.id.clone(),
                        binary_version: ver,
                        capabilities: RuntimeCapabilities::default(),
                        models: vec![ModelDescriptor {
                            runtime_id: self.id.clone(),
                            provider: "OpenAI".to_owned(),
                            model_id: "gpt-mock".to_owned(),
                            display_name: "GPT Mock".to_owned(),
                            reasoning_options: vec![],
                            default_reasoning: None,
                            context_window_tokens: None,
                        }],
                        modes: Vec::new(),
                        default_mode: None,
                        discovered_at_ms: 1_700_000_000_000,
                    })
                })
            }

            fn start_session(
                &self,
                _logical_session_id: &SessionId,
                _cwd: &CanonicalWorkspaceRoot,
                _model_id: &str,
                _reasoning_effort: Option<&str>,
                _mcp_servers: &[kat0_nex0_core::mcp::McpServerInjection],
                _sandbox: &kat0_nex0_core::permissions::NativeSandboxPolicy,
            ) -> BoxFuture<'_, Result<NativeSessionHandle, CoreError>> {
                Box::pin(async move {
                    Ok(NativeSessionHandle {
                        runtime_id: self.id.clone(),
                        native_session_id: "mock-sess".to_owned(),
                    })
                })
            }

            fn run_turn(
                &self,
                _input: PromptInput,
                _sink: TurnEventSink,
            ) -> BoxFuture<'_, Result<TurnOutcome, CoreError>> {
                Box::pin(async move {
                    Ok(TurnOutcome {
                        state: TurnState::Completed,
                        final_text: "ok".to_owned(),
                        real_input_tokens: None,
                        real_output_tokens: None,
                        confirmed_model_id: None,
                    })
                })
            }

            fn cancel_turn(
                &self,
                _native_session: &NativeSessionHandle,
            ) -> BoxFuture<'_, Result<(), CoreError>> {
                Box::pin(async move { Ok(()) })
            }

            fn shutdown(&self) -> BoxFuture<'_, Result<(), CoreError>> {
                Box::pin(async move {
                    self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
        }

        let healthy = Arc::new(StubAdapter {
            id: RuntimeId::new("codex")?,
            version: Mutex::new("1.0.0".to_owned()),
            fail_discovery: false,
            discover_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        });
        let broken = Arc::new(StubAdapter {
            id: RuntimeId::new("broken")?,
            version: Mutex::new("0.1.0".to_owned()),
            fail_discovery: true,
            discover_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        });

        let cache: Arc<dyn CatalogCache> = Arc::new(InMemoryCatalogCache::default());
        let registry = AgentRegistry::with_adapters(
            vec![
                Arc::clone(&healthy) as Arc<dyn RuntimeAdapter>,
                Arc::clone(&broken) as Arc<dyn RuntimeAdapter>,
            ],
            300,
            Some(cache),
        );

        let first = registry.discover_all(false).await;
        assert_eq!(first.runtimes.len(), 1);
        assert!(!first.runtimes[0].from_cache);
        assert_eq!(first.failures.len(), 1);
        assert_eq!(healthy.discover_calls.load(Ordering::SeqCst), 1);

        let second = registry.discover_all(false).await;
        assert_eq!(second.runtimes.len(), 1);
        assert!(second.runtimes[0].from_cache);
        assert_eq!(healthy.discover_calls.load(Ordering::SeqCst), 1);

        *healthy.version.lock().await = "1.0.1".to_owned();
        let third = registry.discover_all(false).await;
        assert!(!third.runtimes[0].from_cache);
        assert_eq!(healthy.discover_calls.load(Ordering::SeqCst), 2);

        let fourth = registry.discover_all(true).await;
        assert!(!fourth.runtimes[0].from_cache);
        assert_eq!(healthy.discover_calls.load(Ordering::SeqCst), 3);

        registry.shutdown_all().await;
        assert_eq!(healthy.shutdown_calls.load(Ordering::SeqCst), 1);
        assert_eq!(broken.shutdown_calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_and_antigravity_adapters_execute_real_stdio_mock_scripts()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::PayloadLimits;
        use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter, TurnEvent};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let write_executable_script =
            |path: &std::path::Path, body: &str| -> Result<(), Box<dyn std::error::Error>> {
                std::fs::write(path, body)?;
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
                // Guard against Linux ETXTBSY when a concurrent test thread forks during write.
                for _ in 0..10 {
                    match std::process::Command::new(path).arg("--version").output() {
                        Ok(_) => return Ok(()),
                        Err(err) if err.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                            std::thread::sleep(Duration::from_millis(15));
                        }
                        Err(err) => return Err(Box::new(err)),
                    }
                }
                Ok(())
            };

        let dir = TempDir::new()?;
        let codex_script = dir.path().join("mock-codex.sh");
        write_executable_script(
            &codex_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.99.0"
  exit 0
fi
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"serverInfo":{"name":"mock-codex"}}}\n' "$id"
      ;;
    *'"method":"model/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"data":[{"id":"gpt-5.3-codex","displayName":"GPT-5.3 Codex","supportedReasoningEfforts":["low","high"],"defaultReasoningEffort":"high"}]}}\n' "$id"
      ;;
    *'"method":"collaborationMode/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      ;;
    *'"method":"thread/start"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"thread":{"id":"thread-mock-1"}}}\n' "$id"
      ;;
    *'"method":"turn/start"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"turn":{"id":"turn-mock-1"}}}\n' "$id"
      printf '{"jsonrpc":"2.0","method":"item/agentMessage/delta","params":{"delta":"Hello from Codex"}}\n'
      printf '{"jsonrpc":"2.0","method":"turn/completed","params":{"status":"completed","usage":{"inputTokens":42,"outputTokens":11}}}\n'
      ;;
  esac
done
"#,
        )?;

        let agy_script = dir.path().join("mock-agy.sh");
        write_executable_script(
            &agy_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "1.5.27"
  exit 0
fi
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"agy-sess-1","configOptions":[{"id":"model","name":"Model","category":"model","type":"select","currentValue":"gemini-3-pro","options":[{"value":"gemini-3-pro","name":"Gemini 3 Pro"},{"value":"claude-sonnet","name":"Claude Sonnet"}]},{"id":"thought_level","name":"Reasoning","category":"thought_level","type":"select","currentValue":"medium","options":[{"value":"low","name":"Low"},{"value":"medium","name":"Medium"}]}]}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[]}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"agy-sess-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Hello from Antigravity"}}}}\n'
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$id"
      ;;
  esac
done
"#,
        )?;

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;

        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: codex_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );

        let codex_cat = codex.discover_models().await?;
        assert_eq!(codex_cat.binary_version, "codex-cli 0.99.0");
        assert_eq!(codex_cat.models.len(), 1);
        assert_eq!(codex_cat.models[0].qualified_id(), "codex:gpt-5.3-codex");
        assert_eq!(codex_cat.models[0].reasoning_options.len(), 2);

        let sandbox_policy = kat0_nex0_core::permissions::NativeSandboxPolicy::from_config(
            &kat0_nex0_core::config::PermissionsConfig::default(),
            true,
        );
        let codex_sess = codex
            .start_session(
                &SessionId::new("s1")?,
                &cwd,
                "gpt-5.3-codex",
                Some("high"),
                &[],
                &sandbox_policy,
            )
            .await?;
        assert_eq!(codex_sess.native_session_id, "thread-mock-1");

        let mut codex_chunks = Vec::new();
        let codex_outcome = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s1")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: codex_sess,
                    model_id: "gpt-5.3-codex".to_owned(),
                    reasoning_effort: Some("high".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "ping".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(move |ev| {
                    if let TurnEvent::TextDelta(t) = ev {
                        codex_chunks.push(t);
                    }
                }),
            )
            .await?;
        assert_eq!(codex_outcome.state, TurnState::Completed);
        assert_eq!(codex_outcome.final_text, "Hello from Codex");
        assert_eq!(codex_outcome.real_input_tokens, Some(42));
        assert_eq!(codex_outcome.real_output_tokens, Some(11));
        codex.shutdown().await?;

        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: agy_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );

        let agy_cat = agy.discover_models().await?;
        assert_eq!(agy_cat.binary_version, "1.5.27");
        assert!(agy_cat.capabilities.load_session);
        assert_eq!(agy_cat.models.len(), 2);
        assert_eq!(agy_cat.models[0].provider, "Google");
        assert_eq!(agy_cat.models[1].provider, "Anthropic");
        assert_eq!(agy_cat.models[0].reasoning_options.len(), 2);

        let agy_sess = agy
            .start_session(
                &SessionId::new("s1")?,
                &cwd,
                "gemini-3-pro",
                Some("medium"),
                &[],
                &sandbox_policy,
            )
            .await?;
        assert_eq!(agy_sess.native_session_id, "agy-sess-1");

        let agy_outcome = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s1")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t2")?,
                    native_session: agy_sess,
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: Some("medium".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "ping".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(agy_outcome.state, TurnState::Completed);
        assert_eq!(agy_outcome.final_text, "Hello from Antigravity");
        agy.shutdown().await?;
        Ok(())
    }

    #[tokio::test]
    async fn capture_workspace_snapshot_detects_external_git_edits()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
        use kat0_nex0_core::session::{SessionId, TurnId};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;

        // Non-git workspace degrades cleanly without failing.
        let non_git =
            capture_workspace_snapshot(SessionId::new("s-drift")?, TurnId::new("t0")?, &cwd, 1000)
                .await;
        assert!(non_git.git_head.is_none());
        assert!(non_git.git_status_summary.contains("non-git"));

        // Initialize a real temporary git repo and verify drift detection on file edits.
        let git_init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(dir.path())
            .status()?;
        assert!(git_init.success());

        let snap1 =
            capture_workspace_snapshot(SessionId::new("s-drift")?, TurnId::new("t1")?, &cwd, 1001)
                .await;
        std::fs::write(dir.path().join("edited.rs"), b"fn main() {}\n")?;
        let snap2 =
            capture_workspace_snapshot(SessionId::new("s-drift")?, TurnId::new("t2")?, &cwd, 1002)
                .await;
        assert_ne!(snap1.content_hash, snap2.content_hash);
        assert!(snap2.git_status_summary.contains("edited.rs"));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_and_antigravity_inject_local_mcp_without_upstream_secret_leak()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::collections::BTreeMap;
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::PayloadLimits;
        use kat0_nex0_core::mcp::McpServerInjection;
        use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::RuntimeAdapter;
        use kat0_nex0_core::session::{RuntimeId, SessionId};
        use secrecy::SecretString;
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let codex_args_log = dir.path().join("codex-args.txt");
        let codex_env_log = dir.path().join("codex-env.txt");
        let agy_req_log = dir.path().join("agy-session-new.txt");

        let codex_script = dir.path().join("mock-codex-mcp.sh");
        let codex_body = format!(
            r#"#!/bin/sh
printf '%s\n' "$@" > "{}"
env > "{}"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"serverInfo":{{"name":"mock-codex"}}}}}}\n' "$id"
      ;;
    *'"method":"thread/start"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"thread":{{"id":"thread-mcp-1"}}}}}}\n' "$id"
      ;;
  esac
done
"#,
            codex_args_log.display(),
            codex_env_log.display(),
        );
        std::fs::write(&codex_script, codex_body)?;
        std::fs::set_permissions(&codex_script, std::fs::Permissions::from_mode(0o700))?;

        let agy_script = dir.path().join("mock-agy-mcp.sh");
        let agy_body = format!(
            r#"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{"loadSession":true,"mcpCapabilities":{{"http":true}}}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '%s\n' "$line" > "{}"
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"agy-mcp-1"}}}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"configOptions":[]}}}}\n' "$id"
      ;;
  esac
done
"#,
            agy_req_log.display(),
        );
        std::fs::write(&agy_script, agy_body)?;
        std::fs::set_permissions(&agy_script, std::fs::Permissions::from_mode(0o700))?;

        let injections = vec![
            McpServerInjection::LoopbackHttp {
                name: "kat0-nex0".to_owned(),
                url: "http://127.0.0.1:41234/mcp".to_owned(),
                ephemeral_session_token: Some(SecretString::from("ephemeral-tok-123".to_owned())),
            },
            McpServerInjection::Stdio {
                name: "local-rust-mcp".to_owned(),
                command: "/usr/local/bin/local-mcp".to_owned(),
                args: vec!["--stdio".to_owned()],
                env: BTreeMap::new(),
            },
        ];

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;

        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: codex_script.to_string_lossy().into_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );
        let sandbox_policy = kat0_nex0_core::permissions::NativeSandboxPolicy::from_config(
            &kat0_nex0_core::config::PermissionsConfig::default(),
            true,
        );
        let _ = codex
            .start_session(
                &SessionId::new("s-mcp")?,
                &cwd,
                "gpt-5.3-codex",
                None,
                &injections,
                &sandbox_policy,
            )
            .await?;
        codex.shutdown().await?;

        let recorded_codex_args = std::fs::read_to_string(&codex_args_log)?;
        let recorded_codex_env = std::fs::read_to_string(&codex_env_log)?;
        assert!(recorded_codex_args.contains("sandbox_mode=\"workspace-write\""));
        assert!(recorded_codex_args.contains("approval_policy=\"on-request\""));
        assert!(
            recorded_codex_args
                .contains("mcp_servers.kat0-nex0.url=\"http://127.0.0.1:41234/mcp\"")
        );
        assert!(recorded_codex_args.contains(
            "mcp_servers.kat0-nex0.bearer_token_env_var=\"KAT0_NEX0_MCP_SESSION_TOKEN\""
        ));
        assert!(
            recorded_codex_args
                .contains("mcp_servers.local-rust-mcp.command=\"/usr/local/bin/local-mcp\"")
        );
        assert!(recorded_codex_env.contains("KAT0_NEX0_MCP_SESSION_TOKEN=ephemeral-tok-123"));
        assert!(!recorded_codex_args.contains("ephemeral-tok-123"));

        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: agy_script.to_string_lossy().into_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );
        let _ = agy
            .start_session(
                &SessionId::new("s-mcp")?,
                &cwd,
                "gemini-3-pro",
                None,
                &injections,
                &sandbox_policy,
            )
            .await?;
        agy.shutdown().await?;

        let recorded_agy = std::fs::read_to_string(&agy_req_log)?;
        assert!(recorded_agy.contains("http://127.0.0.1:41234/mcp"));
        assert!(recorded_agy.contains("local-rust-mcp"));
        assert!(recorded_agy.contains("/usr/local/bin/local-mcp"));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bidirectional_proxy_approver_mediates_codex_and_antigravity_callbacks()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::Arc;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::error::CoreError;
        use kat0_nex0_core::permissions::{
            CanonicalWorkspaceRoot, NativeSandboxPolicy, OperationKind, PermissionDecision,
            TrustScope, WorkspacePolicyEvaluator,
        };
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{
            BoxFuture, MediatedCommandOutput, PromptInput, RuntimeAdapter, RuntimeHostMediator,
        };
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        struct PolicySandboxMediator {
            evaluator: WorkspacePolicyEvaluator,
        }

        impl RuntimeHostMediator for PolicySandboxMediator {
            fn authorize_operation(
                &self,
                _session_id: SessionId,
                workspace_root: CanonicalWorkspaceRoot,
                _runtime_id: RuntimeId,
                operation: OperationKind,
                runtime_decision: PermissionDecision,
            ) -> BoxFuture<'_, Result<PermissionDecision, CoreError>> {
                let eval = self.evaluator.evaluate(
                    &workspace_root,
                    Some(TrustScope::Session),
                    &operation,
                    runtime_decision,
                );
                Box::pin(async move { Ok(eval.decision) })
            }

            fn read_file(
                &self,
                _session_id: SessionId,
                workspace_root: CanonicalWorkspaceRoot,
                _runtime_id: RuntimeId,
                path: String,
            ) -> BoxFuture<'_, Result<String, CoreError>> {
                Box::pin(async move {
                    let sb = WorkspaceSandbox::open(workspace_root)?;
                    sb.read_text_file(&path, 65_536)
                })
            }

            fn write_file(
                &self,
                _session_id: SessionId,
                workspace_root: CanonicalWorkspaceRoot,
                _runtime_id: RuntimeId,
                path: String,
                content: String,
            ) -> BoxFuture<'_, Result<(), CoreError>> {
                Box::pin(async move {
                    let sb = WorkspaceSandbox::open(workspace_root)?;
                    sb.write_text_file(&path, &content, 65_536)
                })
            }

            fn run_command(
                &self,
                _session_id: SessionId,
                workspace_root: CanonicalWorkspaceRoot,
                _runtime_id: RuntimeId,
                command: String,
                args: Vec<String>,
            ) -> BoxFuture<'_, Result<MediatedCommandOutput, CoreError>> {
                let eval = self.evaluator.evaluate(
                    &workspace_root,
                    Some(TrustScope::Session),
                    &OperationKind::TerminalCommand {
                        command: command.clone(),
                        args: args.clone(),
                    },
                    PermissionDecision::Allow,
                );
                Box::pin(async move {
                    if eval.decision != PermissionDecision::Allow {
                        return Err(CoreError::PermissionDenied(eval.reason));
                    }
                    WorkspaceSandbox::run_command(
                        &workspace_root,
                        &command,
                        &args,
                        DEFAULT_COMMAND_TIMEOUT,
                        65_536,
                    )
                    .await
                })
            }
        }

        let dir = TempDir::new()?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let codex_decisions = dir.path().join("codex-decisions.txt");
        let agy_decisions = dir.path().join("agy-decisions.txt");

        // Mock Codex sends two requestApproval callbacks: cargo test (accept) and sudo ls (decline).
        let codex_script = dir.path().join("mock-codex-approval.sh");
        std::fs::write(
            &codex_script,
            format!(
                r#"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"serverInfo":{{"name":"mock-codex"}}}}}}\n' "$id"
      ;;
    *'"method":"thread/start"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"thread":{{"id":"thread-appr-1"}}}}}}\n' "$id"
      ;;
    *'"method":"turn/start"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"turn":{{"id":"turn-appr-1"}}}}}}\n' "$id"
      printf '{{"jsonrpc":"2.0","id":101,"method":"item/commandExecution/requestApproval","params":{{"command":["cargo","test"]}}}}\n'
      IFS= read -r resp1
      printf 'cargo_test=%s\n' "$resp1" >> "{0}"
      printf '{{"jsonrpc":"2.0","id":102,"method":"item/commandExecution/requestApproval","params":{{"command":["sudo","ls"]}}}}\n'
      IFS= read -r resp2
      printf 'sudo_ls=%s\n' "$resp2" >> "{0}"
      printf '{{"jsonrpc":"2.0","method":"item/agentMessage/delta","params":{{"delta":"codex-mediated-ok"}}}}\n'
      printf '{{"jsonrpc":"2.0","method":"turn/completed","params":{{"status":"completed"}}}}\n'
      ;;
  esac
done
"#,
                codex_decisions.display()
            ),
        )?;
        std::fs::set_permissions(&codex_script, std::fs::Permissions::from_mode(0o700))?;

        // Mock Antigravity invokes fs/write_text_file, fs/read_text_file, and session/request_permission (sudo).
        let agy_script = dir.path().join("mock-agy-callbacks.sh");
        std::fs::write(
            &agy_script,
            format!(
                r#"#!/bin/sh
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{"loadSession":true}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"agy-cb-1"}}}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"configOptions":[]}}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '{{"jsonrpc":"2.0","id":201,"method":"fs/write_text_file","params":{{"path":"notes.txt","content":"hello-cap-std"}}}}\n'
      IFS= read -r wresp
      printf 'write=%s\n' "$wresp" >> "{0}"
      printf '{{"jsonrpc":"2.0","id":202,"method":"fs/read_text_file","params":{{"path":"notes.txt"}}}}\n'
      IFS= read -r rresp
      printf 'read=%s\n' "$rresp" >> "{0}"
      printf '{{"jsonrpc":"2.0","id":203,"method":"session/request_permission","params":{{"sessionId":"agy-cb-1","toolCall":{{"toolCallId":"tc-1","title":"sudo rm -rf /","kind":"execute","rawInput":{{"command":"sudo","args":["rm","-rf","/"]}}}},"options":[{{"optionId":"allow_once","name":"Allow","kind":"allow_once"}},{{"optionId":"reject_once","name":"Deny","kind":"reject_once"}}]}}}}\n'
      IFS= read -r presp
      printf 'sudo=%s\n' "$presp" >> "{0}"
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-cb-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"agy-mediated-ok"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
      ;;
  esac
done
"#,
                agy_decisions.display()
            ),
        )?;
        std::fs::set_permissions(&agy_script, std::fs::Permissions::from_mode(0o700))?;

        let mediator: Arc<dyn RuntimeHostMediator> = Arc::new(PolicySandboxMediator {
            evaluator: WorkspacePolicyEvaluator::new(PermissionsConfig::default()),
        });
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);
        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;

        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: codex_script.to_string_lossy().into_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );
        let codex_sess = codex
            .start_session(
                &SessionId::new("s-med")?,
                &cwd,
                "gpt-5.3-codex",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let codex_out = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-med")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: codex_sess,
                    model_id: "gpt-5.3-codex".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "run tests".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: Some(Arc::clone(&mediator)),
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(codex_out.state, TurnState::Completed);
        codex.shutdown().await?;

        let codex_log = std::fs::read_to_string(&codex_decisions)?;
        assert!(codex_log.contains("cargo_test=") && codex_log.contains("\"accept\""));
        assert!(codex_log.contains("sudo_ls=") && codex_log.contains("\"decline\""));

        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: agy_script.to_string_lossy().into_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );
        let agy_sess = agy
            .start_session(
                &SessionId::new("s-med")?,
                &cwd,
                "gemini-3-pro",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let agy_out = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-med")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t2")?,
                    native_session: agy_sess,
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "edit notes".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: Some(mediator),
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(agy_out.state, TurnState::Completed);
        agy.shutdown().await?;

        let agy_log = std::fs::read_to_string(&agy_decisions)?;
        assert!(agy_log.contains("hello-cap-std"));
        assert!(agy_log.contains("reject_once"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("notes.txt"))?,
            "hello-cap-std"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_and_antigravity_forward_inline_image_blocks_over_stdio()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptImage, PromptInput, RuntimeAdapter};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let codex_wire = dir.path().join("codex-turn.json");
        let agy_wire = dir.path().join("agy-prompt.json");

        let write_executable_script =
            |path: &std::path::Path, body: &str| -> Result<(), Box<dyn std::error::Error>> {
                std::fs::write(path, body)?;
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
                Ok(())
            };

        let codex_script = dir.path().join("mock-codex-img.sh");
        write_executable_script(
            &codex_script,
            &format!(
                r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo "codex 0.50.0"; exit 0; fi
while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      printf '%s\n' '{{"jsonrpc":"2.0","id":1,"result":{{"serverInfo":{{"name":"mock-codex"}}}}}}' ;;
    *'"method":"thread/start"'*)
      printf '%s\n' '{{"jsonrpc":"2.0","id":2,"result":{{"threadId":"thread-img-1"}}}}' ;;
    *'"method":"turn/start"'*)
      printf '%s\n' "$line" > "{}"
      printf '%s\n' '{{"jsonrpc":"2.0","id":3,"result":{{"turnId":"turn-img-1","text":"Codex saw image"}}}}' ;;
  esac
done
"#,
                codex_wire.display()
            ),
        )?;

        let agy_script = dir.path().join("mock-agy-img.sh");
        write_executable_script(
            &agy_script,
            &format!(
                r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo "1.5.27"; exit 0; fi
while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      printf '%s\n' '{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":1,"agentCapabilities":{{"loadSession":true,"promptCapabilities":{{"image":true}}}}}}}}' ;;
    *'"method":"session/new"'*)
      printf '%s\n' '{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"agy-img-1"}}}}' ;;
    *'"method":"session/set_config_option"'*)
      printf '%s\n' '{{"jsonrpc":"2.0","id":3,"result":{{"configOptions":[]}}}}' ;;
    *'"method":"session/prompt"'*)
      printf '%s\n' "$line" > "{}"
      printf '%s\n' '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-img-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"AGY saw image"}}}}}}}}'
      printf '%s\n' '{{"jsonrpc":"2.0","id":4,"result":{{"stopReason":"end_turn"}}}}' ;;
  esac
done
"#,
                agy_wire.display()
            ),
        )?;

        let cwd = CanonicalWorkspaceRoot::new(
            std::fs::canonicalize(dir.path())?.to_str().ok_or("utf8")?,
        )?;
        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);
        let img = PromptImage::new("iVBORw0KGgoAAAANSUhEUg==", "image/png", None)?;

        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: codex_script.to_string_lossy().into_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );
        let codex_sess = codex
            .start_session(
                &SessionId::new("s-img")?,
                &cwd,
                "gpt-5.3-codex",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let codex_out = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-img")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t-img-1")?,
                    native_session: codex_sess,
                    model_id: "gpt-5.3-codex".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "Describe screenshot".to_owned(),
                    images: Arc::from([img.clone()]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(codex_out.state, TurnState::Completed);
        codex.shutdown().await?;

        let codex_payload = std::fs::read_to_string(&codex_wire)?;
        assert!(codex_payload.contains("\"type\":\"image\""));
        assert!(codex_payload.contains("data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="));

        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: agy_script.to_string_lossy().into_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );
        let agy_sess = agy
            .start_session(
                &SessionId::new("s-img")?,
                &cwd,
                "gemini-3-pro",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let agy_out = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-img")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t-img-2")?,
                    native_session: agy_sess,
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: String::new(),
                    images: Arc::from([img]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(agy_out.state, TurnState::Completed);
        agy.shutdown().await?;

        let agy_payload = std::fs::read_to_string(&agy_wire)?;
        assert!(agy_payload.contains("\"type\":\"image\""));
        assert!(agy_payload.contains("\"mimeType\":\"image/png\""));
        assert!(agy_payload.contains("\"data\":\"iVBORw0KGgoAAAANSUhEUg==\""));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn idle_timeout_resets_on_activity_and_recycles_hung_child_process()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::{Arc, Mutex as StdMutex};

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter, TurnEvent};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let spawns_log = dir.path().join("spawns.log");
        let agy_script = dir.path().join("mock-agy-idle.sh");
        // Emits rich updates every 100ms (total 400ms > 250ms idle timeout) for "active",
        // hangs silently for "hang", and responds immediately for "after-recycle".
        let body = format!(
            r#"#!/bin/sh
echo "spawned $$" >> "{0}"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{"loadSession":true}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"agy-idle-1"}}}}\n' "$id"
      ;;
    *'"method":"session/set_config_option"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"configOptions":[]}}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      case "$line" in
        *'"hang"'*)
          sleep 5
          ;;
        *'"active"'*)
          sleep 0.1
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"agent_thought_chunk","content":{{"type":"text","text":"thinking..."}}}}}}}}\n'
          sleep 0.1
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"tool_call","toolCallId":"t1","title":"Read lib.rs","kind":"read","status":"in_progress"}}}}}}\n'
          sleep 0.1
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"tool_call_update","toolCallId":"t1","status":"completed"}}}}}}\n'
          sleep 0.1
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"plan","entries":[{{"content":"Step A","priority":"high","status":"completed"}}]}} }}}}\n'
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"active-ok"}}}}}}}}\n'
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
          ;;
        *)
          printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"agy-idle-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"recycled-ok"}}}}}}}}\n'
          printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
          ;;
      esac
      ;;
  esac
done
"#,
            spawns_log.display()
        );
        std::fs::write(&agy_script, body)?;
        std::fs::set_permissions(&agy_script, std::fs::Permissions::from_mode(0o700))?;

        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);
        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: agy_script.to_string_lossy().into_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        )
        .with_turn_timeouts(crate::jsonrpc::TurnTimeouts::new(
            Duration::from_millis(250),
            Duration::from_secs(3),
        ));

        let sess = agy
            .start_session(
                &SessionId::new("s-idle")?,
                &cwd,
                "gemini-3-pro",
                None,
                &[],
                &sandbox,
            )
            .await?;

        // Turn 1: 400ms total with 100ms updates > 250ms idle timeout -> MUST succeed!
        let seen = Arc::new(StdMutex::new(Vec::<TurnEvent>::new()));
        let seen_clone = Arc::clone(&seen);
        let out1 = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-idle")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: sess.clone(),
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "active".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(move |ev| {
                    if let Ok(mut g) = seen_clone.lock() {
                        g.push(ev);
                    }
                }),
            )
            .await?;
        assert_eq!(out1.state, TurnState::Completed);
        assert_eq!(out1.final_text, "active-ok");
        {
            let recorded = seen.lock().map(|g| g.clone()).unwrap_or_default();
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, TurnEvent::ThoughtDelta(_)))
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, TurnEvent::ToolCallStarted { .. }))
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, TurnEvent::ToolCallUpdated { .. }))
            );
            assert!(
                recorded
                    .iter()
                    .any(|e| matches!(e, TurnEvent::PlanUpdated(_)))
            );
        }

        // Turn 2: silent hang -> MUST hit idle timeout quickly and recycle the hung child.
        let err = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-idle")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t2")?,
                    native_session: sess,
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "hang".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await;
        let err_msg = match err {
            Err(e) => e.to_string(),
            Ok(_) => return Err("expected idle timeout error on hung turn".into()),
        };
        assert!(
            err_msg.contains("idle timeout"),
            "unexpected error: {err_msg}"
        );

        // Turn 3: subsequent start_session + run_turn spawns a fresh child and succeeds cleanly.
        let sess2 = agy
            .start_session(
                &SessionId::new("s-idle")?,
                &cwd,
                "gemini-3-pro",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let out3 = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-idle")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t3")?,
                    native_session: sess2,
                    model_id: "gemini-3-pro".to_owned(),
                    reasoning_effort: None,
                    mode_id: None,
                    handoff_context: None,
                    prompt: "after-recycle".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out3.state, TurnState::Completed);
        assert_eq!(out3.final_text, "recycled-ok");
        agy.shutdown().await?;

        let spawn_count = std::fs::read_to_string(&spawns_log)?.lines().count();
        assert_eq!(
            spawn_count, 2,
            "expected hung child to be recycled into a fresh second process"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn antigravity_hot_switches_model_clamps_thought_level_and_rejects_invalid_or_unconfirmed()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter, SessionConfigRequest};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let script = dir.path().join("mock-agy-hot-switch.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "1.5.27"
  exit 0
fi
ACTIVE_MODEL="claude-opus-5-5"
ACTIVE_THOUGHT="high"
emit_config_options() {
  if [ "$ACTIVE_MODEL" = "gemini-4-neon" ]; then
    THOUGHT_OPTS='[{"value":"low","name":"Low"},{"value":"medium","name":"Medium"},{"value":"high","name":"High"},{"value":"xhigh","name":"Extra"}]'
  else
    THOUGHT_OPTS='[{"value":"low","name":"Low"},{"value":"medium","name":"Medium"},{"value":"high","name":"High"}]'
  fi
  printf '[{"id":"model","name":"Model","category":"model","type":"select","currentValue":"%s","options":[{"value":"claude-opus-5-5","name":"Claude Opus 5.5"},{"value":"gemini-4-neon","name":"Gemini 4 Neon"},{"value":"gemini-4-carbon","name":"Gemini 4 Carbon"}]},{"id":"thought_level","name":"Thinking Level","category":"thought_level","type":"select","currentValue":"%s","options":%s}]' "$ACTIVE_MODEL" "$ACTIVE_THOUGHT" "$THOUGHT_OPTS"
}
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      opts=$(emit_config_options)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"agy-hot-1","configOptions":%s}}\n' "$id" "$opts"
      ;;
    *'"method":"session/set_config_option"'*)
      cfg_id=$(printf '%s' "$line" | sed -n 's/.*"configId":"\([^"]*\)".*/\1/p')
      val=$(printf '%s' "$line" | sed -n 's/.*"value":"\([^"]*\)".*/\1/p')
      if [ "$cfg_id" = "model" ]; then
        case "$val" in
          claude-opus-5-5|gemini-4-neon|gemini-4-carbon)
            ACTIVE_MODEL="$val"
            if [ "$ACTIVE_MODEL" != "gemini-4-neon" ] && [ "$ACTIVE_THOUGHT" = "xhigh" ]; then
              ACTIVE_THOUGHT="high"
            fi
            opts=$(emit_config_options)
            printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$opts"
            ;;
          silent-ignore-model)
            # Simulate misbehaving server returning Ok while keeping previous model.
            opts=$(emit_config_options)
            printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$opts"
            ;;
          *)
            printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"Unknown model ID: %s"}}\n' "$id" "$val"
            ;;
        esac
      elif [ "$cfg_id" = "thought_level" ]; then
        if [ "$val" = "xhigh" ] && [ "$ACTIVE_MODEL" != "gemini-4-neon" ]; then
          printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"Unsupported thought_level xhigh for %s"}}\n' "$id" "$ACTIVE_MODEL"
        else
          ACTIVE_THOUGHT="$val"
          opts=$(emit_config_options)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$opts"
        fi
      fi
      ;;
    *'"method":"session/prompt"'*)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"agy-hot-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"active=%s/%s"}}}}\n' "$ACTIVE_MODEL" "$ACTIVE_THOUGHT"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$id"
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);

        let agy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );

        // Start native session on Claude Opus 5.5 (high).
        let sess = agy
            .start_session(
                &SessionId::new("s-hot")?,
                &cwd,
                "claude-opus-5-5",
                Some("high"),
                &[],
                &sandbox,
            )
            .await?;

        let out1 = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-hot")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: sess.clone(),
                    model_id: "claude-opus-5-5".to_owned(),
                    reasoning_effort: Some("high".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "who are you".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out1.state, TurnState::Completed);
        assert_eq!(out1.final_text, "active=claude-opus-5-5/high");
        assert_eq!(out1.confirmed_model_id.as_deref(), Some("claude-opus-5-5"));

        // Switch intra-runtime to Gemini 4 Neon (xhigh) directly via run_turn on the SAME session.
        let out2 = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-hot")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t2")?,
                    native_session: sess.clone(),
                    model_id: "gemini-4-neon".to_owned(),
                    reasoning_effort: Some("xhigh".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "now who are you".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out2.state, TurnState::Completed);
        assert_eq!(out2.final_text, "active=gemini-4-neon/xhigh");
        assert_eq!(out2.confirmed_model_id.as_deref(), Some("gemini-4-neon"));

        // Switch from gemini-4-neon (xhigh) -> gemini-4-carbon (caps at high):
        // must apply model first and clamp reasoning to runtime's `high` without failing.
        let confirmed = agy
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "gemini-4-carbon",
                    reasoning_effort: Some("xhigh"),
                    mode_id: None,
                },
            )
            .await?;
        assert_eq!(confirmed.model_id, "gemini-4-carbon");
        assert_eq!(confirmed.reasoning_effort.as_deref(), Some("high"));
        assert!(confirmed.verified_by_runtime);

        let out3 = agy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-hot")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t3")?,
                    native_session: sess.clone(),
                    model_id: "gemini-4-carbon".to_owned(),
                    reasoning_effort: Some("xhigh".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "confirm clamped".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out3.final_text, "active=gemini-4-carbon/high");
        assert_eq!(out3.confirmed_model_id.as_deref(), Some("gemini-4-carbon"));

        // Negative 1: unknown model returns explicit error (never silently swallowed).
        let err_unknown = agy
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "nonexistent-model-xyz",
                    reasoning_effort: None,
                    mode_id: None,
                },
            )
            .await;
        assert!(err_unknown.is_err());
        assert!(
            err_unknown
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
                .contains("Unknown model ID")
        );

        // Negative 2: server returning Ok while keeping previous model MUST fail closed.
        let err_unconfirmed = agy
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "silent-ignore-model",
                    reasoning_effort: None,
                    mode_id: None,
                },
            )
            .await;
        assert!(err_unconfirmed.is_err());
        assert!(
            err_unconfirmed
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
                .contains("active model remains 'gemini-4-carbon'")
        );

        agy.shutdown().await?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_switches_model_per_turn_and_confirms_effective_model_id()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter, SessionConfigRequest};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let script = dir.path().join("mock-codex-model-switch.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.175.0"
  exit 0
fi
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"serverInfo":{"name":"mock-codex"}}}\n' "$id"
      ;;
    *'"method":"thread/start"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"thread":{"id":"thread-switch-1"},"model":"gpt-5.3-codex"}}\n' "$id"
      ;;
    *'"method":"turn/start"'*)
      model=$(printf '%s' "$line" | sed -n 's/.*"model":"\([^"]*\)".*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"turn":{"id":"turn-1","model":"%s"}}}\n' "$id" "$model"
      printf '{"jsonrpc":"2.0","method":"item/agentMessage/delta","params":{"delta":"codex-model=%s"}}\n' "$model"
      printf '{"jsonrpc":"2.0","method":"turn/completed","params":{"status":"completed","usage":{"inputTokens":20,"outputTokens":7}}}\n'
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);
        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );

        let sess = codex
            .start_session(
                &SessionId::new("s-codex-sw")?,
                &cwd,
                "gpt-5.3-codex",
                Some("high"),
                &[],
                &sandbox,
            )
            .await?;

        let out1 = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-codex-sw")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: sess.clone(),
                    model_id: "gpt-5.3-codex".to_owned(),
                    reasoning_effort: Some("high".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "first".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out1.state, TurnState::Completed);
        assert_eq!(out1.final_text, "codex-model=gpt-5.3-codex");
        assert_eq!(out1.confirmed_model_id.as_deref(), Some("gpt-5.3-codex"));

        let cfg = codex
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "gpt-6.2-sol",
                    reasoning_effort: Some("low"),
                    mode_id: None,
                },
            )
            .await?;
        assert_eq!(cfg.model_id, "gpt-6.2-sol");
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("low"));

        let out2 = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-codex-sw")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t2")?,
                    native_session: sess,
                    model_id: "gpt-6.2-sol".to_owned(),
                    reasoning_effort: Some("low".to_owned()),
                    mode_id: None,
                    handoff_context: None,
                    prompt: "second".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out2.state, TurnState::Completed);
        assert_eq!(out2.final_text, "codex-model=gpt-6.2-sol");
        assert_eq!(out2.confirmed_model_id.as_deref(), Some("gpt-6.2-sol"));

        codex.shutdown().await?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn antigravity_discovers_and_syncs_native_modes_with_legacy_fallback_and_fail_closed()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter, SessionConfigRequest};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let modern_script = dir.path().join("mock-agy-modes-modern.sh");
        std::fs::write(
            &modern_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "1.5.28"
  exit 0
fi
ACTIVE_MODEL="gemini-4-neon"
ACTIVE_THOUGHT="high"
ACTIVE_MODE="default"
emit_config_options() {
  printf '[{"id":"model","name":"Model","category":"model","type":"select","currentValue":"%s","options":[{"value":"gemini-4-neon","name":"Gemini 4 Neon"},{"value":"claude-opus-5-5","name":"Claude Opus 5.5"}]},{"id":"thought_level","name":"Thinking Level","category":"thought_level","type":"select","currentValue":"%s","options":[{"value":"high","name":"High"}]},{"id":"mode","name":"Mode","category":"mode","type":"select","currentValue":"%s","options":[{"value":"default","name":"Default","description":"Ask before edits."},{"value":"accept-edits","name":"Accept edits","description":"Approve workspace edits."},{"value":"auto","name":"Auto","description":"Approve safe commands."},{"value":"plan","name":"Plan","description":"Plan first."}]}]' "$ACTIVE_MODEL" "$ACTIVE_THOUGHT" "$ACTIVE_MODE"
}
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"agy-mode-1","configOptions":%s}}\n' "$id" "$(emit_config_options)"
      ;;
    *'"method":"session/set_config_option"'*)
      cfg=$(printf '%s' "$line" | sed -n 's/.*"configId":"\([^"]*\)".*/\1/p')
      val=$(printf '%s' "$line" | sed -n 's/.*"value":"\([^"]*\)".*/\1/p')
      if [ "$cfg" = "model" ]; then
        ACTIVE_MODEL="$val"
        printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$(emit_config_options)"
      elif [ "$cfg" = "mode" ]; then
        case "$val" in
          default|accept-edits|auto|plan)
            ACTIVE_MODE="$val"
            printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$(emit_config_options)"
            ;;
          silent-ignore-mode)
            printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$(emit_config_options)"
            ;;
          *)
            printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"Unknown mode: %s"}}\n' "$id" "$val"
            ;;
        esac
      fi
      ;;
    *'"method":"session/prompt"'*)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"agy-mode-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"active=%s/%s/%s"}}}}\n' "$ACTIVE_MODEL" "$ACTIVE_THOUGHT" "$ACTIVE_MODE"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$id"
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&modern_script, std::fs::Permissions::from_mode(0o700))?;

        let legacy_script = dir.path().join("mock-agy-modes-legacy.sh");
        std::fs::write(
            &legacy_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "1.5.20"
  exit 0
fi
ACTIVE_MODE="default"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"agy-legacy-1","models":{"currentModelId":"gemini-4-neon","availableModels":[{"modelId":"gemini-4-neon","name":"Gemini 4 Neon"}]},"modes":{"currentModeId":"%s","availableModes":[{"id":"default","name":"Default"},{"id":"plan","name":"Plan"}]}}}\n' "$id" "$ACTIVE_MODE"
      ;;
    *'"method":"session/set_mode"'*)
      val=$(printf '%s' "$line" | sed -n 's/.*"modeId":"\([^"]*\)".*/\1/p')
      case "$val" in
        default|plan)
          ACTIVE_MODE="$val"
          printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
          ;;
        *)
          printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"Unknown mode: %s"}}\n' "$id" "$val"
          ;;
      esac
      ;;
    *'"method":"session/set_model"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"agy-legacy-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"legacy-mode=%s"}}}}\n' "$ACTIVE_MODE"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$id"
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&legacy_script, std::fs::Permissions::from_mode(0o700))?;

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);

        // 1. Modern ACP configOptions mode discovery, switch, preservation across model switch, and fail-closed checks.
        let agy_modern = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: modern_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );
        let catalog = agy_modern.discover_models().await?;
        assert_eq!(catalog.modes.len(), 4);
        assert_eq!(catalog.default_mode.as_deref(), Some("default"));
        assert_eq!(catalog.modes[1].id, "accept-edits");

        let sess = agy_modern
            .start_session(
                &SessionId::new("s-mode-modern")?,
                &cwd,
                "gemini-4-neon",
                Some("high"),
                &[],
                &sandbox,
            )
            .await?;

        let confirmed_plan = agy_modern
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "gemini-4-neon",
                    reasoning_effort: Some("high"),
                    mode_id: Some("plan"),
                },
            )
            .await?;
        assert_eq!(confirmed_plan.confirmed_mode_id.as_deref(), Some("plan"));
        assert!(confirmed_plan.verified_by_runtime);

        // Switching model preserves `plan` and executes on claude-opus-5-5/high/plan.
        let out = agy_modern
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-mode-modern")?,
                    workspace_root: cwd.clone(),
                    turn_id: TurnId::new("t1")?,
                    native_session: sess.clone(),
                    model_id: "claude-opus-5-5".to_owned(),
                    reasoning_effort: Some("high".to_owned()),
                    mode_id: Some("plan".to_owned()),
                    handoff_context: None,
                    prompt: "check active mode".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out.state, TurnState::Completed);
        assert_eq!(out.final_text, "active=claude-opus-5-5/high/plan");

        // Unknown mode fails closed (-32602).
        let bad_mode = agy_modern
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "claude-opus-5-5",
                    reasoning_effort: Some("high"),
                    mode_id: Some("__invalid_mode__"),
                },
            )
            .await;
        assert!(bad_mode.is_err());
        assert!(
            bad_mode
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
                .contains("Unknown mode")
        );

        // Silent ignore by runtime fails closed.
        let unconfirmed_mode = agy_modern
            .configure_session(
                &sess,
                SessionConfigRequest {
                    model_id: "claude-opus-5-5",
                    reasoning_effort: Some("high"),
                    mode_id: Some("silent-ignore-mode"),
                },
            )
            .await;
        assert!(unconfirmed_mode.is_err());
        assert!(
            unconfirmed_mode
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
                .contains("active mode remains 'plan'")
        );
        agy_modern.shutdown().await?;

        // 2. Legacy ACP `modes.availableModes` + `session/set_mode` fallback.
        let agy_legacy = crate::adapters::antigravity::AntigravityAcpAdapter::new(
            RuntimeId::new("antigravity")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::Acp,
                command: legacy_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["acp".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );
        let legacy_cat = agy_legacy.discover_models().await?;
        assert_eq!(legacy_cat.modes.len(), 2);
        assert_eq!(legacy_cat.default_mode.as_deref(), Some("default"));

        let legacy_sess = agy_legacy
            .start_session(
                &SessionId::new("s-mode-legacy")?,
                &cwd,
                "gemini-4-neon",
                None,
                &[],
                &sandbox,
            )
            .await?;
        let legacy_cfg = agy_legacy
            .configure_session(
                &legacy_sess,
                SessionConfigRequest {
                    model_id: "gemini-4-neon",
                    reasoning_effort: None,
                    mode_id: Some("plan"),
                },
            )
            .await?;
        assert_eq!(legacy_cfg.confirmed_mode_id.as_deref(), Some("plan"));

        let legacy_out = agy_legacy
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-mode-legacy")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t1")?,
                    native_session: legacy_sess,
                    model_id: "gemini-4-neon".to_owned(),
                    reasoning_effort: None,
                    mode_id: Some("plan".to_owned()),
                    handoff_context: None,
                    prompt: "check legacy mode".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(legacy_out.state, TurnState::Completed);
        assert_eq!(legacy_out.final_text, "legacy-mode=plan");
        agy_legacy.shutdown().await?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_discovers_collaboration_modes_degrades_on_method_not_found_and_applies_mode_in_turn_start()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        use kat0_nex0_core::config::{PayloadLimits, PermissionsConfig};
        use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy};
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
        use kat0_nex0_core::runtime::{PromptInput, RuntimeAdapter};
        use kat0_nex0_core::session::{RuntimeId, SessionId, TurnId, TurnState};
        use tempfile::TempDir;

        let dir = TempDir::new()?;
        let modes_script = dir.path().join("mock-codex-modes.sh");
        std::fs::write(
            &modes_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.175.0"
  exit 0
fi
HAS_EXP=0
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      case "$line" in
        *'"experimentalApi":true'*) HAS_EXP=1 ;;
      esac
      printf '{"jsonrpc":"2.0","id":%s,"result":{"userAgent":"mock-codex/0.175.0"}}\n' "$id"
      ;;
    *'"method":"model/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"data":[{"id":"gpt-5.3-codex","displayName":"GPT-5.3 Codex","supportedReasoningEfforts":["medium","high"],"defaultReasoningEffort":"high"}]}}\n' "$id"
      ;;
    *'"method":"collaborationMode/list"'*)
      if [ "$HAS_EXP" = "1" ]; then
        printf '{"jsonrpc":"2.0","id":%s,"result":{"data":[{"name":"Plan","mode":"plan","model":null,"reasoning_effort":"medium"},{"name":"Default","mode":"default","model":null,"reasoning_effort":null}]}}\n' "$id"
      else
        printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32600,"message":"collaborationMode/list requires experimentalApi capability"}}\n' "$id"
      fi
      ;;
    *'"method":"thread/start"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"thread":{"id":"thread-mode-1"},"model":"gpt-5.3-codex"}}\n' "$id"
      ;;
    *'"method":"turn/start"'*)
      cmode=$(printf '%s' "$line" | sed -n 's/.*"collaborationMode":{"mode":"\([^"]*\)".*/\1/p')
      model=$(printf '%s' "$line" | sed -n 's/.*"settings":{[^}]*"model":"\([^"]*\)".*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"turn":{"id":"turn-1","model":"%s"}}}\n' "$id" "$model"
      printf '{"jsonrpc":"2.0","method":"item/agentMessage/delta","params":{"delta":"codex-mode=%s/%s"}}\n' "$cmode" "$model"
      printf '{"jsonrpc":"2.0","method":"turn/completed","params":{"status":"completed","usage":{"inputTokens":15,"outputTokens":6}}}\n'
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&modes_script, std::fs::Permissions::from_mode(0o700))?;

        let legacy_script = dir.path().join("mock-codex-no-modes.sh");
        std::fs::write(
            &legacy_script,
            r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.140.0"
  exit 0
fi
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"userAgent":"mock-codex/0.140.0"}}\n' "$id"
      ;;
    *'"method":"model/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"data":[{"id":"gpt-5.3-codex","displayName":"GPT-5.3 Codex"}]}}\n' "$id"
      ;;
    *'"method":"collaborationMode/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      ;;
  esac
done
"#,
        )?;
        std::fs::set_permissions(&legacy_script, std::fs::Permissions::from_mode(0o700))?;

        let tracer = WireTracer::new(false, 4096, SecretRedactor::new())?;
        let cwd = CanonicalWorkspaceRoot::new(
            dir.path()
                .canonicalize()?
                .to_str()
                .ok_or("non-utf8 tempdir")?,
        )?;
        let sandbox = NativeSandboxPolicy::from_config(&PermissionsConfig::default(), true);

        let codex = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: modes_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer.clone(),
        );
        let catalog = codex.discover_models().await?;
        assert_eq!(catalog.modes.len(), 2);
        assert_eq!(catalog.modes[0].id, "plan");
        assert_eq!(catalog.modes[1].id, "default");
        assert_eq!(catalog.default_mode.as_deref(), Some("default"));

        let sess = codex
            .start_session(
                &SessionId::new("s-codex-modes")?,
                &cwd,
                "gpt-5.3-codex",
                Some("high"),
                &[],
                &sandbox,
            )
            .await?;
        let out = codex
            .run_turn(
                PromptInput {
                    session_id: SessionId::new("s-codex-modes")?,
                    workspace_root: cwd,
                    turn_id: TurnId::new("t1")?,
                    native_session: sess,
                    model_id: "gpt-5.3-codex".to_owned(),
                    reasoning_effort: Some("high".to_owned()),
                    mode_id: Some("plan".to_owned()),
                    handoff_context: None,
                    prompt: "plan refactor".to_owned(),
                    images: Arc::from([]),
                    embedded_resources: Arc::from([]),
                    host_mediator: None,
                    traceparent: None,
                },
                Box::new(|_| {}),
            )
            .await?;
        assert_eq!(out.state, TurnState::Completed);
        assert_eq!(out.final_text, "codex-mode=plan/gpt-5.3-codex");
        codex.shutdown().await?;

        // Older Codex version returning MethodNotFound degrades silently to empty modes.
        let codex_legacy = crate::adapters::codex::CodexAppServerAdapter::new(
            RuntimeId::new("codex")?,
            AgentConfig {
                enabled: true,
                runtime_type: RuntimeType::CodexAppServer,
                command: legacy_script.to_str().ok_or("utf8")?.to_owned(),
                args: vec!["app-server".to_owned()],
                discover_models: true,
            },
            PayloadLimits::default(),
            tracer,
        );
        let legacy_cat = codex_legacy.discover_models().await?;
        assert_eq!(legacy_cat.models.len(), 1);
        assert!(legacy_cat.modes.is_empty());
        assert_eq!(legacy_cat.default_mode, None);
        codex_legacy.shutdown().await?;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires real local codex/agy binaries and active user authentication"]
    async fn real_installed_runtimes_discover_models() -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};

        let cfg = Nex0Config::default();
        let tracer = WireTracer::new(
            false,
            cfg.limits.max_trace_line_bytes,
            SecretRedactor::new(),
        )?;
        let registry = AgentRegistry::from_config(&cfg, tracer, None)?;
        let catalog = registry.discover_all(true).await;
        registry.shutdown_all().await;
        assert!(
            !catalog.runtimes.is_empty(),
            "expected at least one local runtime to respond; failures: {:?}",
            catalog.failures
        );
        Ok(())
    }
}
