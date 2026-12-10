// SPDX-License-Identifier: Apache-2.0

//! Native Runtime Manager (Layer 2).
//!
//! Invokes official installed runtime binaries (`codex`, `agy`, future `opencode`)
//! directly via `tokio::process::Command` with separated arguments (never a shell)
//! and Unix process-group isolation with graceful `SIGTERM -> grace -> SIGKILL`
//! cleanup without `unsafe`.

#![forbid(unsafe_code)]

mod supervisor;

use std::process::Stdio;
use std::time::Duration;

use kat0_nex0_core::config::{AgentConfig, Nex0Config, RuntimeType};
use tokio::task::JoinSet;

use crate::supervisor::{DEFAULT_SHUTDOWN_GRACE, ManagedProcess, ProcessRunError};

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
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
    /// Whether this runtime is enabled in `nex0.toml`.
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
    let process = match ManagedProcess::spawn(
        &cfg.command,
        &version_arg,
        Stdio::null(),
        Stdio::piped(),
        Stdio::piped(),
    ) {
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
    let mut set = JoinSet::new();
    for (name, cfg) in &config.agents {
        set.spawn(probe_runtime_with_timeout(
            name.clone(),
            cfg.clone(),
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
            ManagedProcess::spawn("sh", &args, Stdio::null(), Stdio::null(), Stdio::null())?;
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
            ManagedProcess::spawn("sh", &args, Stdio::null(), Stdio::piped(), Stdio::null())?;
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
        )?;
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
}
