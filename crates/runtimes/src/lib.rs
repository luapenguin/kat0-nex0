// SPDX-License-Identifier: Apache-2.0

//! Native Runtime Manager (Layer 2).
//!
//! Invokes official installed runtime binaries (`codex`, `agy`, future `opencode`)
//! directly via `tokio::process::Command` with separated arguments (never a shell)
//! and Unix process-group isolation without `unsafe`.

#![forbid(unsafe_code)]

use std::process::Stdio;
use std::time::Duration;

use kat0_nex0_core::config::{AgentConfig, Nex0Config, RuntimeType};
use tokio::process::Command;
use tokio::task::JoinSet;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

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
pub async fn probe_runtime(name: String, cfg: AgentConfig) -> RuntimeProbeReport {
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

    let mut cmd = Command::new(&cfg.command);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let child = match cmd.spawn() {
        Ok(child) => child,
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

    #[cfg(unix)]
    let child_pid = child.id();

    match tokio::time::timeout(PROBE_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(output)) => {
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
        Ok(Err(err)) => RuntimeProbeReport {
            name,
            runtime_type: cfg.runtime_type,
            command: cfg.command,
            args: cfg.args,
            enabled: true,
            available: false,
            version: None,
            detail: Some(format!("I/O error waiting for binary: {err}")),
        },
        Err(_) => {
            #[cfg(unix)]
            if let Some(pid) = child_pid {
                terminate_process_group(pid);
            }
            RuntimeProbeReport {
                name,
                runtime_type: cfg.runtime_type,
                command: cfg.command,
                args: cfg.args,
                enabled: true,
                available: false,
                version: None,
                detail: Some(format!("timed out after {}s", PROBE_TIMEOUT.as_secs())),
            }
        }
    }
}

#[cfg(unix)]
fn terminate_process_group(raw_pid: u32) {
    if let Ok(pid_i32) = i32::try_from(raw_pid)
        && let Some(pid) = rustix::process::Pid::from_raw(pid_i32)
    {
        let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::TERM);
    }
}

/// Probes all configured runtimes in parallel and returns reports sorted by name.
pub async fn probe_configured_runtimes(config: &Nex0Config) -> Vec<RuntimeProbeReport> {
    let mut set = JoinSet::new();
    for (name, cfg) in &config.agents {
        set.spawn(probe_runtime(name.clone(), cfg.clone()));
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
        let report = probe_runtime("missing".to_owned(), cfg).await;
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
        let report = probe_runtime("opencode".to_owned(), cfg).await;
        assert!(!report.enabled);
        assert!(!report.available);
    }
}
