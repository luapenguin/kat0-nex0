// SPDX-License-Identifier: AGPL-3.0-only

//! Lightweight workspace drift detector invoked at turn boundaries.
//!
//! Captures Git `HEAD`, `git status --porcelain=v1`, and `git diff --stat`
//! using bounded, shell-free subprocesses so manual user edits in Zed between
//! turns of different agents are automatically surfaced in handoffs.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
use kat0_nex0_core::session::{SessionId, TurnId, WorkspaceSnapshot};

use crate::supervisor::{DEFAULT_SHUTDOWN_GRACE, ManagedProcess};

const GIT_PROBE_TIMEOUT: Duration = Duration::from_secs(3);
const GIT_MAX_OUTPUT_BYTES: usize = 32 * 1024;

/// Captures a lightweight [`WorkspaceSnapshot`] at `cwd`.
///
/// Degrades cleanly when `git` is unavailable or `cwd` is not a Git repository.
pub async fn capture_workspace_snapshot(
    session_id: SessionId,
    turn_id: TurnId,
    cwd: &CanonicalWorkspaceRoot,
    recorded_at_ms: i64,
) -> WorkspaceSnapshot {
    let dir = Path::new(cwd.as_str());

    let inside_git = run_git(dir, &["rev-parse", "--is-inside-work-tree"])
        .await
        .is_some_and(|out| out.trim() == "true");

    if !inside_git {
        return WorkspaceSnapshot::new(
            session_id,
            turn_id,
            None,
            "(non-git workspace)".to_owned(),
            String::new(),
            recorded_at_ms,
        );
    }

    let (head, status, diff_stat) = tokio::join!(
        run_git(dir, &["rev-parse", "--short", "HEAD"]),
        run_git(dir, &["status", "--porcelain=v1"]),
        run_git(dir, &["diff", "--stat"]),
    );

    let git_head = head.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    let git_status_summary = status.unwrap_or_default().trim_end().to_owned();
    let diff_stat = diff_stat.unwrap_or_default().trim_end().to_owned();

    WorkspaceSnapshot::new(
        session_id,
        turn_id,
        git_head,
        git_status_summary,
        diff_stat,
        recorded_at_ms,
    )
}

async fn run_git(dir: &Path, args: &[&str]) -> Option<String> {
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let proc_handle = ManagedProcess::spawn_in_dir(
        "git",
        &owned_args,
        Some(dir),
        Stdio::null(),
        Stdio::piped(),
        Stdio::null(),
    )
    .ok()?;

    let output = proc_handle
        .wait_with_output_timeout(
            GIT_PROBE_TIMEOUT,
            DEFAULT_SHUTDOWN_GRACE,
            GIT_MAX_OUTPUT_BYTES,
        )
        .await
        .ok()?;

    if !output.status.success() {
        return None;
    }

    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}
