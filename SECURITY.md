# Security Policy — `kat0-nex0`

## Scope and status

`kat0-nex0` is under active development toward its MVP (`v0.1.0`). This document defines the architecture's mandatory security invariants and explains how to report vulnerabilities responsibly.

## Non-negotiable security invariants

1. **Memory safety and explicit error handling:**
   - `#![forbid(unsafe_code)]` is enforced throughout the core workspace.
   - No `unwrap()`, `expect()`, `panic!()`, `dbg!()`, `todo!()`, or `unimplemented!()` in production code paths.
2. **Native authentication integrity:**
   - `kat0-nex0` invokes the installed official binaries directly (`codex`, `agy`, and eventually `opencode`).
   - It **never** extracts OAuth tokens, proxies private inference traffic, or merges official binaries.
3. **MCPHub broker isolation:**
   - MCPHub's upstream URL and credentials are kept exclusively in the local broker process. Credentials are handled by `CredentialProvider` and wrapped with `secrecy`.
   - Credentials are **never** exposed in child process environment variables, prompts, history, logs, or `--trace-wire` traces.
   - The local broker runs either over *loopback* only (`127.0.0.1` on an ephemeral port) with per-session authentication or over isolated STDIO.
   - `kat0-nex0` **never** automatically modifies `~/.codex/config.toml`, `~/.gemini/config/mcp_config.json`, or Zed's `context_servers` settings.
4. **Workspace authorization and defense in depth:**
   - The `cwd` received over ACP provides context only. It **never** grants trust or acts as a sandbox.
   - Effective permissions are always the intersection `kat0-nex0 ∩ runtime ∩ OS ∩ MCPHub`. No layer or adapter can weaken a `Deny` or an `Ask` decision.
   - Policy tables (`workspace_policies`, `mcp_tool_grants`) and the audit table (`permission_audit`) are stored separately from the tables that provide context to models. Prompt injection cannot modify them.
   - On Unix, the local data directory (`~/.local/share/nex0/`) and SQLite database (`nex0.db`) are protected by restrictive owner-only permissions (`0700` and `0600`, respectively).
5. **Boundary validation and subprocess isolation:**
   - The configuration file (`~/.config/nex0/nex0.toml`) is validated with `#[serde(deny_unknown_fields)]`. Message sizes, tool output sizes, and handoff budgets are bounded.
   - Subprocesses are launched with `tokio::process::Command` and separate arguments (no shell). On Unix, they are isolated in process groups (`process_group(0)`) and shut down using `rustix::process`: `SIGTERM`, then a grace period, then `SIGKILL` if needed.

## Explicit limits

- `kat0-nex0` does not replace operating system sandboxes or the native restrictions of external runtimes.
- Turns in the `uncertain` state whose external effects have not been confirmed are not retried automatically.
- MCP tool output and prior agent history are explicitly marked as untrusted data to guard against prompt injection.

## Responsible vulnerability reporting

If you find a security vulnerability:

1. Do **not** open a public issue with exploitable details or include tokens, credentials, or private paths.
2. Use **GitHub Security Advisories** to submit a private report to the repository. Include:
   - The affected component or crate and its version or commit.
   - Minimal steps to reproduce the issue and the expected impact.
   - A suggested mitigation, if you know one.
3. We will keep the report confidential while we investigate, fix the issue, and run regression tests before publishing the advisory.
