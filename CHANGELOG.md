# Changelog

All notable changes to `kat0-nex0` are documented in this file, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Declarative, portable verification defined exclusively in `kat0-pipeline.toml` (`kat0-pipeline check --strict-portable` and `kat0-pipeline exec`, with no `.github/workflows/`).
- Security policy in `SECURITY.md` and initial architecture decision records in `docs/adr/` (`ADR-0001` and `ADR-0002`).
- SQLite schema v2 in `kat0-nex0-store` (`runtime_sessions`, `task_state`, `workspace_snapshots`, `payload_blobs`, `mcp_tool_grants`, `token_metrics`, `model_cache`), restrictive Unix permissions (`0700`/`0600`), and an `AsyncSqliteStore` facade backed by a dedicated thread and a bounded channel.
- Support in `kat0-nex0-core` for GUI credentials in `McpServerConfig` (`keyring_service`, `keyring_account`, `token_command`), configurable message and output size limits (`PayloadLimits`), and wire tracing with secrets redacted by `SecretRedactor` through `WireTracer`.
- Process group supervisor in `kat0-nex0-runtimes` with graceful shutdown (`SIGTERM → grace period → SIGKILL`) via `rustix::process` without `unsafe` code.
- Global `--trace-wire` flag in the `kat0-nex0` CLI, use of `AsyncSqliteStore` in CLI commands, and expanded diagnostics in `kat0-nex0 doctor`.
- Initial setup of the modular Rust workspace (`kat0-nex0-core`, `kat0-nex0-context`, `kat0-nex0-store`, `kat0-nex0-mcp`, `kat0-nex0-runtimes`, `kat0-nex0`), `deny.toml` (`Apache-2.0` and a ban on `openssl`), and `kat0-pipeline.toml`.
