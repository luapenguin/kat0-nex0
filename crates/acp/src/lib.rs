// SPDX-License-Identifier: AGPL-3.0-only

//! Frontend Agent Client Protocol (ACP) v1 server for Zed and compatible editors
//! (Layer 2).
//!
//! Exposes a single stable ACP endpoint backed by [`kat0_nex0_runtimes::AgentRegistry`]
//! and [`kat0_nex0_store::AsyncSqliteStore`], enforcing bounded JSON-RPC frames,
//! redacted `--trace-wire` diagnostics, unified multi-runtime `configOptions`,
//! and clean child process-group teardown on `EOF`.

#![forbid(unsafe_code)]

mod config_options;
mod mcp_bridge;
mod permissions;
mod server;
mod updates;

pub use server::AcpServer;
