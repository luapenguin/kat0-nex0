// SPDX-License-Identifier: Apache-2.0

//! Centralized MCP Manager (Layer 2).
//!
//! Keeps MCPHub upstream credentials strictly inside the local broker, enforces
//! loopback-only or STDIO-isolated endpoints, and evaluates tool policies so
//! progressive discovery wrappers can never weaken restrictions.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use kat0_nex0_core::config::McpPermissions;
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::PermissionDecision;
use kat0_nex0_core::traits::CredentialProvider;
use secrecy::SecretString;

/// Reserved intermediary tool names for progressive MCP tool discovery.
pub const PROGRESSIVE_SEARCH_TOOL: &str = "nex0_search_tools";
/// Reserved intermediary tool name to describe a single MCP tool schema.
pub const PROGRESSIVE_DESCRIBE_TOOL: &str = "nex0_describe_tool";
/// Reserved intermediary tool name to invoke an authorized MCP tool.
pub const PROGRESSIVE_CALL_TOOL: &str = "nex0_call_tool";

/// Environment-variable credential resolver that never exposes secrets in `Debug`.
#[derive(Debug, Default, Clone, Copy)]
pub struct EnvCredentialProvider;

impl CredentialProvider for EnvCredentialProvider {
    fn resolve(&self, key: &str) -> Result<SecretString, CoreError> {
        let value = std::env::var(key).map_err(|_| {
            CoreError::Credential(format!("environment variable '{key}' is not set"))
        })?;
        if value.trim().is_empty() {
            return Err(CoreError::Credential(format!(
                "environment variable '{key}' is empty"
            )));
        }
        Ok(SecretString::from(value))
    }

    fn is_available(&self, key: &str) -> bool {
        std::env::var(key)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    }
}

/// Validated local listener binding for the centralized MCP broker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerBindTarget {
    /// Ephemeral or fixed loopback-only TCP address (`127.0.0.1` or `::1`).
    LoopbackHttp(SocketAddr),
    /// Per-session isolated STDIO bridge.
    StdioIsolated,
}

impl BrokerBindTarget {
    /// Creates an ephemeral `127.0.0.1:0` loopback binding safe for multi-window Zed.
    #[must_use]
    pub const fn ephemeral_loopback() -> Self {
        Self::LoopbackHttp(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
    }

    /// Validates that a requested socket address is strictly loopback.
    pub fn loopback(addr: SocketAddr) -> Result<Self, CoreError> {
        if !addr.ip().is_loopback() {
            return Err(CoreError::PermissionDenied(format!(
                "MCP broker refuses non-loopback address {addr}"
            )));
        }
        Ok(Self::LoopbackHttp(addr))
    }
}

/// Policy evaluator for MCP tool discovery and invocation.
#[derive(Debug, Clone)]
pub struct McpPolicyEvaluator {
    defaults: McpPermissions,
    explicit_grants: BTreeMap<String, PermissionDecision>,
}

impl McpPolicyEvaluator {
    /// Creates an evaluator from workspace MCP permission defaults.
    #[must_use]
    pub fn new(defaults: McpPermissions) -> Self {
        Self {
            defaults,
            explicit_grants: BTreeMap::new(),
        }
    }

    /// Records an explicit policy decision for a concrete tool name.
    pub fn set_tool_policy(&mut self, tool_name: impl Into<String>, decision: PermissionDecision) {
        self.explicit_grants.insert(tool_name.into(), decision);
    }

    /// Evaluates the effective permission for invoking `target_tool`.
    ///
    /// Progressive wrappers (`nex0_call_tool`) delegate directly to the
    /// underlying target tool and can never convert a denied or unknown tool
    /// into an allowed action.
    #[must_use]
    pub fn evaluate_call(
        &self,
        target_tool: &str,
        is_sensitive: bool,
        touches_external_resource: bool,
        runtime_decision: PermissionDecision,
    ) -> PermissionDecision {
        let base = self
            .explicit_grants
            .get(target_tool)
            .copied()
            .unwrap_or(self.defaults.unknown_tool);

        let mut effective = base.intersect(runtime_decision);
        if is_sensitive {
            effective = effective.intersect(self.defaults.sensitive_operation);
        }
        if touches_external_resource {
            effective = effective.intersect(self.defaults.external_resource);
        }
        effective
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_loopback_broker_address() {
        let any_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 3001);
        assert!(BrokerBindTarget::loopback(any_addr).is_err());

        let local_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        assert!(BrokerBindTarget::loopback(local_addr).is_ok());
    }

    #[test]
    fn mcp_policy_never_escalates_denied_or_external_tools() {
        let mut eval = McpPolicyEvaluator::new(McpPermissions::default());
        eval.set_tool_policy("context7_query", PermissionDecision::Allow);
        eval.set_tool_policy("pg_drop_table", PermissionDecision::Deny);

        assert_eq!(
            eval.evaluate_call("context7_query", false, false, PermissionDecision::Allow),
            PermissionDecision::Allow
        );
        assert_eq!(
            eval.evaluate_call("context7_query", false, true, PermissionDecision::Allow),
            PermissionDecision::Ask
        );
        assert_eq!(
            eval.evaluate_call("pg_drop_table", false, false, PermissionDecision::Allow),
            PermissionDecision::Deny
        );
        assert_eq!(
            eval.evaluate_call("unknown_tool", false, false, PermissionDecision::Allow),
            PermissionDecision::Ask
        );
    }
}
