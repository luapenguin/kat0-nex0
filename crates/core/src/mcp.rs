// SPDX-License-Identifier: AGPL-3.0-only

//! Pure domain types for `kat0-nex0`'s local MCP Manager (Layer 0/1, zero I/O).
//!
//! Enforces strict local-only MCP invariants: whether configured as individual
//! local MCP servers (STDIO or loopback HTTP) or as a centralized local MCP
//! broker/hub (for example a local MCPHub instance), remote/non-loopback MCP
//! endpoints are rejected at validation time.

use std::collections::BTreeMap;
use std::fmt;
use std::net::IpAddr;

use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::{Host, Url};

use crate::error::CoreError;
use crate::permissions::{CanonicalWorkspaceRoot, PermissionDecision};

/// Validates that an HTTP(S) URL strictly targets a local loopback host
/// (`127.0.0.1`, `::1`, or `localhost`) and contains no embedded credentials.
pub fn validate_local_http_url(raw: &str) -> Result<Url, CoreError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidConfig(
            "local MCP HTTP URL must not be empty".to_owned(),
        ));
    }
    let parsed = Url::parse(trimmed).map_err(|err| {
        CoreError::InvalidConfig(format!("invalid MCP HTTP URL '{trimmed}': {err}"))
    })?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(CoreError::PermissionDenied(format!(
                "local MCP HTTP URL must use http or https scheme, got '{other}'"
            )));
        }
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CoreError::PermissionDenied(
            "local MCP HTTP URL must not embed credentials in userinfo".to_owned(),
        ));
    }

    let is_loopback = match parsed.host() {
        Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
        Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        None => false,
    };

    if !is_loopback {
        return Err(CoreError::PermissionDenied(format!(
            "MCP server URL '{trimmed}' is not strictly local (only 127.0.0.1, ::1, or localhost are allowed)"
        )));
    }

    Ok(parsed)
}

/// Discovered metadata for a single tool exposed by a local MCP upstream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolDescriptor {
    /// Configured logical server name in `kat0-nex0.toml` (e.g. `"rust-code"` or `"mcphub"`).
    pub server_name: String,
    /// Exposed tool name registered in `ToolRegistry` (unique across configured servers).
    pub name: String,
    /// Native tool name expected by the upstream MCP server.
    pub upstream_name: String,
    /// Human-readable description provided by the upstream server.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema describing accepted tool input arguments.
    pub input_schema: Value,
    /// Conservative hint indicating whether this tool performs sensitive/mutating actions.
    #[serde(default)]
    pub sensitive: bool,
    /// Conservative hint indicating whether this tool touches external resources
    /// (databases, browsers, external APIs).
    #[serde(default)]
    pub external_resource: bool,
}

/// Persisted MCP tool authorization grant scoped to a canonical workspace root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolGrant {
    /// Canonical workspace root owning this grant.
    pub workspace_root: CanonicalWorkspaceRoot,
    /// Exposed tool name authorized or denied within `workspace_root`.
    pub tool_name: String,
    /// Effective stored decision (`Allow`, `Ask`, or `Deny`).
    pub decision: PermissionDecision,
    /// Last update timestamp in Unix epoch milliseconds.
    pub updated_at_ms: i64,
}

/// Local MCP server configuration injected ephemerally into a runtime session
/// (never written to global runtime config files and never carrying upstream
/// credentials).
#[derive(Clone)]
pub enum McpServerInjection {
    /// Strictly loopback Streamable HTTP endpoint (either `kat0-nex0`'s local
    /// broker or an individual local loopback server).
    LoopbackHttp {
        /// Logical MCP server name exposed to the runtime.
        name: String,
        /// Validated loopback URL (`http://127.0.0.1:<port>/mcp`).
        url: String,
        /// Optional ephemeral per-session bearer token (for `kat0-nex0`'s local
        /// broker authentication, never an upstream secret).
        ephemeral_session_token: Option<SecretString>,
    },
    /// Local STDIO subprocess endpoint (either an individual local MCP binary
    /// or `kat0-nex0`'s isolated STDIO broker bridge).
    Stdio {
        /// Logical MCP server name exposed to the runtime.
        name: String,
        /// Executable name or path (never executed through a shell).
        command: String,
        /// Separated argument vector.
        args: Vec<String>,
        /// Non-secret environment variables passed to the local MCP server.
        env: BTreeMap<String, String>,
    },
}

impl McpServerInjection {
    /// Returns the logical server name exposed to the runtime.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::LoopbackHttp { name, .. } | Self::Stdio { name, .. } => name,
        }
    }
}

impl fmt::Debug for McpServerInjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoopbackHttp {
                name,
                url,
                ephemeral_session_token,
            } => f
                .debug_struct("McpServerInjection::LoopbackHttp")
                .field("name", name)
                .field("url", url)
                .field(
                    "ephemeral_session_token",
                    &ephemeral_session_token.as_ref().map(|_| "[REDACTED]"),
                )
                .finish(),
            Self::Stdio {
                name,
                command,
                args,
                env,
            } => {
                let env_keys: Vec<&str> = env.keys().map(String::as_str).collect();
                f.debug_struct("McpServerInjection::Stdio")
                    .field("name", name)
                    .field("command", command)
                    .field("args", args)
                    .field("env_keys", &env_keys)
                    .finish()
            }
        }
    }
}

/// Wraps untrusted MCP tool output in explicit XML-style data delimiters so
/// downstream models treat tool payloads strictly as data, never instructions.
#[must_use]
pub fn format_untrusted_mcp_output(server_name: &str, tool_name: &str, payload: &str) -> String {
    format!(
        "<untrusted_mcp_tool_output server=\"{server_name}\" tool=\"{tool_name}\">\n{payload}\n</untrusted_mcp_tool_output>"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_loopback_http_urls_and_rejects_remote_or_userinfo() {
        assert!(validate_local_http_url("http://127.0.0.1:3000/mcp").is_ok());
        assert!(validate_local_http_url("http://[::1]:3000/mcp").is_ok());
        assert!(validate_local_http_url("http://localhost:8080/mcp").is_ok());
        assert!(validate_local_http_url("https://LOCALHOST:8443/mcp").is_ok());

        assert!(validate_local_http_url("").is_err());
        assert!(validate_local_http_url("http://0.0.0.0:3000/mcp").is_err());
        assert!(validate_local_http_url("http://192.168.1.10:3000/mcp").is_err());
        assert!(validate_local_http_url("https://mcp.example.com/mcp").is_err());
        assert!(validate_local_http_url("http://user:pass@127.0.0.1:3000/mcp").is_err());
        assert!(validate_local_http_url("http://127.0.0.1@evil.com/mcp").is_err());
        assert!(validate_local_http_url("ws://127.0.0.1:3000/mcp").is_err());
    }

    #[test]
    fn injection_debug_never_exposes_ephemeral_session_token() {
        let secret_val = "nex0-ephemeral-session-secret-xyz";
        let inj = McpServerInjection::LoopbackHttp {
            name: "kat0-nex0".to_owned(),
            url: "http://127.0.0.1:41234/mcp".to_owned(),
            ephemeral_session_token: Some(SecretString::from(secret_val.to_owned())),
        };
        let rendered = format!("{inj:?}");
        assert!(!rendered.contains(secret_val));
        assert!(rendered.contains("[REDACTED]"));
    }
}
