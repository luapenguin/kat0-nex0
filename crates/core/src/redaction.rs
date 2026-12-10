// SPDX-License-Identifier: AGPL-3.0-only

//! Centralized secret redaction with longest-first masking, opaque `Debug`,
//! and bounded protocol wire tracing (`--trace-wire`).

use std::fmt;

use secrecy::{ExposeSecret, SecretString};

use crate::error::CoreError;

/// Redactor that masks registered secrets before persistence, logging, or handoff.
#[derive(Clone, Default)]
pub struct SecretRedactor {
    secrets: Vec<SecretString>,
}

impl SecretRedactor {
    /// Creates an empty redactor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            secrets: Vec::new(),
        }
    }

    /// Registers a secret value for masking.
    ///
    /// Secrets are sorted longest-first so shorter substrings never partially
    /// corrupt longer tokens during replacement.
    pub fn register(&mut self, secret: SecretString) {
        if secret.expose_secret().is_empty() {
            return;
        }
        self.secrets.push(secret);
        self.secrets
            .sort_by_key(|secret| std::cmp::Reverse(secret.expose_secret().len()));
    }

    /// Replaces all registered secrets found in `input` with `[REDACTED]`.
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        let mut output = input.to_owned();
        for secret in &self.secrets {
            let needle = secret.expose_secret();
            if !needle.is_empty() && output.contains(needle) {
                output = output.replace(needle, "[REDACTED]");
            }
        }
        output
    }
}

impl fmt::Debug for SecretRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretRedactor")
            .field("registered_count", &self.secrets.len())
            .finish()
    }
}

/// Direction of an observed JSON-RPC / ACP / MCP wire frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireDirection {
    /// Inbound frame received from an editor or external runtime.
    Inbound,
    /// Outbound frame transmitted to an editor or external runtime.
    Outbound,
}

impl WireDirection {
    const fn arrow(self) -> &'static str {
        match self {
            Self::Inbound => "<-",
            Self::Outbound => "->",
        }
    }
}

/// Pure, secret-redacting wire tracer with UTF-8-safe bounded truncation.
///
/// Secrets are always masked **before** truncation so a split token suffix can
/// never escape redaction.
#[derive(Debug, Clone)]
pub struct WireTracer {
    enabled: bool,
    max_line_bytes: usize,
    redactor: SecretRedactor,
}

impl WireTracer {
    /// Creates a new `WireTracer` with a strictly positive line budget.
    pub fn new(
        enabled: bool,
        max_line_bytes: usize,
        redactor: SecretRedactor,
    ) -> Result<Self, CoreError> {
        if max_line_bytes == 0 {
            return Err(CoreError::InvalidConfig(
                "max_trace_line_bytes must be > 0".to_owned(),
            ));
        }
        Ok(Self {
            enabled,
            max_line_bytes,
            redactor,
        })
    }

    /// Returns whether wire tracing is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Redacts registered secrets from diagnostic text (for example child `stderr`).
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        self.redactor.redact(input)
    }

    /// Formats a single redacted, single-line diagnostic wire trace entry.
    ///
    /// Returns `None` when tracing is disabled.
    #[must_use]
    pub fn format_frame(
        &self,
        channel: &str,
        direction: WireDirection,
        payload: &str,
    ) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let redacted = self.redactor.redact(payload);
        let single_line = redacted.replace('\r', "\\r").replace('\n', "\\n");
        let bounded = truncate_utf8(&single_line, self.max_line_bytes);
        Some(format!("[wire:{channel}] {} {bounded}", direction.arrow()))
    }
}

fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...[truncated]", &input[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_longest_secret_first_and_hides_debug() {
        let mut redactor = SecretRedactor::new();
        redactor.register(SecretString::from("abc"));
        redactor.register(SecretString::from("abcdef-secret-token"));

        let sanitized = redactor.redact("Authorization: Bearer abcdef-secret-token and abc");
        assert_eq!(sanitized, "Authorization: Bearer [REDACTED] and [REDACTED]");

        let debug_repr = format!("{redactor:?}");
        assert!(!debug_repr.contains("abcdef"));
        assert!(!debug_repr.contains("abc"));
    }

    #[test]
    fn wire_tracer_redacts_before_truncation_and_neutralizes_newlines()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut redactor = SecretRedactor::new();
        redactor.register(SecretString::from("super-secret-mcphub-token"));

        let disabled = WireTracer::new(false, 64, redactor.clone())?;
        assert!(!disabled.is_enabled());
        assert!(
            disabled
                .format_frame("acp", WireDirection::Inbound, "hello")
                .is_none()
        );

        let enabled = WireTracer::new(true, 24, redactor)?;
        let line = enabled
            .format_frame(
                "acp",
                WireDirection::Outbound,
                "Auth: super-secret-mcphub-token\nacción rápida",
            )
            .ok_or("expected trace line")?;
        assert!(!line.contains("super-secret"));
        assert!(line.contains("[REDACTED]"));
        assert!(!line.contains('\n'));
        assert!(line.ends_with("...[truncated]"));
        assert!(WireTracer::new(true, 0, SecretRedactor::new()).is_err());
        Ok(())
    }
}
