// SPDX-License-Identifier: AGPL-3.0-only

//! Centralized secret redaction with longest-first masking, opaque `Debug`,
//! and bounded protocol wire tracing (`--trace-wire`).

use std::fmt;
use std::sync::Arc;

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

    /// Returns the byte length of the longest registered secret (`0` if empty).
    #[must_use]
    pub fn max_secret_len(&self) -> usize {
        self.secrets
            .first()
            .map_or(0, |secret| secret.expose_secret().len())
    }
}

/// Stateful streaming redactor with a bounded overlap window (`max_secret_len - 1`
/// bytes) preventing registered secrets split across chunk boundaries from
/// leaking unredacted.
pub struct StreamingRedactor {
    redactor: SecretRedactor,
    pending: String,
    overlap_bytes: usize,
}

impl StreamingRedactor {
    /// Creates a new [`StreamingRedactor`] backed by `redactor`.
    #[must_use]
    pub fn new(redactor: SecretRedactor) -> Self {
        let overlap_bytes = redactor.max_secret_len().saturating_sub(1);
        Self {
            redactor,
            pending: String::new(),
            overlap_bytes,
        }
    }

    /// Feeds the next UTF-8 text chunk and returns the guaranteed-safe redacted
    /// prefix ready for immediate emission, retaining at most `max_secret_len - 1`
    /// trailing bytes (aligned to a UTF-8 char boundary) for overlap matching.
    #[must_use]
    pub fn push_chunk(&mut self, chunk: &str) -> String {
        if chunk.is_empty() {
            return String::new();
        }
        if self.overlap_bytes == 0 {
            return self.redactor.redact(chunk);
        }

        self.pending.push_str(chunk);
        let redacted = self.redactor.redact(&self.pending);
        if redacted.len() <= self.overlap_bytes {
            self.pending = redacted;
            return String::new();
        }

        let mut cut = redacted.len() - self.overlap_bytes;
        while cut > 0 && !redacted.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit = redacted[..cut].to_owned();
        self.pending = redacted[cut..].to_owned();
        emit
    }

    /// Flushes and redacts any remaining buffered overlap bytes at end-of-stream.
    #[must_use]
    pub fn finish(mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let remaining = std::mem::take(&mut self.pending);
        self.redactor.redact(&remaining)
    }
}

impl fmt::Debug for StreamingRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamingRedactor")
            .field("overlap_bytes", &self.overlap_bytes)
            .field("pending_len", &self.pending.len())
            .finish()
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

/// Optional structured sink receiving already-redacted protocol frames and
/// child `stderr` lines for opt-in two-hop traffic inspection (`--debug-log`).
pub trait WireTraceSink: Send + Sync {
    /// Records a single redacted frame or child diagnostic line.
    fn record_frame(&self, channel: &str, direction: WireDirection, payload: &str);
}

/// Pure, secret-redacting wire tracer with UTF-8-safe bounded truncation and
/// optional structured `--debug-log` sink.
///
/// Secrets are always masked **before** truncation so a split token suffix can
/// never escape redaction.
#[derive(Clone)]
pub struct WireTracer {
    enabled: bool,
    max_line_bytes: usize,
    redactor: SecretRedactor,
    sink: Option<Arc<dyn WireTraceSink>>,
}

impl fmt::Debug for WireTracer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WireTracer")
            .field("enabled", &self.enabled)
            .field("max_line_bytes", &self.max_line_bytes)
            .field("redactor", &self.redactor)
            .field("has_sink", &self.sink.is_some())
            .finish()
    }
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
            sink: None,
        })
    }

    /// Attaches an optional [`WireTraceSink`] (used by opt-in `--debug-log`).
    #[must_use]
    pub fn with_sink(mut self, sink: Arc<dyn WireTraceSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Returns whether stderr `--trace-wire` printing is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns whether a structured `--debug-log` sink is attached.
    #[must_use]
    pub fn has_sink(&self) -> bool {
        self.sink.is_some()
    }

    /// Redacts registered secrets from diagnostic text (for example child `stderr`).
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        self.redactor.redact(input)
    }

    /// Records a redacted child `stderr` diagnostic line to the attached sink,
    /// if any.
    pub fn record_stderr(&self, channel: &str, raw_line: &str) {
        if let Some(sink) = &self.sink {
            let redacted = self.redactor.redact(raw_line);
            sink.record_frame(channel, WireDirection::Inbound, &redacted);
        }
    }

    /// Formats a single redacted, single-line diagnostic wire trace entry and
    /// forwards the redacted payload to any attached [`WireTraceSink`].
    ///
    /// Returns `None` when stderr `--trace-wire` printing is disabled.
    #[must_use]
    pub fn format_frame(
        &self,
        channel: &str,
        direction: WireDirection,
        payload: &str,
    ) -> Option<String> {
        if !self.enabled && self.sink.is_none() {
            return None;
        }
        let redacted = self.redactor.redact(payload);
        if let Some(sink) = &self.sink {
            sink.record_frame(channel, direction, &redacted);
        }
        if !self.enabled {
            return None;
        }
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

    #[test]
    fn streaming_redactor_masks_secrets_split_at_every_possible_boundary_and_utf8() {
        let secret = "sk-live-secret-token-987654";
        let mut base = SecretRedactor::new();
        base.register(SecretString::from(secret.to_owned()));
        base.register(SecretString::from("short-tok".to_owned()));

        let full_payload = format!("prefix áéíóú 🚀 {secret} middle short-tok 漢字 suffix");

        // Test splitting at every valid UTF-8 character boundary of the payload.
        for (split_idx, _) in full_payload.char_indices() {
            let mut stream = StreamingRedactor::new(base.clone());
            let mut out = String::new();
            out.push_str(&stream.push_chunk(&full_payload[..split_idx]));
            out.push_str(&stream.push_chunk(&full_payload[split_idx..]));
            out.push_str(&stream.finish());
            assert_eq!(
                out, "prefix áéíóú 🚀 [REDACTED] middle [REDACTED] 漢字 suffix",
                "failed at split_idx={split_idx}"
            );
            assert!(!out.contains(secret));
            assert!(!out.contains("short-tok"));
        }

        // Test 1-char-at-a-time streaming (worst-case fragmentation).
        let mut char_stream = StreamingRedactor::new(base.clone());
        let mut char_out = String::new();
        for ch in full_payload.chars() {
            let mut buf = [0_u8; 4];
            let s = ch.encode_utf8(&mut buf);
            char_out.push_str(&char_stream.push_chunk(s));
        }
        char_out.push_str(&char_stream.finish());
        assert_eq!(
            char_out,
            "prefix áéíóú 🚀 [REDACTED] middle [REDACTED] 漢字 suffix"
        );

        // Debug representation must stay opaque.
        let dbg_str = format!("{:?}", StreamingRedactor::new(base));
        assert!(!dbg_str.contains(secret));
    }
}
