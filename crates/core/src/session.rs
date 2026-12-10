// SPDX-License-Identifier: Apache-2.0

//! Shared Session Engine domain types: identifiers, append-only events,
//! conservative checkpoints, turn states, and handoff envelopes.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

fn validate_identifier(kind: &'static str, value: &str) -> Result<String, CoreError> {
    if value.is_empty() {
        return Err(CoreError::InvalidIdentifier {
            kind,
            reason: "must not be empty",
        });
    }
    if value.len() > 128 {
        return Err(CoreError::InvalidIdentifier {
            kind,
            reason: "must not exceed 128 bytes",
        });
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        return Err(CoreError::InvalidIdentifier {
            kind,
            reason: "contains disallowed characters",
        });
    }
    Ok(value.to_owned())
}

/// Stable logical session identifier owned by `kat0-nex0`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionId(String);

impl SessionId {
    /// Creates a validated `SessionId`.
    pub fn new(value: impl AsRef<str>) -> Result<Self, CoreError> {
        validate_identifier("SessionId", value.as_ref()).map(Self)
    }

    /// Returns the inner string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for an external runtime adapter (for example `codex`, `antigravity`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RuntimeId(String);

impl RuntimeId {
    /// Creates a validated `RuntimeId`.
    pub fn new(value: impl AsRef<str>) -> Result<Self, CoreError> {
        validate_identifier("RuntimeId", value.as_ref()).map(Self)
    }

    /// Returns the inner string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RuntimeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for a single conversational turn within a logical session.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TurnId(String);

impl TurnId {
    /// Creates a validated `TurnId`.
    pub fn new(value: impl AsRef<str>) -> Result<Self, CoreError> {
        validate_identifier("TurnId", value.as_ref()).map(Self)
    }

    /// Returns the inner string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Monotonic event sequence number inside a logical session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventId(pub u64);

/// Hex-encoded BLAKE3 digest used for deduplication and integrity checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContentHash(String);

impl ContentHash {
    /// Computes the deterministic BLAKE3 digest of `content`.
    #[must_use]
    pub fn from_bytes(content: &[u8]) -> Self {
        Self(blake3::hash(content).to_hex().to_string())
    }

    /// Reconstructs a `ContentHash` from a stored hex string.
    pub fn from_hex(hex: impl Into<String>) -> Result<Self, CoreError> {
        let hex = hex.into();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CoreError::InvalidIdentifier {
                kind: "ContentHash",
                reason: "must be a 64-character hex string",
            });
        }
        Ok(Self(hex))
    }

    /// Returns the hex string representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Structural classification of an observable event in the Event Store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// Direct user prompt or constraint.
    UserPrompt,
    /// Assistant narrative response.
    AssistantMessage,
    /// Structured task/plan update emitted by a runtime.
    PlanUpdate,
    /// Observable tool invocation request.
    ToolCall,
    /// Observable tool execution output.
    ToolResult,
    /// Workspace diff or external edit snapshot.
    WorkspaceDiff,
    /// Internal handoff envelope delivered when switching runtimes.
    Handoff,
    /// Permission approval, denial, or revocation record.
    PermissionDecision,
}

impl EventKind {
    /// Structural default criticality (without requiring an LLM classifier).
    ///
    /// User prompts, plans, diffs, tool calls, handoffs, and permission
    /// decisions are always protected from lossy compression.
    #[must_use]
    pub const fn default_criticality(self) -> Criticality {
        match self {
            Self::UserPrompt
            | Self::PlanUpdate
            | Self::ToolCall
            | Self::WorkspaceDiff
            | Self::Handoff
            | Self::PermissionDecision => Criticality::Critical,
            Self::AssistantMessage | Self::ToolResult => Criticality::Compressible,
        }
    }

    /// Stable wire/database string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserPrompt => "user_prompt",
            Self::AssistantMessage => "assistant_message",
            Self::PlanUpdate => "plan_update",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
            Self::WorkspaceDiff => "workspace_diff",
            Self::Handoff => "handoff",
            Self::PermissionDecision => "permission_decision",
        }
    }

    /// Parses a stored database tag back into an `EventKind`.
    pub fn parse(value: &str) -> Result<Self, CoreError> {
        match value {
            "user_prompt" => Ok(Self::UserPrompt),
            "assistant_message" => Ok(Self::AssistantMessage),
            "plan_update" => Ok(Self::PlanUpdate),
            "tool_call" => Ok(Self::ToolCall),
            "tool_result" => Ok(Self::ToolResult),
            "workspace_diff" => Ok(Self::WorkspaceDiff),
            "handoff" => Ok(Self::Handoff),
            "permission_decision" => Ok(Self::PermissionDecision),
            _ => Err(CoreError::InvalidIdentifier {
                kind: "EventKind",
                reason: "unknown event kind",
            }),
        }
    }
}

/// Whether an event must remain verbatim or may be lossily compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Criticality {
    /// Must never undergo lossy compression.
    Critical,
    /// Eligible for local extractive compression or excerpting.
    Compressible,
}

impl Criticality {
    /// Stable database string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::Compressible => "compressible",
        }
    }

    /// Parses a stored criticality tag.
    pub fn parse(value: &str) -> Result<Self, CoreError> {
        match value {
            "critical" => Ok(Self::Critical),
            "compressible" => Ok(Self::Compressible),
            _ => Err(CoreError::InvalidIdentifier {
                kind: "Criticality",
                reason: "unknown criticality",
            }),
        }
    }
}

/// Lifecycle state of an active or finished turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    /// Turn is actively executing on a runtime.
    Running,
    /// Turn completed and was confirmed by the runtime.
    Completed,
    /// Turn was explicitly cancelled before completion.
    Cancelled,
    /// Turn terminated with a known error prior to side effects.
    Failed,
    /// Outcome or external side effects could not be confirmed.
    Uncertain,
}

impl TurnState {
    /// Conservative rule: only confirmed completed turns advance a checkpoint.
    #[must_use]
    pub const fn may_advance_checkpoint(self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Safety rule: never automatically retry turns with uncertain side effects.
    #[must_use]
    pub const fn may_auto_retry(self) -> bool {
        matches!(self, Self::Failed)
    }
}

/// An append-only observable event stored in a logical session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEvent {
    /// Monotonic identifier assigned by the store.
    pub event_id: EventId,
    /// Logical session this event belongs to.
    pub session_id: SessionId,
    /// Turn identifier that produced this event.
    pub turn_id: TurnId,
    /// Runtime that emitted or received this event.
    pub runtime_id: RuntimeId,
    /// Structural event kind.
    pub kind: EventKind,
    /// Protection level against lossy compression.
    pub criticality: Criticality,
    /// Deterministic BLAKE3 digest of `content`.
    pub content_hash: ContentHash,
    /// Redacted observable payload.
    pub content: String,
    /// Event timestamp in Unix epoch milliseconds.
    pub created_at_ms: i64,
}

/// Last event confirmed as delivered to a specific native runtime session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Logical session identifier.
    pub session_id: SessionId,
    /// Target runtime identifier.
    pub runtime_id: RuntimeId,
    /// Last confirmed event sequence number.
    pub last_confirmed_event_id: EventId,
    /// Update timestamp in Unix epoch milliseconds.
    pub updated_at_ms: i64,
}

/// Bounded token budget for building handoff packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenBudget {
    max_tokens: usize,
}

impl TokenBudget {
    /// Creates a validated non-zero token budget.
    pub fn new(max_tokens: usize) -> Result<Self, CoreError> {
        if max_tokens == 0 {
            return Err(CoreError::InvalidConfig(
                "max_handoff_tokens must be greater than zero".to_owned(),
            ));
        }
        Ok(Self { max_tokens })
    }

    /// Returns the configured upper bound in estimated tokens.
    #[must_use]
    pub const fn max_tokens(self) -> usize {
        self.max_tokens
    }
}

/// A rendered handoff package prepared for a target runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffPackage {
    /// Logical session being transferred.
    pub session_id: SessionId,
    /// Destination runtime receiving the handoff.
    pub target_runtime: RuntimeId,
    /// Last event included in this handoff.
    pub through_event_id: Option<EventId>,
    /// Delimited handoff payload (never echoed as a user chat message).
    pub rendered: String,
    /// Estimated token count before compression.
    pub estimated_original_tokens: usize,
    /// Estimated token count after optimization.
    pub estimated_final_tokens: usize,
    /// Number of duplicate non-critical events skipped via `blake3`.
    pub deduplicated_events: usize,
    /// Whether the compressor failed and safe uncompressed fallback was used.
    pub used_fallback: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_state_enforces_conservative_rules() {
        assert!(TurnState::Completed.may_advance_checkpoint());
        assert!(!TurnState::Uncertain.may_advance_checkpoint());
        assert!(!TurnState::Cancelled.may_advance_checkpoint());
        assert!(!TurnState::Uncertain.may_auto_retry());
        assert!(TurnState::Failed.may_auto_retry());
    }

    #[test]
    fn event_kind_protects_critical_content_by_default() {
        assert_eq!(
            EventKind::UserPrompt.default_criticality(),
            Criticality::Critical
        );
        assert_eq!(
            EventKind::WorkspaceDiff.default_criticality(),
            Criticality::Critical
        );
        assert_eq!(
            EventKind::AssistantMessage.default_criticality(),
            Criticality::Compressible
        );
    }

    #[test]
    fn rejects_invalid_identifiers() {
        assert!(SessionId::new("").is_err());
        assert!(SessionId::new("bad/path/../id").is_err());
        assert!(SessionId::new("shared-session-001").is_ok());
    }
}
