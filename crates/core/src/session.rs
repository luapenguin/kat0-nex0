// SPDX-License-Identifier: AGPL-3.0-only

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
    /// Effective model identifier active for this event, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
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

/// Lifecycle status of a tracked task inside a logical session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Not started yet.
    Pending,
    /// Actively being worked on.
    InProgress,
    /// Finished and verified.
    Completed,
    /// Waiting on a dependency or user input.
    Blocked,
}

impl TaskStatus {
    /// Stable database and handoff string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Blocked => "blocked",
        }
    }

    /// Parses a stored task status tag.
    pub fn parse(value: &str) -> Result<Self, CoreError> {
        match value {
            "pending" => Ok(Self::Pending),
            "in_progress" => Ok(Self::InProgress),
            "completed" => Ok(Self::Completed),
            "blocked" => Ok(Self::Blocked),
            _ => Err(CoreError::InvalidIdentifier {
                kind: "TaskStatus",
                reason: "unknown task status",
            }),
        }
    }
}

/// Structured task tracked across agent switches in `task_state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskItem {
    /// Unique task identifier within the logical session.
    pub task_id: String,
    /// Owning logical session identifier.
    pub session_id: SessionId,
    /// Human-readable task summary (always protected from lossy compression).
    pub title: String,
    /// Current task lifecycle state.
    pub status: TaskStatus,
    /// Last update timestamp in Unix epoch milliseconds.
    pub updated_at_ms: i64,
}

/// Lightweight workspace drift snapshot captured at turn boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceSnapshot {
    /// Monotonic snapshot row ID assigned by SQLite (`None` before persistence).
    pub snapshot_id: Option<u64>,
    /// Logical session identifier.
    pub session_id: SessionId,
    /// Turn boundary at which this snapshot was captured.
    pub turn_id: TurnId,
    /// Short Git `HEAD` commit hash, when inside a Git repository.
    pub git_head: Option<String>,
    /// Output of `git status --porcelain=v1` (or non-git indicator).
    pub git_status_summary: String,
    /// Output of `git diff --stat`.
    pub diff_stat: String,
    /// Deterministic BLAKE3 digest over `(git_head, git_status_summary, diff_stat)`.
    pub content_hash: ContentHash,
    /// Capture timestamp in Unix epoch milliseconds.
    pub recorded_at_ms: i64,
}

impl WorkspaceSnapshot {
    /// Constructs a [`WorkspaceSnapshot`] and computes its deterministic drift hash.
    #[must_use]
    pub fn new(
        session_id: SessionId,
        turn_id: TurnId,
        git_head: Option<String>,
        git_status_summary: String,
        diff_stat: String,
        recorded_at_ms: i64,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(git_head.as_deref().unwrap_or("").as_bytes());
        hasher.update(b"\0");
        hasher.update(git_status_summary.as_bytes());
        hasher.update(b"\0");
        hasher.update(diff_stat.as_bytes());
        let content_hash = ContentHash(hasher.finalize().to_hex().to_string());

        Self {
            snapshot_id: None,
            session_id,
            turn_id,
            git_head,
            git_status_summary,
            diff_stat,
            content_hash,
            recorded_at_ms,
        }
    }

    /// Formats a concise human- and model-readable summary for `<workspace_diff>`.
    #[must_use]
    pub fn render_summary(&self) -> String {
        let mut lines = Vec::new();
        if let Some(head) = &self.git_head {
            lines.push(format!("HEAD: {head}"));
        } else {
            lines.push("HEAD: (none)".to_owned());
        }
        if !self.git_status_summary.trim().is_empty() {
            lines.push(format!("status:\n{}", self.git_status_summary.trim_end()));
        } else {
            lines.push("status: clean".to_owned());
        }
        if !self.diff_stat.trim().is_empty() {
            lines.push(format!("diff_stat:\n{}", self.diff_stat.trim_end()));
        }
        lines.join("\n")
    }
}

/// Large spilled payload stored separately in `payload_blobs` and referenced by hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadBlob {
    /// BLAKE3 digest of `content_bytes`.
    pub blob_hash: ContentHash,
    /// Raw UTF-8 or binary payload bytes (already secret-redacted).
    pub content_bytes: Vec<u8>,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_ms: i64,
}

impl PayloadBlob {
    /// Creates a [`PayloadBlob`] computing its deterministic BLAKE3 hash.
    #[must_use]
    pub fn from_bytes(content_bytes: Vec<u8>, created_at_ms: i64) -> Self {
        let blob_hash = ContentHash::from_bytes(&content_bytes);
        Self {
            blob_hash,
            content_bytes,
            created_at_ms,
        }
    }
}

/// Reference to a spilled large output stored in `payload_blobs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutputRef {
    /// BLAKE3 digest key inside `payload_blobs`.
    pub blob_hash: ContentHash,
    /// Original byte size of the spilled output.
    pub byte_len: usize,
    /// Short redacted preview excerpt.
    pub preview: String,
}

/// Disaggregated, non-double-counted token savings attribution for a handoff.
///
/// Every bucket represents a disjoint reduction stage so their sum never
/// double-counts overlapping optimizations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenSavingsBreakdown {
    /// Estimated token count of naive full-history replay before optimization.
    pub baseline_full_history_tokens: usize,
    /// Tokens omitted because earlier events were already confirmed by checkpoint.
    pub checkpoint_saved_tokens: usize,
    /// Tokens eliminated by `blake3` deduplication of repeated non-critical events.
    pub dedup_saved_tokens: usize,
    /// Tokens saved by spilling oversized outputs to `payload_blobs` and selective FTS5.
    pub fts5_and_ref_saved_tokens: usize,
    /// Tokens saved by progressive MCP tool discovery relative to full schema injection.
    pub mcp_progressive_saved_tokens: usize,
    /// Net tokens eliminated by local prompt compression on eligible narrative.
    pub compression_saved_tokens: usize,
}

impl TokenSavingsBreakdown {
    /// Returns the total attributed savings across all disjoint stages, capped
    /// strictly at `baseline_full_history_tokens` to prevent double counting.
    #[must_use]
    pub fn total_attributed_saved_tokens(&self) -> usize {
        let raw_sum = self
            .checkpoint_saved_tokens
            .saturating_add(self.dedup_saved_tokens)
            .saturating_add(self.fts5_and_ref_saved_tokens)
            .saturating_add(self.mcp_progressive_saved_tokens)
            .saturating_add(self.compression_saved_tokens);
        if self.baseline_full_history_tokens == 0 {
            raw_sum
        } else {
            raw_sum.min(self.baseline_full_history_tokens)
        }
    }
}

/// Persisted telemetry record in SQLite `token_metrics`.
///
/// Strictly separates estimated handoff savings from real token usage reported
/// by each external runtime (never conflated with subscription quotas).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenMetricRecord {
    /// Monotonic SQLite row identifier, populated on read.
    pub metric_id: Option<u64>,
    /// Logical session identifier.
    pub session_id: SessionId,
    /// Runtime that executed the turn.
    pub runtime_id: RuntimeId,
    /// Effective model identifier confirmed for the turn, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Turn identifier.
    pub turn_id: TurnId,
    /// Estimated raw handoff bytes before optimization.
    pub estimated_original_bytes: usize,
    /// Estimated final handoff bytes after optimization.
    pub estimated_final_bytes: usize,
    /// Estimated token count before compression (delta input).
    pub estimated_original_tokens: usize,
    /// Estimated token count of final rendered handoff.
    pub estimated_final_tokens: usize,
    /// Disaggregated savings attribution without double counting.
    pub savings: TokenSavingsBreakdown,
    /// Real input tokens reported directly by the runtime (never estimated).
    pub real_input_tokens: Option<u64>,
    /// Real output tokens reported directly by the runtime (never estimated).
    pub real_output_tokens: Option<u64>,
    /// Elapsed local compression latency in milliseconds.
    pub compression_ms: u64,
    /// Optional process peak resident memory (RSS) in KiB observed on host.
    pub peak_rss_kb: Option<u64>,
    /// `true` when local compression failed/skipped and safe uncompressed fallback ran.
    pub used_fallback: bool,
    /// Compression backend label (`noop`, `llmlingua-2-local`, `llmlingua-reference`).
    pub compressor_backend: String,
    /// Timestamp in Unix epoch milliseconds.
    pub recorded_at_ms: i64,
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
    /// Estimated byte size before optimization.
    pub estimated_original_bytes: usize,
    /// Estimated byte size of final rendered handoff.
    pub estimated_final_bytes: usize,
    /// Estimated token count before compression.
    pub estimated_original_tokens: usize,
    /// Estimated token count after optimization.
    pub estimated_final_tokens: usize,
    /// Disaggregated savings attribution without double counting.
    pub savings: TokenSavingsBreakdown,
    /// Number of duplicate non-critical events skipped via `blake3`.
    pub deduplicated_events: usize,
    /// Elapsed compression latency in milliseconds.
    pub compression_ms: u64,
    /// Whether the compressor failed and safe uncompressed fallback was used.
    pub used_fallback: bool,
    /// `true` when rebuilt conservatively without relying on a prior checkpoint.
    pub reconstructed: bool,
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

    #[test]
    fn token_savings_breakdown_prevents_double_counting() {
        let breakdown = TokenSavingsBreakdown {
            baseline_full_history_tokens: 1_000,
            checkpoint_saved_tokens: 600,
            dedup_saved_tokens: 150,
            fts5_and_ref_saved_tokens: 100,
            mcp_progressive_saved_tokens: 50,
            compression_saved_tokens: 80,
        };
        assert_eq!(breakdown.total_attributed_saved_tokens(), 980);

        let capped = TokenSavingsBreakdown {
            baseline_full_history_tokens: 500,
            checkpoint_saved_tokens: 400,
            dedup_saved_tokens: 200,
            fts5_and_ref_saved_tokens: 0,
            mcp_progressive_saved_tokens: 0,
            compression_saved_tokens: 100,
        };
        assert_eq!(capped.total_attributed_saved_tokens(), 500);
    }

    #[test]
    fn session_event_and_token_metric_model_id_is_serde_backward_compatible()
    -> Result<(), Box<dyn std::error::Error>> {
        let ev = SessionEvent {
            event_id: EventId(7),
            session_id: SessionId::new("sess-m1")?,
            turn_id: TurnId::new("turn-1")?,
            runtime_id: RuntimeId::new("antigravity")?,
            model_id: Some("gemini-4-neon".to_owned()),
            kind: EventKind::AssistantMessage,
            criticality: Criticality::Compressible,
            content_hash: ContentHash::from_bytes(b"hello"),
            content: "hello".to_owned(),
            created_at_ms: 1_750_000_000_000,
        };
        let encoded = serde_json::to_string(&ev)?;
        assert!(encoded.contains("\"model_id\":\"gemini-4-neon\""));
        let decoded: SessionEvent = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, ev);

        // Legacy JSON without `model_id` must deserialize cleanly to `None`.
        let legacy_json = encoded.replace(",\"model_id\":\"gemini-4-neon\"", "");
        let legacy: SessionEvent = serde_json::from_str(&legacy_json)?;
        assert_eq!(legacy.model_id, None);
        Ok(())
    }
}
