// SPDX-License-Identifier: AGPL-3.0-only

//! Typed domain errors for `kat0-nex0`.

use thiserror::Error;

/// Unified error type for pure domain validation and trait boundaries.
#[derive(Debug, Error)]
pub enum CoreError {
    /// An identifier or value violated structural invariants.
    #[error("invalid identifier for {kind}: {reason}")]
    InvalidIdentifier {
        /// Logical name of the identifier type.
        kind: &'static str,
        /// Explanation of why validation failed.
        reason: &'static str,
    },

    /// Configuration file parsing or validation failed.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// A workspace or filesystem path violated canonical safety rules.
    #[error("invalid path: {0}")]
    InvalidPath(String),

    /// An operation was blocked by effective workspace or MCP policy.
    #[error("permission denied: {0}")]
    PermissionDenied(String),

    /// Context or message size exceeded configured limits.
    #[error("budget exceeded: requested {requested} > limit {limit}")]
    BudgetExceeded {
        /// Requested size (tokens or bytes).
        requested: usize,
        /// Configured upper bound.
        limit: usize,
    },

    /// Persistence layer failure.
    #[error("storage error: {0}")]
    Storage(String),

    /// Compression backend failure.
    #[error("compression error: {0}")]
    Compression(String),

    /// Credential lookup failure (never contains secret values).
    #[error("credential error: {0}")]
    Credential(String),

    /// External runtime failure.
    #[error("runtime error: {0}")]
    Runtime(String),

    /// Native session/thread expired or was lost by the external runtime prior to execution.
    #[error("native runtime session lost: {0}")]
    NativeSessionLost(String),
}
