// SPDX-License-Identifier: Apache-2.0

//! Dependency-inversion traits separating pure domain logic from I/O backends.

use secrecy::SecretString;

use crate::error::CoreError;
use crate::permissions::{CanonicalWorkspaceRoot, TrustScope, WorkspaceTrustRecord};
use crate::runtime::{CachedCatalogRecord, NativeSessionHandle};
use crate::session::{Checkpoint, EventId, RuntimeId, SessionEvent, SessionId, TokenBudget};

/// Input payload used to append a new event into a logical session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewSessionEvent {
    /// Logical session identifier.
    pub session_id: SessionId,
    /// Turn identifier.
    pub turn_id: crate::session::TurnId,
    /// Runtime that produced or observed the event.
    pub runtime_id: RuntimeId,
    /// Structural event kind.
    pub kind: crate::session::EventKind,
    /// Protection level against lossy compression.
    pub criticality: crate::session::Criticality,
    /// Redacted textual content.
    pub content: String,
    /// Event timestamp in Unix epoch milliseconds.
    pub created_at_ms: i64,
}

/// Persistence boundary for logical sessions, checkpoints, and workspace trust.
pub trait SessionStore {
    /// Ensures a logical session exists in storage.
    fn ensure_session(
        &self,
        session_id: &SessionId,
        workspace_root: Option<&CanonicalWorkspaceRoot>,
        created_at_ms: i64,
    ) -> Result<(), CoreError>;

    /// Lists all logical session identifiers stored locally.
    fn list_sessions(&self) -> Result<Vec<SessionId>, CoreError>;

    /// Appends an event and returns the persisted event with its monotonic `EventId`.
    fn append_event(&self, event: &NewSessionEvent) -> Result<SessionEvent, CoreError>;

    /// Returns all events in `session_id` strictly after `after_event_id`.
    fn list_events_after(
        &self,
        session_id: &SessionId,
        after_event_id: Option<EventId>,
    ) -> Result<Vec<SessionEvent>, CoreError>;

    /// Searches events within `session_id` using full-text matching.
    fn search_events(
        &self,
        session_id: &SessionId,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SessionEvent>, CoreError>;

    /// Fetches the last confirmed checkpoint for `(session_id, runtime_id)`.
    fn get_checkpoint(
        &self,
        session_id: &SessionId,
        runtime_id: &RuntimeId,
    ) -> Result<Option<Checkpoint>, CoreError>;

    /// Advances the confirmed checkpoint for `(session_id, runtime_id)`.
    fn set_checkpoint(&self, checkpoint: &Checkpoint) -> Result<(), CoreError>;

    /// Persists or updates workspace trust (stored separately from LLM context).
    fn set_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
        scope: TrustScope,
        updated_at_ms: i64,
    ) -> Result<(), CoreError>;

    /// Returns the trust record for `workspace_root`, if present.
    fn get_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
    ) -> Result<Option<WorkspaceTrustRecord>, CoreError>;

    /// Lists all persisted workspace trust records.
    fn list_workspace_trusts(&self) -> Result<Vec<WorkspaceTrustRecord>, CoreError>;

    /// Revokes persisted trust for `workspace_root`, returning `true` if a record existed.
    fn revoke_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
    ) -> Result<bool, CoreError>;

    /// Fetches a cached model catalog entry for `runtime_id`, if present.
    fn get_cached_catalog(
        &self,
        runtime_id: &RuntimeId,
    ) -> Result<Option<CachedCatalogRecord>, CoreError>;

    /// Upserts a cached model catalog entry for a runtime.
    fn put_cached_catalog(&self, record: &CachedCatalogRecord) -> Result<(), CoreError>;

    /// Persists or updates the mapping from a logical session to a native runtime session.
    fn upsert_runtime_session(
        &self,
        session_id: &SessionId,
        handle: &NativeSessionHandle,
        status: &str,
        updated_at_ms: i64,
    ) -> Result<(), CoreError>;

    /// Fetches the mapped native session handle for `(session_id, runtime_id)`.
    fn get_runtime_session(
        &self,
        session_id: &SessionId,
        runtime_id: &RuntimeId,
    ) -> Result<Option<NativeSessionHandle>, CoreError>;
}

/// Local prompt compression boundary (for LLMLingua-2 or baseline no-op).
pub trait PromptCompressor {
    /// Compresses non-critical narrative `text` toward `budget`.
    fn compress(&self, text: &str, budget: TokenBudget) -> Result<String, CoreError>;
}

/// Credential resolution boundary for MCPHub tokens.
pub trait CredentialProvider {
    /// Resolves a secret token by logical key without exposing it in logs.
    fn resolve(&self, key: &str) -> Result<SecretString, CoreError>;

    /// Returns `true` if the credential is currently available without exposing its value.
    fn is_available(&self, key: &str) -> bool;
}
