// SPDX-License-Identifier: AGPL-3.0-only

//! Non-blocking async facade over [`SqliteStore`] using a dedicated OS worker
//! thread and a bounded `tokio::sync::mpsc` channel for backpressure.

use std::path::{Path, PathBuf};

use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::mcp::McpToolGrant;
use kat0_nex0_core::permissions::{
    CanonicalWorkspaceRoot, PermissionAuditRecord, TrustScope, WorkspaceTrustRecord,
};
use kat0_nex0_core::runtime::{BoxFuture, CachedCatalogRecord, NativeSessionHandle};
use kat0_nex0_core::session::{
    Checkpoint, ContentHash, EventId, OpaqueListCursor, PayloadBlob, RuntimeId,
    RuntimeSessionStatus, SessionEvent, SessionId, SessionListPage, SessionSummary, SessionTitle,
    TaskItem, TokenMetricRecord, WorkspaceSnapshot,
};
use kat0_nex0_core::traits::{
    CatalogCache, McpGrantStore, NewSessionEvent, SessionRecallStore, SessionStore,
};
use tokio::sync::{mpsc, oneshot};

use crate::sqlite::{SqliteStore, StoreHealth};

/// Upper bound on queued SQLite operations to provide explicit backpressure.
const WORKER_QUEUE_CAPACITY: usize = 256;

enum StoreCommand {
    HealthCheck {
        reply: oneshot::Sender<Result<StoreHealth, CoreError>>,
    },
    EnsureSession {
        session_id: SessionId,
        workspace_root: Option<CanonicalWorkspaceRoot>,
        created_at_ms: i64,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ListSessions {
        reply: oneshot::Sender<Result<Vec<SessionId>, CoreError>>,
    },
    ListSessionSummaries {
        workspace_filter: Option<CanonicalWorkspaceRoot>,
        cursor: Option<OpaqueListCursor>,
        limit: usize,
        reply: oneshot::Sender<Result<SessionListPage, CoreError>>,
    },
    GetSessionSummary {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Option<SessionSummary>, CoreError>>,
    },
    UpdateSessionTitle {
        session_id: SessionId,
        title: SessionTitle,
        updated_at_ms: i64,
        reply: oneshot::Sender<Result<bool, CoreError>>,
    },
    TouchSessionUpdatedAt {
        session_id: SessionId,
        updated_at_ms: i64,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ForkSession {
        source_session_id: SessionId,
        new_session_id: SessionId,
        up_to_event_id: Option<EventId>,
        new_workspace_root: Option<CanonicalWorkspaceRoot>,
        created_at_ms: i64,
        reply: oneshot::Sender<Result<usize, CoreError>>,
    },
    SetSessionParent {
        child_session_id: SessionId,
        parent_session_id: SessionId,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ListChildSessions {
        parent_session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<SessionId>, CoreError>>,
    },
    AppendEvent {
        event: NewSessionEvent,
        reply: oneshot::Sender<Result<SessionEvent, CoreError>>,
    },
    ListEventsAfter {
        session_id: SessionId,
        after_event_id: Option<EventId>,
        reply: oneshot::Sender<Result<Vec<SessionEvent>, CoreError>>,
    },
    SearchEvents {
        session_id: SessionId,
        query: String,
        limit: usize,
        max_event_id: Option<EventId>,
        reply: oneshot::Sender<Result<Vec<SessionEvent>, CoreError>>,
    },
    SessionReferencesBlob {
        session_id: SessionId,
        blob_hash: ContentHash,
        reply: oneshot::Sender<Result<bool, CoreError>>,
    },
    GetCheckpoint {
        session_id: SessionId,
        runtime_id: RuntimeId,
        reply: oneshot::Sender<Result<Option<Checkpoint>, CoreError>>,
    },
    SetCheckpoint {
        checkpoint: Checkpoint,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    SetWorkspaceTrust {
        workspace_root: CanonicalWorkspaceRoot,
        scope: TrustScope,
        updated_at_ms: i64,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    GetWorkspaceTrust {
        workspace_root: CanonicalWorkspaceRoot,
        reply: oneshot::Sender<Result<Option<WorkspaceTrustRecord>, CoreError>>,
    },
    ListWorkspaceTrusts {
        reply: oneshot::Sender<Result<Vec<WorkspaceTrustRecord>, CoreError>>,
    },
    RevokeWorkspaceTrust {
        workspace_root: CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
        reply: oneshot::Sender<Result<bool, CoreError>>,
    },
    GetCachedCatalog {
        runtime_id: RuntimeId,
        reply: oneshot::Sender<Result<Option<CachedCatalogRecord>, CoreError>>,
    },
    PutCachedCatalog {
        record: CachedCatalogRecord,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    UpsertRuntimeSession {
        session_id: SessionId,
        handle: NativeSessionHandle,
        status: RuntimeSessionStatus,
        updated_at_ms: i64,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    GetRuntimeSession {
        session_id: SessionId,
        runtime_id: RuntimeId,
        reply: oneshot::Sender<Result<Option<NativeSessionHandle>, CoreError>>,
    },
    ListRuntimeSessions {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<(NativeSessionHandle, RuntimeSessionStatus)>, CoreError>>,
    },
    ListCheckpoints {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<Checkpoint>, CoreError>>,
    },
    GetSessionWorkspace {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Option<CanonicalWorkspaceRoot>, CoreError>>,
    },
    UpsertTask {
        task: TaskItem,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ListTasks {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<TaskItem>, CoreError>>,
    },
    RecordWorkspaceSnapshot {
        snapshot: WorkspaceSnapshot,
        reply: oneshot::Sender<Result<WorkspaceSnapshot, CoreError>>,
    },
    LatestWorkspaceSnapshot {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Option<WorkspaceSnapshot>, CoreError>>,
    },
    PutPayloadBlob {
        blob: PayloadBlob,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    GetPayloadBlob {
        blob_hash: ContentHash,
        reply: oneshot::Sender<Result<Option<PayloadBlob>, CoreError>>,
    },
    SetMcpToolGrant {
        grant: McpToolGrant,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    GetMcpToolGrant {
        workspace_root: CanonicalWorkspaceRoot,
        tool_name: String,
        reply: oneshot::Sender<Result<Option<McpToolGrant>, CoreError>>,
    },
    ListMcpToolGrants {
        workspace_root: CanonicalWorkspaceRoot,
        reply: oneshot::Sender<Result<Vec<McpToolGrant>, CoreError>>,
    },
    RevokeMcpToolGrant {
        workspace_root: CanonicalWorkspaceRoot,
        tool_name: String,
        revoked_at_ms: i64,
        reply: oneshot::Sender<Result<bool, CoreError>>,
    },
    RevokeAllMcpToolGrants {
        workspace_root: CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
        reply: oneshot::Sender<Result<usize, CoreError>>,
    },
    RecordPermissionAudit {
        record: PermissionAuditRecord,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ListPermissionAudit {
        workspace_root: Option<CanonicalWorkspaceRoot>,
        limit: usize,
        reply: oneshot::Sender<Result<Vec<PermissionAuditRecord>, CoreError>>,
    },
    RecordTokenMetric {
        metric: TokenMetricRecord,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    ListTokenMetrics {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<TokenMetricRecord>, CoreError>>,
    },
}

/// Cloneable async handle to a dedicated SQLite worker thread.
///
/// Dropping all clones closes the bounded channel and shuts down the worker
/// thread cleanly without blocking the Tokio reactor.
#[derive(Debug, Clone)]
pub struct AsyncSqliteStore {
    tx: mpsc::Sender<StoreCommand>,
}

impl AsyncSqliteStore {
    /// Opens a file-backed SQLite store on a dedicated worker thread.
    pub async fn open(path: &Path) -> Result<Self, CoreError> {
        Self::spawn_worker(Some(path.to_path_buf())).await
    }

    /// Opens an in-memory SQLite store on a dedicated worker thread for tests.
    pub async fn open_in_memory() -> Result<Self, CoreError> {
        Self::spawn_worker(None).await
    }

    async fn spawn_worker(path: Option<PathBuf>) -> Result<Self, CoreError> {
        let (tx, mut rx) = mpsc::channel::<StoreCommand>(WORKER_QUEUE_CAPACITY);
        let (init_tx, init_rx) = oneshot::channel::<Result<(), CoreError>>();

        std::thread::Builder::new()
            .name("nex0-sqlite-worker".to_owned())
            .spawn(move || {
                let store = match path {
                    Some(ref db_path) => SqliteStore::open(db_path),
                    None => SqliteStore::open_in_memory(),
                };
                let store = match store {
                    Ok(store) => {
                        let _ = init_tx.send(Ok(()));
                        store
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Some(cmd) = rx.blocking_recv() {
                    dispatch_command(&store, cmd);
                }
            })
            .map_err(|err| {
                CoreError::Storage(format!("failed to spawn sqlite worker thread: {err}"))
            })?;

        init_rx.await.map_err(|_| {
            CoreError::Storage("sqlite worker exited during initialization".into())
        })??;

        Ok(Self { tx })
    }

    async fn request<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<Result<T, CoreError>>) -> StoreCommand,
    ) -> Result<T, CoreError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(build(reply_tx))
            .await
            .map_err(|_| CoreError::Storage("sqlite worker channel closed".to_owned()))?;
        reply_rx
            .await
            .map_err(|_| CoreError::Storage("sqlite worker dropped response".to_owned()))?
    }

    /// Runs a non-blocking health check on the underlying SQLite database.
    pub async fn health_check(&self) -> Result<StoreHealth, CoreError> {
        self.request(|reply| StoreCommand::HealthCheck { reply })
            .await
    }

    /// Ensures a logical session exists in storage.
    pub async fn ensure_session(
        &self,
        session_id: SessionId,
        workspace_root: Option<CanonicalWorkspaceRoot>,
        created_at_ms: i64,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::EnsureSession {
            session_id,
            workspace_root,
            created_at_ms,
            reply,
        })
        .await
    }

    /// Lists all logical sessions ordered newest-first.
    pub async fn list_sessions(&self) -> Result<Vec<SessionId>, CoreError> {
        self.request(|reply| StoreCommand::ListSessions { reply })
            .await
    }

    /// Appends an observable event into the append-only Event Store.
    pub async fn append_event(&self, event: NewSessionEvent) -> Result<SessionEvent, CoreError> {
        self.request(|reply| StoreCommand::AppendEvent { event, reply })
            .await
    }

    /// Lists all events in `session_id` strictly after `after_event_id`.
    pub async fn list_events_after(
        &self,
        session_id: SessionId,
        after_event_id: Option<EventId>,
    ) -> Result<Vec<SessionEvent>, CoreError> {
        self.request(|reply| StoreCommand::ListEventsAfter {
            session_id,
            after_event_id,
            reply,
        })
        .await
    }

    /// Searches session events using SQLite FTS5 (`porter unicode61`) with
    /// high-signal query extraction and composite BM25 + recency + event-kind ranking.
    pub async fn search_events(
        &self,
        session_id: SessionId,
        query: impl Into<String>,
        limit: usize,
        max_event_id: Option<EventId>,
    ) -> Result<Vec<SessionEvent>, CoreError> {
        let query = query.into();
        self.request(|reply| StoreCommand::SearchEvents {
            session_id,
            query,
            limit,
            max_event_id,
            reply,
        })
        .await
    }

    /// Returns `true` when `session_id` has an event referencing `[payload_ref:<blob_hash>]`.
    pub async fn session_references_blob(
        &self,
        session_id: SessionId,
        blob_hash: ContentHash,
    ) -> Result<bool, CoreError> {
        self.request(|reply| StoreCommand::SessionReferencesBlob {
            session_id,
            blob_hash,
            reply,
        })
        .await
    }

    /// Fetches the last confirmed checkpoint for `(session_id, runtime_id)`.
    pub async fn get_checkpoint(
        &self,
        session_id: SessionId,
        runtime_id: RuntimeId,
    ) -> Result<Option<Checkpoint>, CoreError> {
        self.request(|reply| StoreCommand::GetCheckpoint {
            session_id,
            runtime_id,
            reply,
        })
        .await
    }

    /// Persists a confirmed checkpoint for `(session_id, runtime_id)`.
    pub async fn set_checkpoint(&self, checkpoint: Checkpoint) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::SetCheckpoint { checkpoint, reply })
            .await
    }

    /// Persists or updates workspace trust isolated from LLM context tables.
    pub async fn set_workspace_trust(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        scope: TrustScope,
        updated_at_ms: i64,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::SetWorkspaceTrust {
            workspace_root,
            scope,
            updated_at_ms,
            reply,
        })
        .await
    }

    /// Fetches the trust record for `workspace_root`, if present.
    pub async fn get_workspace_trust(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
    ) -> Result<Option<WorkspaceTrustRecord>, CoreError> {
        self.request(|reply| StoreCommand::GetWorkspaceTrust {
            workspace_root,
            reply,
        })
        .await
    }

    /// Lists all persisted workspace trust records.
    pub async fn list_workspace_trusts(&self) -> Result<Vec<WorkspaceTrustRecord>, CoreError> {
        self.request(|reply| StoreCommand::ListWorkspaceTrusts { reply })
            .await
    }

    /// Revokes persisted workspace trust, returning `true` if a record existed.
    pub async fn revoke_workspace_trust(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
    ) -> Result<bool, CoreError> {
        self.request(|reply| StoreCommand::RevokeWorkspaceTrust {
            workspace_root,
            revoked_at_ms,
            reply,
        })
        .await
    }

    /// Fetches a cached model catalog record for `runtime_id`, if present.
    pub async fn get_cached_catalog(
        &self,
        runtime_id: RuntimeId,
    ) -> Result<Option<CachedCatalogRecord>, CoreError> {
        self.request(|reply| StoreCommand::GetCachedCatalog { runtime_id, reply })
            .await
    }

    /// Persists or updates a cached model catalog record.
    pub async fn put_cached_catalog(&self, record: CachedCatalogRecord) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::PutCachedCatalog { record, reply })
            .await
    }

    /// Persists or updates the mapping from a logical session to a native runtime session.
    pub async fn upsert_runtime_session(
        &self,
        session_id: SessionId,
        handle: NativeSessionHandle,
        status: RuntimeSessionStatus,
        updated_at_ms: i64,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::UpsertRuntimeSession {
            session_id,
            handle,
            status,
            updated_at_ms,
            reply,
        })
        .await
    }

    /// Fetches the mapped native runtime session handle for `(session_id, runtime_id)`.
    pub async fn get_runtime_session(
        &self,
        session_id: SessionId,
        runtime_id: RuntimeId,
    ) -> Result<Option<NativeSessionHandle>, CoreError> {
        self.request(|reply| StoreCommand::GetRuntimeSession {
            session_id,
            runtime_id,
            reply,
        })
        .await
    }

    /// Lists all native runtime session mappings and their statuses for `session_id`.
    pub async fn list_runtime_sessions(
        &self,
        session_id: SessionId,
    ) -> Result<Vec<(NativeSessionHandle, RuntimeSessionStatus)>, CoreError> {
        self.request(|reply| StoreCommand::ListRuntimeSessions { session_id, reply })
            .await
    }

    /// Lists all confirmed checkpoints for `session_id`.
    pub async fn list_checkpoints(
        &self,
        session_id: SessionId,
    ) -> Result<Vec<Checkpoint>, CoreError> {
        self.request(|reply| StoreCommand::ListCheckpoints { session_id, reply })
            .await
    }

    /// Fetches the canonical workspace root associated with `session_id`, if any.
    pub async fn get_session_workspace(
        &self,
        session_id: SessionId,
    ) -> Result<Option<CanonicalWorkspaceRoot>, CoreError> {
        self.request(|reply| StoreCommand::GetSessionWorkspace { session_id, reply })
            .await
    }

    /// Persists or updates a structured task item in `task_state`.
    pub async fn upsert_task(&self, task: TaskItem) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::UpsertTask { task, reply })
            .await
    }

    /// Lists all structured tasks for `session_id`.
    pub async fn list_tasks(&self, session_id: SessionId) -> Result<Vec<TaskItem>, CoreError> {
        self.request(|reply| StoreCommand::ListTasks { session_id, reply })
            .await
    }

    /// Appends a workspace drift snapshot to `workspace_snapshots`.
    pub async fn record_workspace_snapshot(
        &self,
        snapshot: WorkspaceSnapshot,
    ) -> Result<WorkspaceSnapshot, CoreError> {
        self.request(|reply| StoreCommand::RecordWorkspaceSnapshot { snapshot, reply })
            .await
    }

    /// Fetches the most recent workspace drift snapshot for `session_id`.
    pub async fn latest_workspace_snapshot(
        &self,
        session_id: SessionId,
    ) -> Result<Option<WorkspaceSnapshot>, CoreError> {
        self.request(|reply| StoreCommand::LatestWorkspaceSnapshot { session_id, reply })
            .await
    }

    /// Stores a large redacted payload blob indexed by BLAKE3 hash.
    pub async fn put_payload_blob(&self, blob: PayloadBlob) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::PutPayloadBlob { blob, reply })
            .await
    }

    /// Fetches a stored payload blob by its BLAKE3 hash.
    pub async fn get_payload_blob(
        &self,
        blob_hash: ContentHash,
    ) -> Result<Option<PayloadBlob>, CoreError> {
        self.request(|reply| StoreCommand::GetPayloadBlob { blob_hash, reply })
            .await
    }

    /// Persists or updates a workspace-scoped MCP tool authorization grant.
    pub async fn set_mcp_tool_grant(&self, grant: McpToolGrant) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::SetMcpToolGrant { grant, reply })
            .await
    }

    /// Fetches a persisted MCP tool grant for `(workspace_root, tool_name)`.
    pub async fn get_mcp_tool_grant(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        tool_name: String,
    ) -> Result<Option<McpToolGrant>, CoreError> {
        self.request(|reply| StoreCommand::GetMcpToolGrant {
            workspace_root,
            tool_name,
            reply,
        })
        .await
    }

    /// Lists all persisted MCP tool grants for `workspace_root`.
    pub async fn list_mcp_tool_grants(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
    ) -> Result<Vec<McpToolGrant>, CoreError> {
        self.request(|reply| StoreCommand::ListMcpToolGrants {
            workspace_root,
            reply,
        })
        .await
    }

    /// Revokes a single persisted MCP tool grant for `(workspace_root, tool_name)`.
    pub async fn revoke_mcp_tool_grant(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        tool_name: String,
        revoked_at_ms: i64,
    ) -> Result<bool, CoreError> {
        self.request(|reply| StoreCommand::RevokeMcpToolGrant {
            workspace_root,
            tool_name,
            revoked_at_ms,
            reply,
        })
        .await
    }

    /// Revokes all persisted MCP tool grants for `workspace_root`.
    pub async fn revoke_all_mcp_tool_grants(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
    ) -> Result<usize, CoreError> {
        self.request(|reply| StoreCommand::RevokeAllMcpToolGrants {
            workspace_root,
            revoked_at_ms,
            reply,
        })
        .await
    }

    /// Appends an immutable audit entry into `permission_audit` (isolated from LLM context).
    pub async fn record_permission_audit(
        &self,
        record: PermissionAuditRecord,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::RecordPermissionAudit { record, reply })
            .await
    }

    /// Lists recent entries from `permission_audit`, optionally filtered by `workspace_root`.
    pub async fn list_permission_audit(
        &self,
        workspace_root: Option<CanonicalWorkspaceRoot>,
        limit: usize,
    ) -> Result<Vec<PermissionAuditRecord>, CoreError> {
        self.request(|reply| StoreCommand::ListPermissionAudit {
            workspace_root,
            limit,
            reply,
        })
        .await
    }

    /// Persists a disaggregated token telemetry record into `token_metrics`.
    pub async fn record_token_metric(&self, metric: TokenMetricRecord) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::RecordTokenMetric { metric, reply })
            .await
    }

    /// Lists recorded token metrics for `session_id` in chronological order.
    pub async fn list_token_metrics(
        &self,
        session_id: SessionId,
    ) -> Result<Vec<TokenMetricRecord>, CoreError> {
        self.request(|reply| StoreCommand::ListTokenMetrics { session_id, reply })
            .await
    }

    /// Lists paginated logical session summaries filtered strictly by
    /// `workspace_filter` when provided.
    pub async fn list_session_summaries(
        &self,
        workspace_filter: Option<CanonicalWorkspaceRoot>,
        cursor: Option<OpaqueListCursor>,
        limit: usize,
    ) -> Result<SessionListPage, CoreError> {
        self.request(|reply| StoreCommand::ListSessionSummaries {
            workspace_filter,
            cursor,
            limit,
            reply,
        })
        .await
    }

    /// Fetches summary metadata for `session_id`, if present.
    pub async fn get_session_summary(
        &self,
        session_id: SessionId,
    ) -> Result<Option<SessionSummary>, CoreError> {
        self.request(|reply| StoreCommand::GetSessionSummary { session_id, reply })
            .await
    }

    /// Persists a validated title and advances `updated_at_ms` for `session_id`.
    pub async fn update_session_title(
        &self,
        session_id: SessionId,
        title: SessionTitle,
        updated_at_ms: i64,
    ) -> Result<bool, CoreError> {
        self.request(|reply| StoreCommand::UpdateSessionTitle {
            session_id,
            title,
            updated_at_ms,
            reply,
        })
        .await
    }

    /// Monotonically advances `sessions.updated_at_ms` for `session_id`.
    pub async fn touch_session_updated_at(
        &self,
        session_id: SessionId,
        updated_at_ms: i64,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::TouchSessionUpdatedAt {
            session_id,
            updated_at_ms,
            reply,
        })
        .await
    }

    /// Atomically forks `source_session_id` into `new_session_id`, preserving
    /// immutable `payload_blobs` references and omitting `runtime_sessions`
    /// and `checkpoints`.
    pub async fn fork_session(
        &self,
        source_session_id: SessionId,
        new_session_id: SessionId,
        up_to_event_id: Option<EventId>,
        new_workspace_root: Option<CanonicalWorkspaceRoot>,
        created_at_ms: i64,
    ) -> Result<usize, CoreError> {
        self.request(|reply| StoreCommand::ForkSession {
            source_session_id,
            new_session_id,
            up_to_event_id,
            new_workspace_root,
            created_at_ms,
            reply,
        })
        .await
    }

    /// Links `child_session_id` to `parent_session_id` via `sessions.parent_session_id`.
    pub async fn set_session_parent(
        &self,
        child_session_id: SessionId,
        parent_session_id: SessionId,
    ) -> Result<(), CoreError> {
        self.request(|reply| StoreCommand::SetSessionParent {
            child_session_id,
            parent_session_id,
            reply,
        })
        .await
    }

    /// Lists all child subagent sessions registered under `parent_session_id`.
    pub async fn list_child_sessions(
        &self,
        parent_session_id: SessionId,
    ) -> Result<Vec<SessionId>, CoreError> {
        self.request(|reply| StoreCommand::ListChildSessions {
            parent_session_id,
            reply,
        })
        .await
    }
}

fn dispatch_command(store: &SqliteStore, cmd: StoreCommand) {
    match cmd {
        StoreCommand::HealthCheck { reply } => {
            let _ = reply.send(store.health_check());
        }
        StoreCommand::EnsureSession {
            session_id,
            workspace_root,
            created_at_ms,
            reply,
        } => {
            let _ = reply.send(store.ensure_session(
                &session_id,
                workspace_root.as_ref(),
                created_at_ms,
            ));
        }
        StoreCommand::SetSessionParent {
            child_session_id,
            parent_session_id,
            reply,
        } => {
            let _ = reply.send(store.set_session_parent(&child_session_id, &parent_session_id));
        }
        StoreCommand::ListChildSessions {
            parent_session_id,
            reply,
        } => {
            let _ = reply.send(store.list_child_sessions(&parent_session_id));
        }
        StoreCommand::ListSessions { reply } => {
            let _ = reply.send(store.list_sessions());
        }
        StoreCommand::ListSessionSummaries {
            workspace_filter,
            cursor,
            limit,
            reply,
        } => {
            let _ = reply.send(store.list_session_summaries(
                workspace_filter.as_ref(),
                cursor.as_ref(),
                limit,
            ));
        }
        StoreCommand::GetSessionSummary { session_id, reply } => {
            let _ = reply.send(store.get_session_summary(&session_id));
        }
        StoreCommand::UpdateSessionTitle {
            session_id,
            title,
            updated_at_ms,
            reply,
        } => {
            let _ = reply.send(store.update_session_title(&session_id, &title, updated_at_ms));
        }
        StoreCommand::TouchSessionUpdatedAt {
            session_id,
            updated_at_ms,
            reply,
        } => {
            let _ = reply.send(store.touch_session_updated_at(&session_id, updated_at_ms));
        }
        StoreCommand::ForkSession {
            source_session_id,
            new_session_id,
            up_to_event_id,
            new_workspace_root,
            created_at_ms,
            reply,
        } => {
            let _ = reply.send(store.fork_session(
                &source_session_id,
                &new_session_id,
                up_to_event_id,
                new_workspace_root.as_ref(),
                created_at_ms,
            ));
        }
        StoreCommand::AppendEvent { event, reply } => {
            let _ = reply.send(store.append_event(&event));
        }
        StoreCommand::ListEventsAfter {
            session_id,
            after_event_id,
            reply,
        } => {
            let _ = reply.send(store.list_events_after(&session_id, after_event_id));
        }
        StoreCommand::SearchEvents {
            session_id,
            query,
            limit,
            max_event_id,
            reply,
        } => {
            let _ = reply.send(store.search_events(&session_id, &query, limit, max_event_id));
        }
        StoreCommand::SessionReferencesBlob {
            session_id,
            blob_hash,
            reply,
        } => {
            let _ = reply.send(store.session_references_blob(&session_id, &blob_hash));
        }
        StoreCommand::GetCheckpoint {
            session_id,
            runtime_id,
            reply,
        } => {
            let _ = reply.send(store.get_checkpoint(&session_id, &runtime_id));
        }
        StoreCommand::SetCheckpoint { checkpoint, reply } => {
            let _ = reply.send(store.set_checkpoint(&checkpoint));
        }
        StoreCommand::SetWorkspaceTrust {
            workspace_root,
            scope,
            updated_at_ms,
            reply,
        } => {
            let _ = reply.send(store.set_workspace_trust(&workspace_root, scope, updated_at_ms));
        }
        StoreCommand::GetWorkspaceTrust {
            workspace_root,
            reply,
        } => {
            let _ = reply.send(store.get_workspace_trust(&workspace_root));
        }
        StoreCommand::ListWorkspaceTrusts { reply } => {
            let _ = reply.send(store.list_workspace_trusts());
        }
        StoreCommand::RevokeWorkspaceTrust {
            workspace_root,
            revoked_at_ms,
            reply,
        } => {
            let _ = reply.send(store.revoke_workspace_trust(&workspace_root, revoked_at_ms));
        }
        StoreCommand::GetCachedCatalog { runtime_id, reply } => {
            let _ = reply.send(store.get_cached_catalog(&runtime_id));
        }
        StoreCommand::PutCachedCatalog { record, reply } => {
            let _ = reply.send(store.put_cached_catalog(&record));
        }
        StoreCommand::UpsertRuntimeSession {
            session_id,
            handle,
            status,
            updated_at_ms,
            reply,
        } => {
            let _ = reply.send(store.upsert_runtime_session(
                &session_id,
                &handle,
                status,
                updated_at_ms,
            ));
        }
        StoreCommand::GetRuntimeSession {
            session_id,
            runtime_id,
            reply,
        } => {
            let _ = reply.send(store.get_runtime_session(&session_id, &runtime_id));
        }
        StoreCommand::ListRuntimeSessions { session_id, reply } => {
            let _ = reply.send(store.list_runtime_sessions(&session_id));
        }
        StoreCommand::ListCheckpoints { session_id, reply } => {
            let _ = reply.send(store.list_checkpoints(&session_id));
        }
        StoreCommand::GetSessionWorkspace { session_id, reply } => {
            let _ = reply.send(store.get_session_workspace(&session_id));
        }
        StoreCommand::UpsertTask { task, reply } => {
            let _ = reply.send(store.upsert_task(&task));
        }
        StoreCommand::ListTasks { session_id, reply } => {
            let _ = reply.send(store.list_tasks(&session_id));
        }
        StoreCommand::RecordWorkspaceSnapshot { snapshot, reply } => {
            let _ = reply.send(store.record_workspace_snapshot(&snapshot));
        }
        StoreCommand::LatestWorkspaceSnapshot { session_id, reply } => {
            let _ = reply.send(store.latest_workspace_snapshot(&session_id));
        }
        StoreCommand::PutPayloadBlob { blob, reply } => {
            let _ = reply.send(store.put_payload_blob(&blob));
        }
        StoreCommand::GetPayloadBlob { blob_hash, reply } => {
            let _ = reply.send(store.get_payload_blob(&blob_hash));
        }
        StoreCommand::SetMcpToolGrant { grant, reply } => {
            let _ = reply.send(store.set_mcp_tool_grant(&grant));
        }
        StoreCommand::GetMcpToolGrant {
            workspace_root,
            tool_name,
            reply,
        } => {
            let _ = reply.send(store.get_mcp_tool_grant(&workspace_root, &tool_name));
        }
        StoreCommand::ListMcpToolGrants {
            workspace_root,
            reply,
        } => {
            let _ = reply.send(store.list_mcp_tool_grants(&workspace_root));
        }
        StoreCommand::RevokeMcpToolGrant {
            workspace_root,
            tool_name,
            revoked_at_ms,
            reply,
        } => {
            let _ =
                reply.send(store.revoke_mcp_tool_grant(&workspace_root, &tool_name, revoked_at_ms));
        }
        StoreCommand::RevokeAllMcpToolGrants {
            workspace_root,
            revoked_at_ms,
            reply,
        } => {
            let _ = reply.send(store.revoke_all_mcp_tool_grants(&workspace_root, revoked_at_ms));
        }
        StoreCommand::RecordPermissionAudit { record, reply } => {
            let _ = reply.send(store.record_permission_audit(&record));
        }
        StoreCommand::ListPermissionAudit {
            workspace_root,
            limit,
            reply,
        } => {
            let _ = reply.send(store.list_permission_audit(workspace_root.as_ref(), limit));
        }
        StoreCommand::RecordTokenMetric { metric, reply } => {
            let _ = reply.send(store.record_token_metric(&metric));
        }
        StoreCommand::ListTokenMetrics { session_id, reply } => {
            let _ = reply.send(store.list_token_metrics(&session_id));
        }
    }
}

impl CatalogCache for AsyncSqliteStore {
    fn get_cached_catalog(
        &self,
        runtime_id: RuntimeId,
    ) -> BoxFuture<'_, Result<Option<CachedCatalogRecord>, CoreError>> {
        Box::pin(async move { AsyncSqliteStore::get_cached_catalog(self, runtime_id).await })
    }

    fn put_cached_catalog(
        &self,
        record: CachedCatalogRecord,
    ) -> BoxFuture<'_, Result<(), CoreError>> {
        Box::pin(async move { AsyncSqliteStore::put_cached_catalog(self, record).await })
    }
}

impl McpGrantStore for AsyncSqliteStore {
    fn get_mcp_tool_grant(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        tool_name: String,
    ) -> BoxFuture<'_, Result<Option<McpToolGrant>, CoreError>> {
        Box::pin(async move {
            AsyncSqliteStore::get_mcp_tool_grant(self, workspace_root, tool_name).await
        })
    }

    fn set_mcp_tool_grant(&self, grant: McpToolGrant) -> BoxFuture<'_, Result<(), CoreError>> {
        Box::pin(async move { AsyncSqliteStore::set_mcp_tool_grant(self, grant).await })
    }

    fn revoke_all_mcp_tool_grants(
        &self,
        workspace_root: CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
    ) -> BoxFuture<'_, Result<usize, CoreError>> {
        Box::pin(async move {
            AsyncSqliteStore::revoke_all_mcp_tool_grants(self, workspace_root, revoked_at_ms).await
        })
    }
}

impl SessionRecallStore for AsyncSqliteStore {
    fn search_events(
        &self,
        session_id: SessionId,
        query: String,
        limit: usize,
        max_event_id: Option<EventId>,
    ) -> BoxFuture<'_, Result<Vec<SessionEvent>, CoreError>> {
        Box::pin(async move {
            AsyncSqliteStore::search_events(self, session_id, query, limit, max_event_id).await
        })
    }

    fn get_payload_blob(
        &self,
        blob_hash: ContentHash,
    ) -> BoxFuture<'_, Result<Option<PayloadBlob>, CoreError>> {
        Box::pin(async move { AsyncSqliteStore::get_payload_blob(self, blob_hash).await })
    }

    fn session_references_blob(
        &self,
        session_id: SessionId,
        blob_hash: ContentHash,
    ) -> BoxFuture<'_, Result<bool, CoreError>> {
        Box::pin(async move {
            AsyncSqliteStore::session_references_blob(self, session_id, blob_hash).await
        })
    }
}
