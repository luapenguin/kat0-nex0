// SPDX-License-Identifier: Apache-2.0

//! Non-blocking async facade over [`SqliteStore`] using a dedicated OS worker
//! thread and a bounded `tokio::sync::mpsc` channel for backpressure.

use std::path::{Path, PathBuf};

use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, TrustScope, WorkspaceTrustRecord};
use kat0_nex0_core::runtime::{CachedCatalogRecord, NativeSessionHandle};
use kat0_nex0_core::session::{Checkpoint, EventId, RuntimeId, SessionEvent, SessionId};
use kat0_nex0_core::traits::{NewSessionEvent, SessionStore};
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
        reply: oneshot::Sender<Result<Vec<SessionEvent>, CoreError>>,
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
        status: String,
        updated_at_ms: i64,
        reply: oneshot::Sender<Result<(), CoreError>>,
    },
    GetRuntimeSession {
        session_id: SessionId,
        runtime_id: RuntimeId,
        reply: oneshot::Sender<Result<Option<NativeSessionHandle>, CoreError>>,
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

    /// Searches session events using SQLite FTS5.
    pub async fn search_events(
        &self,
        session_id: SessionId,
        query: impl Into<String>,
        limit: usize,
    ) -> Result<Vec<SessionEvent>, CoreError> {
        let query = query.into();
        self.request(|reply| StoreCommand::SearchEvents {
            session_id,
            query,
            limit,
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
        status: impl Into<String>,
        updated_at_ms: i64,
    ) -> Result<(), CoreError> {
        let status = status.into();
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
        StoreCommand::ListSessions { reply } => {
            let _ = reply.send(store.list_sessions());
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
            reply,
        } => {
            let _ = reply.send(store.search_events(&session_id, &query, limit));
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
                &status,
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
    }
}
