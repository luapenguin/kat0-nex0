// SPDX-License-Identifier: Apache-2.0

//! Local SQLite persistence (`rusqlite` bundled + FTS5) with WAL mode and
//! `busy_timeout` for multi-instance safety.
//!
//! Policy and permission audit tables are stored strictly separately from
//! session event tables delivered to language models.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, TrustScope, WorkspaceTrustRecord};
use kat0_nex0_core::session::{
    Checkpoint, ContentHash, Criticality, EventId, EventKind, RuntimeId, SessionEvent, SessionId,
    TurnId,
};
use kat0_nex0_core::traits::{NewSessionEvent, SessionStore};
use rusqlite::{Connection, OptionalExtension, params};

const BUSY_TIMEOUT_MS: u64 = 5_000;

const MIGRATION_V1: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    workspace_root TEXT,
    created_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS session_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    runtime_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    criticality TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_session_events_session_id
    ON session_events(session_id, event_id);

CREATE VIRTUAL TABLE IF NOT EXISTS session_events_fts USING fts5(
    content,
    session_id UNINDEXED,
    event_id UNINDEXED
);

CREATE TRIGGER IF NOT EXISTS trg_session_events_ai
AFTER INSERT ON session_events BEGIN
    INSERT INTO session_events_fts(content, session_id, event_id)
    VALUES (new.content, new.session_id, new.event_id);
END;

CREATE TABLE IF NOT EXISTS checkpoints (
    session_id TEXT NOT NULL,
    runtime_id TEXT NOT NULL,
    last_confirmed_event_id INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    PRIMARY KEY (session_id, runtime_id),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE TABLE IF NOT EXISTS workspace_policies (
    workspace_root TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS permission_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_root TEXT NOT NULL,
    action TEXT NOT NULL,
    scope TEXT NOT NULL,
    recorded_at_ms INTEGER NOT NULL
);
"#;

/// Health snapshot reported by [`SqliteStore::health_check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreHealth {
    /// Active SQLite journal mode (for example `wal` or `memory`).
    pub journal_mode: String,
    /// Whether the FTS5 virtual table is operational.
    pub fts5_ready: bool,
    /// Latest applied schema migration version.
    pub schema_version: u32,
}

/// Thread-safe handle to the local SQLite database.
#[derive(Debug)]
pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl SqliteStore {
    /// Opens or creates a file-backed SQLite database in WAL mode with FTS5.
    pub fn open(path: &Path) -> Result<Self, CoreError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|err| CoreError::Storage(format!("failed to create data dir: {err}")))?;
        }
        let conn = Connection::open(path)
            .map_err(|err| CoreError::Storage(format!("failed to open sqlite db: {err}")))?;
        Self::initialize(conn, true)
    }

    /// Opens an in-memory SQLite database for deterministic unit tests.
    pub fn open_in_memory() -> Result<Self, CoreError> {
        let conn = Connection::open_in_memory().map_err(|err| {
            CoreError::Storage(format!("failed to open in-memory sqlite db: {err}"))
        })?;
        Self::initialize(conn, false)
    }

    fn initialize(conn: Connection, enable_wal: bool) -> Result<Self, CoreError> {
        conn.busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS))
            .map_err(|err| CoreError::Storage(format!("failed to set busy_timeout: {err}")))?;
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(|err| CoreError::Storage(format!("failed to enable foreign_keys: {err}")))?;
        if enable_wal {
            conn.pragma_update(None, "journal_mode", "WAL")
                .map_err(|err| CoreError::Storage(format!("failed to set WAL mode: {err}")))?;
            conn.pragma_update(None, "synchronous", "NORMAL")
                .map_err(|err| CoreError::Storage(format!("failed to set synchronous: {err}")))?;
        }

        conn.execute_batch(MIGRATION_V1)
            .map_err(|err| CoreError::Storage(format!("failed to apply migration v1: {err}")))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at_ms) VALUES (?1, ?2)",
            params![1_i64, 0_i64],
        )
        .map_err(|err| CoreError::Storage(format!("failed to record migration v1: {err}")))?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, CoreError> {
        self.conn
            .lock()
            .map_err(|_| CoreError::Storage("sqlite mutex poisoned".to_owned()))
    }

    /// Verifies WAL mode, schema version, and FTS5 operational readiness.
    pub fn health_check(&self) -> Result<StoreHealth, CoreError> {
        let conn = self.lock_conn()?;
        let journal_mode: String = conn
            .pragma_query_value(None, "journal_mode", |row| row.get(0))
            .map_err(|err| CoreError::Storage(format!("failed to query journal_mode: {err}")))?;

        let schema_version: u32 = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(|err| CoreError::Storage(format!("failed to query schema_version: {err}")))?;

        let fts5_ready = conn
            .query_row("SELECT count(*) FROM session_events_fts", [], |row| {
                row.get::<_, i64>(0)
            })
            .is_ok();

        Ok(StoreHealth {
            journal_mode,
            fts5_ready,
            schema_version,
        })
    }
}

fn map_event_row(row: &rusqlite::Row<'_>) -> Result<SessionEvent, CoreError> {
    let raw_id: i64 = row
        .get(0)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let event_id = u64::try_from(raw_id)
        .map_err(|_| CoreError::Storage("negative event_id in database".to_owned()))?;
    let session_id: String = row
        .get(1)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let turn_id: String = row
        .get(2)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let runtime_id: String = row
        .get(3)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let kind: String = row
        .get(4)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let criticality: String = row
        .get(5)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let content_hash: String = row
        .get(6)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let content: String = row
        .get(7)
        .map_err(|err| CoreError::Storage(err.to_string()))?;
    let created_at_ms: i64 = row
        .get(8)
        .map_err(|err| CoreError::Storage(err.to_string()))?;

    Ok(SessionEvent {
        event_id: EventId(event_id),
        session_id: SessionId::new(session_id)?,
        turn_id: TurnId::new(turn_id)?,
        runtime_id: RuntimeId::new(runtime_id)?,
        kind: EventKind::parse(&kind)?,
        criticality: Criticality::parse(&criticality)?,
        content_hash: ContentHash::from_hex(content_hash)?,
        content,
        created_at_ms,
    })
}

impl SessionStore for SqliteStore {
    fn ensure_session(
        &self,
        session_id: &SessionId,
        workspace_root: Option<&CanonicalWorkspaceRoot>,
        created_at_ms: i64,
    ) -> Result<(), CoreError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, workspace_root, created_at_ms)
             VALUES (?1, ?2, ?3)",
            params![
                session_id.as_str(),
                workspace_root.map(CanonicalWorkspaceRoot::as_str),
                created_at_ms
            ],
        )
        .map_err(|err| CoreError::Storage(format!("failed to ensure session: {err}")))?;
        Ok(())
    }

    fn list_sessions(&self) -> Result<Vec<SessionId>, CoreError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare("SELECT session_id FROM sessions ORDER BY created_at_ms DESC")
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        let mut rows = stmt
            .query([])
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| CoreError::Storage(err.to_string()))?
        {
            let raw: String = row
                .get(0)
                .map_err(|err| CoreError::Storage(err.to_string()))?;
            out.push(SessionId::new(raw)?);
        }
        Ok(out)
    }

    fn append_event(&self, event: &NewSessionEvent) -> Result<SessionEvent, CoreError> {
        let conn = self.lock_conn()?;
        let content_hash = ContentHash::from_bytes(event.content.as_bytes());
        conn.execute(
            "INSERT INTO session_events
                (session_id, turn_id, runtime_id, kind, criticality, content_hash, content, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                event.session_id.as_str(),
                event.turn_id.as_str(),
                event.runtime_id.as_str(),
                event.kind.as_str(),
                event.criticality.as_str(),
                content_hash.as_str(),
                &event.content,
                event.created_at_ms,
            ],
        )
        .map_err(|err| CoreError::Storage(format!("failed to append event: {err}")))?;

        let raw_id = conn.last_insert_rowid();
        let event_id = u64::try_from(raw_id)
            .map_err(|_| CoreError::Storage("negative last_insert_rowid".to_owned()))?;

        Ok(SessionEvent {
            event_id: EventId(event_id),
            session_id: event.session_id.clone(),
            turn_id: event.turn_id.clone(),
            runtime_id: event.runtime_id.clone(),
            kind: event.kind,
            criticality: event.criticality,
            content_hash,
            content: event.content.clone(),
            created_at_ms: event.created_at_ms,
        })
    }

    fn list_events_after(
        &self,
        session_id: &SessionId,
        after_event_id: Option<EventId>,
    ) -> Result<Vec<SessionEvent>, CoreError> {
        let conn = self.lock_conn()?;
        let threshold = i64::try_from(after_event_id.map(|id| id.0).unwrap_or(0))
            .map_err(|_| CoreError::Storage("event_id overflow".to_owned()))?;

        let mut stmt = conn
            .prepare(
                "SELECT event_id, session_id, turn_id, runtime_id, kind, criticality,
                        content_hash, content, created_at_ms
                 FROM session_events
                 WHERE session_id = ?1 AND event_id > ?2
                 ORDER BY event_id ASC",
            )
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        let mut rows = stmt
            .query(params![session_id.as_str(), threshold])
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| CoreError::Storage(err.to_string()))?
        {
            out.push(map_event_row(row)?);
        }
        Ok(out)
    }

    fn search_events(
        &self,
        session_id: &SessionId,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SessionEvent>, CoreError> {
        let conn = self.lock_conn()?;
        let limit_i64 = i64::try_from(limit)
            .map_err(|_| CoreError::Storage("search limit overflow".to_owned()))?;

        let mut stmt = conn
            .prepare(
                "SELECT e.event_id, e.session_id, e.turn_id, e.runtime_id, e.kind,
                        e.criticality, e.content_hash, e.content, e.created_at_ms
                 FROM session_events_fts f
                 INNER JOIN session_events e ON e.event_id = f.event_id
                 WHERE f.session_id = ?1 AND session_events_fts MATCH ?2
                 ORDER BY rank
                 LIMIT ?3",
            )
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        let mut rows = stmt
            .query(params![session_id.as_str(), query, limit_i64])
            .map_err(|err| CoreError::Storage(format!("fts5 query failed: {err}")))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| CoreError::Storage(err.to_string()))?
        {
            out.push(map_event_row(row)?);
        }
        Ok(out)
    }

    fn get_checkpoint(
        &self,
        session_id: &SessionId,
        runtime_id: &RuntimeId,
    ) -> Result<Option<Checkpoint>, CoreError> {
        let conn = self.lock_conn()?;
        let row: Option<(i64, i64)> = conn
            .query_row(
                "SELECT last_confirmed_event_id, updated_at_ms
                 FROM checkpoints
                 WHERE session_id = ?1 AND runtime_id = ?2",
                params![session_id.as_str(), runtime_id.as_str()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        match row {
            None => Ok(None),
            Some((raw_event_id, updated_at_ms)) => {
                let id = u64::try_from(raw_event_id)
                    .map_err(|_| CoreError::Storage("negative checkpoint event_id".to_owned()))?;
                Ok(Some(Checkpoint {
                    session_id: session_id.clone(),
                    runtime_id: runtime_id.clone(),
                    last_confirmed_event_id: EventId(id),
                    updated_at_ms,
                }))
            }
        }
    }

    fn set_checkpoint(&self, checkpoint: &Checkpoint) -> Result<(), CoreError> {
        let conn = self.lock_conn()?;
        let event_id_i64 = i64::try_from(checkpoint.last_confirmed_event_id.0)
            .map_err(|_| CoreError::Storage("checkpoint event_id overflow".to_owned()))?;
        conn.execute(
            "INSERT INTO checkpoints (session_id, runtime_id, last_confirmed_event_id, updated_at_ms)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(session_id, runtime_id) DO UPDATE SET
                 last_confirmed_event_id = excluded.last_confirmed_event_id,
                 updated_at_ms = excluded.updated_at_ms",
            params![
                checkpoint.session_id.as_str(),
                checkpoint.runtime_id.as_str(),
                event_id_i64,
                checkpoint.updated_at_ms
            ],
        )
        .map_err(|err| CoreError::Storage(format!("failed to persist checkpoint: {err}")))?;
        Ok(())
    }

    fn set_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
        scope: TrustScope,
        updated_at_ms: i64,
    ) -> Result<(), CoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction()
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        tx.execute(
            "INSERT INTO workspace_policies (workspace_root, scope, updated_at_ms)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(workspace_root) DO UPDATE SET
                 scope = excluded.scope,
                 updated_at_ms = excluded.updated_at_ms",
            params![workspace_root.as_str(), scope.as_str(), updated_at_ms],
        )
        .map_err(|err| CoreError::Storage(err.to_string()))?;
        tx.execute(
            "INSERT INTO permission_audit (workspace_root, action, scope, recorded_at_ms)
             VALUES (?1, 'grant', ?2, ?3)",
            params![workspace_root.as_str(), scope.as_str(), updated_at_ms],
        )
        .map_err(|err| CoreError::Storage(err.to_string()))?;
        tx.commit()
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        Ok(())
    }

    fn get_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
    ) -> Result<Option<WorkspaceTrustRecord>, CoreError> {
        let conn = self.lock_conn()?;
        let row: Option<(String, i64)> = conn
            .query_row(
                "SELECT scope, updated_at_ms
                 FROM workspace_policies
                 WHERE workspace_root = ?1",
                params![workspace_root.as_str()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        match row {
            None => Ok(None),
            Some((raw_scope, updated_at_ms)) => Ok(Some(WorkspaceTrustRecord {
                workspace_root: workspace_root.clone(),
                scope: TrustScope::parse(&raw_scope)?,
                updated_at_ms,
            })),
        }
    }

    fn list_workspace_trusts(&self) -> Result<Vec<WorkspaceTrustRecord>, CoreError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT workspace_root, scope, updated_at_ms
                 FROM workspace_policies
                 ORDER BY workspace_root ASC",
            )
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        let mut rows = stmt
            .query([])
            .map_err(|err| CoreError::Storage(err.to_string()))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| CoreError::Storage(err.to_string()))?
        {
            let root: String = row
                .get(0)
                .map_err(|err| CoreError::Storage(err.to_string()))?;
            let scope: String = row
                .get(1)
                .map_err(|err| CoreError::Storage(err.to_string()))?;
            let updated_at_ms: i64 = row
                .get(2)
                .map_err(|err| CoreError::Storage(err.to_string()))?;
            out.push(WorkspaceTrustRecord {
                workspace_root: CanonicalWorkspaceRoot::new(root)?,
                scope: TrustScope::parse(&scope)?,
                updated_at_ms,
            });
        }
        Ok(out)
    }

    fn revoke_workspace_trust(
        &self,
        workspace_root: &CanonicalWorkspaceRoot,
        revoked_at_ms: i64,
    ) -> Result<bool, CoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction()
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        let deleted = tx
            .execute(
                "DELETE FROM workspace_policies WHERE workspace_root = ?1",
                params![workspace_root.as_str()],
            )
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        if deleted > 0 {
            tx.execute(
                "INSERT INTO permission_audit (workspace_root, action, scope, recorded_at_ms)
                 VALUES (?1, 'revoke', 'denied', ?2)",
                params![workspace_root.as_str(), revoked_at_ms],
            )
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        }
        tx.commit()
            .map_err(|err| CoreError::Storage(err.to_string()))?;
        Ok(deleted > 0)
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn wal_fts5_checkpoints_and_isolated_trust_survive_reopen()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("nex0.db");

        let session_id = SessionId::new("shared-session-001")?;
        let codex = RuntimeId::new("codex")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/kat0-nex0")?;

        {
            let store = SqliteStore::open(&db_path)?;
            let health = store.health_check()?;
            assert_eq!(health.journal_mode.to_lowercase(), "wal");
            assert!(health.fts5_ready);
            assert_eq!(health.schema_version, 1);

            store.ensure_session(&session_id, Some(&root), 1000)?;
            let ev1 = store.append_event(&NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: TurnId::new("turn-1")?,
                runtime_id: codex.clone(),
                kind: EventKind::UserPrompt,
                criticality: Criticality::Critical,
                content: "Configure SQLite WAL and FTS5 for handoff search".to_owned(),
                created_at_ms: 1001,
            })?;
            store.set_checkpoint(&Checkpoint {
                session_id: session_id.clone(),
                runtime_id: codex.clone(),
                last_confirmed_event_id: ev1.event_id,
                updated_at_ms: 1002,
            })?;
            store.set_workspace_trust(&root, TrustScope::Persistent, 1003)?;
        }

        let reopened = SqliteStore::open(&db_path)?;
        let matches = reopened.search_events(&session_id, "FTS5", 10)?;
        assert_eq!(matches.len(), 1);
        assert!(matches[0].content.contains("WAL"));

        let cp = reopened.get_checkpoint(&session_id, &codex)?;
        assert_eq!(cp.map(|c| c.last_confirmed_event_id), Some(EventId(1)));

        let trust = reopened.get_workspace_trust(&root)?;
        assert_eq!(trust.map(|t| t.scope), Some(TrustScope::Persistent));
        assert!(reopened.revoke_workspace_trust(&root, 2000)?);
        assert!(reopened.get_workspace_trust(&root)?.is_none());
        Ok(())
    }
}
