// SPDX-License-Identifier: AGPL-3.0-only

//! Local SQLite persistence (`rusqlite` bundled + FTS5) with WAL mode,
//! `busy_timeout`, restrictive Unix permissions, versioned migrations, and a
//! non-blocking [`AsyncSqliteStore`] worker facade.
//!
//! Policy and permission audit tables (`workspace_policies`, `mcp_tool_grants`,
//! `permission_audit`) are stored strictly separately from session event tables
//! delivered to language models.

#![forbid(unsafe_code)]

mod async_store;
mod migrations;
mod sqlite;

pub use async_store::AsyncSqliteStore;
pub use sqlite::StoreHealth;

/// Runs a synchronous callback against a fresh in-memory SQLite v4 store
/// (for offline retrieval benchmarks executed inside `spawn_blocking`).
pub fn with_in_memory_store<T>(
    f: impl FnOnce(
        &dyn kat0_nex0_core::traits::SessionStore,
    ) -> Result<T, kat0_nex0_core::error::CoreError>,
) -> Result<T, kat0_nex0_core::error::CoreError> {
    let store = sqlite::SqliteStore::open_in_memory()?;
    f(&store)
}

#[cfg(test)]
use sqlite::SqliteStore;

#[cfg(test)]
mod tests {
    use kat0_nex0_core::mcp::McpToolGrant;
    use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, PermissionDecision, TrustScope};
    use kat0_nex0_core::runtime::{CachedCatalogRecord, NativeSessionHandle};
    use kat0_nex0_core::session::{
        Checkpoint, Criticality, EventId, EventKind, PayloadBlob, RuntimeId, SessionId,
        SessionTitle, TaskItem, TaskStatus, TokenMetricRecord, TokenSavingsBreakdown, TurnId,
        WorkspaceSnapshot,
    };
    use kat0_nex0_core::traits::{NewSessionEvent, SessionStore};
    use rusqlite::{Connection, params};
    use tempfile::TempDir;

    use crate::migrations::{LATEST_SCHEMA_VERSION, MIGRATION_V1, SCHEMA_MIGRATIONS_DDL};
    use crate::{AsyncSqliteStore, SqliteStore};

    #[test]
    fn wal_fts5_checkpoints_and_isolated_trust_survive_reopen()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("kat0-nex0").join("kat0-nex0.db");

        let session_id = SessionId::new("shared-session-001")?;
        let codex = RuntimeId::new("codex")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/kat0-nex0")?;

        {
            let store = SqliteStore::open(&db_path)?;
            let health = store.health_check()?;
            assert_eq!(health.journal_mode.to_lowercase(), "wal");
            assert!(health.fts5_ready);
            assert_eq!(health.schema_version, LATEST_SCHEMA_VERSION);
            assert!(health.permissions_restricted);

            store.ensure_session(&session_id, Some(&root), 1000)?;
            let ev1 = store.append_event(&NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: TurnId::new("turn-1")?,
                runtime_id: codex.clone(),
                model_id: None,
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

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let parent = db_path.parent().ok_or("missing parent dir")?;
            let dir_mode = std::fs::metadata(parent)?.permissions().mode() & 0o777;
            let file_mode = std::fs::metadata(&db_path)?.permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }

        let reopened = SqliteStore::open(&db_path)?;
        let matches = reopened.search_events(&session_id, "FTS5", 10, None)?;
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

    #[test]
    fn migrates_v1_database_to_v2_preserving_existing_data()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("legacy-v1.db");

        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(SCHEMA_MIGRATIONS_DDL)?;
            conn.execute_batch(MIGRATION_V1)?;
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms) VALUES (?1, ?2)",
                params![1_i64, 100_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["legacy-session", "/workspace/legacy", 1000_i64],
            )?;
            conn.execute(
                "INSERT INTO workspace_policies (workspace_root, scope, updated_at_ms) VALUES (?1, ?2, ?3)",
                params!["/workspace/legacy", "persistent", 1001_i64],
            )?;
        }

        let upgraded = SqliteStore::open(&db_path)?;
        let health = upgraded.health_check()?;
        assert_eq!(health.schema_version, LATEST_SCHEMA_VERSION);

        let sessions = upgraded.list_sessions()?;
        assert_eq!(sessions, vec![SessionId::new("legacy-session")?]);

        let trust =
            upgraded.get_workspace_trust(&CanonicalWorkspaceRoot::new("/workspace/legacy")?)?;
        assert_eq!(trust.map(|t| t.scope), Some(TrustScope::Persistent));

        let check_conn = Connection::open(&db_path)?;
        for table in [
            "runtime_sessions",
            "task_state",
            "workspace_snapshots",
            "payload_blobs",
            "mcp_tool_grants",
            "token_metrics",
            "model_cache",
        ] {
            let exists: i64 = check_conn.query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
                params![table],
                |row| row.get(0),
            )?;
            assert_eq!(exists, 1, "expected v2 table '{table}' to exist");
        }
        Ok(())
    }

    #[test]
    fn rejects_unsupported_future_schema_version() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("future.db");
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(
                "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at_ms INTEGER NOT NULL);",
            )?;
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms) VALUES (99, 0)",
                [],
            )?;
        }
        assert!(SqliteStore::open(&db_path).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn async_store_supports_concurrent_multi_instance_wal_access()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("multi-instance.db");

        let inst_a = AsyncSqliteStore::open(&db_path).await?;
        let inst_b = AsyncSqliteStore::open(&db_path).await?;

        let session_a = SessionId::new("zed-window-a")?;
        let session_b = SessionId::new("zed-window-b")?;
        let codex = RuntimeId::new("codex")?;
        let agy = RuntimeId::new("antigravity")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/shared")?;

        let (res_a, res_b) = tokio::join!(
            async {
                inst_a
                    .ensure_session(session_a.clone(), Some(root.clone()), 1000)
                    .await?;
                for idx in 0..10_u32 {
                    let ev = inst_a
                        .append_event(NewSessionEvent {
                            session_id: session_a.clone(),
                            turn_id: TurnId::new(format!("turn-a-{idx}"))?,
                            runtime_id: codex.clone(),
                            model_id: None,
                            kind: EventKind::UserPrompt,
                            criticality: Criticality::Critical,
                            content: format!("Window A prompt {idx} wal_marker"),
                            created_at_ms: 1000 + i64::from(idx),
                        })
                        .await?;
                    inst_a
                        .set_checkpoint(Checkpoint {
                            session_id: session_a.clone(),
                            runtime_id: codex.clone(),
                            last_confirmed_event_id: ev.event_id,
                            updated_at_ms: 2000 + i64::from(idx),
                        })
                        .await?;
                }
                inst_a
                    .set_workspace_trust(root.clone(), TrustScope::Persistent, 3000)
                    .await?;
                Ok::<(), kat0_nex0_core::error::CoreError>(())
            },
            async {
                inst_b
                    .ensure_session(session_b.clone(), Some(root.clone()), 1000)
                    .await?;
                for idx in 0..10_u32 {
                    let ev = inst_b
                        .append_event(NewSessionEvent {
                            session_id: session_b.clone(),
                            turn_id: TurnId::new(format!("turn-b-{idx}"))?,
                            runtime_id: agy.clone(),
                            model_id: None,
                            kind: EventKind::AssistantMessage,
                            criticality: Criticality::Compressible,
                            content: format!("Window B reply {idx} wal_marker"),
                            created_at_ms: 1000 + i64::from(idx),
                        })
                        .await?;
                    inst_b
                        .set_checkpoint(Checkpoint {
                            session_id: session_b.clone(),
                            runtime_id: agy.clone(),
                            last_confirmed_event_id: ev.event_id,
                            updated_at_ms: 2000 + i64::from(idx),
                        })
                        .await?;
                }
                Ok::<(), kat0_nex0_core::error::CoreError>(())
            }
        );

        res_a?;
        res_b?;

        let events_a = inst_a.list_events_after(session_a.clone(), None).await?;
        let events_b = inst_b.list_events_after(session_b.clone(), None).await?;
        assert_eq!(events_a.len(), 10);
        assert_eq!(events_b.len(), 10);

        let hits = inst_b
            .search_events(session_a.clone(), "wal_marker", 20, None)
            .await?;
        assert_eq!(hits.len(), 10);

        let cp_a = inst_b.get_checkpoint(session_a, codex).await?;
        assert!(cp_a.is_some());

        let trusts = inst_b.list_workspace_trusts().await?;
        assert_eq!(trusts.len(), 1);
        assert!(inst_a.get_workspace_trust(root.clone()).await?.is_some());
        assert!(inst_b.revoke_workspace_trust(root, 4000).await?);

        let in_mem = AsyncSqliteStore::open_in_memory().await?;
        let health = in_mem.health_check().await?;
        assert!(health.fts5_ready);
        assert_eq!(health.schema_version, LATEST_SCHEMA_VERSION);
        Ok(())
    }

    #[tokio::test]
    async fn model_cache_and_runtime_sessions_roundtrip() -> Result<(), Box<dyn std::error::Error>>
    {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let session_id = SessionId::new("sess-rt-1")?;
        let codex = RuntimeId::new("codex")?;
        store.ensure_session(session_id.clone(), None, 1000).await?;

        let record = CachedCatalogRecord {
            runtime_id: codex.clone(),
            binary_version: "0.175.0".to_owned(),
            models_json: r#"{"runtime_id":"codex","binary_version":"0.175.0","capabilities":{"load_session":true,"resume_session":true,"reasoning_options":true,"mcp_injection":true},"models":[],"modes":[{"id":"default","label":"Default","description":null},{"id":"plan","label":"Plan","description":"Plan before executing."}],"default_mode":"default","discovered_at_ms":5000}"#.to_owned(),
            cached_at_ms: 5000,
            ttl_secs: 300,
        };
        store.put_cached_catalog(record.clone()).await?;
        assert_eq!(store.get_cached_catalog(codex.clone()).await?, Some(record));

        let handle = NativeSessionHandle {
            runtime_id: codex.clone(),
            native_session_id: "thread-abc".to_owned(),
        };
        store
            .upsert_runtime_session(
                session_id.clone(),
                handle.clone(),
                kat0_nex0_core::session::RuntimeSessionStatus::Active,
                6000,
            )
            .await?;
        assert_eq!(
            store.get_runtime_session(session_id, codex).await?,
            Some(handle)
        );
        Ok(())
    }

    #[tokio::test]
    async fn tasks_workspace_snapshots_blobs_and_sanitized_fts5_roundtrip()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let session_id = SessionId::new("sess-stage2")?;
        let codex = RuntimeId::new("codex")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/kat0-nex0")?;
        store
            .ensure_session(session_id.clone(), Some(root.clone()), 1000)
            .await?;
        assert_eq!(
            store.get_session_workspace(session_id.clone()).await?,
            Some(root)
        );

        store
            .upsert_task(TaskItem {
                task_id: "task-1".to_owned(),
                session_id: session_id.clone(),
                title: "Implement workspace drift detector".to_owned(),
                status: TaskStatus::InProgress,
                updated_at_ms: 1100,
            })
            .await?;
        let tasks = store.list_tasks(session_id.clone()).await?;
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].status, TaskStatus::InProgress);

        let snap = WorkspaceSnapshot::new(
            session_id.clone(),
            TurnId::new("turn-1")?,
            Some("e98b9e9".to_owned()),
            " M crates/acp/src/server.rs".to_owned(),
            " 1 file changed, 10 insertions(+)".to_owned(),
            1200,
        );
        let saved_snap = store.record_workspace_snapshot(snap).await?;
        assert!(saved_snap.snapshot_id.is_some());
        let latest = store.latest_workspace_snapshot(session_id.clone()).await?;
        assert_eq!(
            latest.map(|s| s.content_hash),
            Some(saved_snap.content_hash)
        );

        let blob = PayloadBlob::from_bytes(b"very large tool output payload".to_vec(), 1300);
        let blob_hash = blob.blob_hash.clone();
        store.put_payload_blob(blob.clone()).await?;
        assert_eq!(store.get_payload_blob(blob_hash).await?, Some(blob));

        store
            .append_event(NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: TurnId::new("turn-1")?,
                runtime_id: codex.clone(),
                model_id: None,
                kind: EventKind::UserPrompt,
                criticality: Criticality::Critical,
                content: "Fix kat0-nex0::session/load (fts5)* query".to_owned(),
                created_at_ms: 1400,
            })
            .await?;

        // Special FTS5 operators in raw queries must never fail.
        let hits = store
            .search_events(
                session_id.clone(),
                "kat0-nex0::session/load (fts5)* \"unclosed",
                5,
                None,
            )
            .await?;
        assert_eq!(hits.len(), 1);

        store
            .set_checkpoint(Checkpoint {
                session_id: session_id.clone(),
                runtime_id: codex.clone(),
                last_confirmed_event_id: EventId(1),
                updated_at_ms: 1500,
            })
            .await?;
        assert_eq!(store.list_checkpoints(session_id.clone()).await?.len(), 1);

        store
            .upsert_runtime_session(
                session_id.clone(),
                NativeSessionHandle {
                    runtime_id: codex,
                    native_session_id: "thread-1".to_owned(),
                },
                kat0_nex0_core::session::RuntimeSessionStatus::Active,
                1600,
            )
            .await?;
        assert_eq!(store.list_runtime_sessions(session_id).await?.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn mcp_tool_grants_persist_update_and_revoke_independently_of_events()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("grants.db");
        let store = AsyncSqliteStore::open(&db_path).await?;
        let ws = CanonicalWorkspaceRoot::new("/workspace/project-a")?;

        let grant = McpToolGrant {
            workspace_root: ws.clone(),
            tool_name: "local_echo".to_owned(),
            decision: PermissionDecision::Allow,
            updated_at_ms: 1000,
        };
        store.set_mcp_tool_grant(grant.clone()).await?;
        assert_eq!(
            store
                .get_mcp_tool_grant(ws.clone(), "local_echo".to_owned())
                .await?,
            Some(grant)
        );
        assert_eq!(store.list_mcp_tool_grants(ws.clone()).await?.len(), 1);

        // Revoking a single grant leaves no entry.
        assert!(
            store
                .revoke_mcp_tool_grant(ws.clone(), "local_echo".to_owned(), 2000)
                .await?
        );
        assert!(
            store
                .get_mcp_tool_grant(ws.clone(), "local_echo".to_owned())
                .await?
                .is_none()
        );

        // Bulk revocation clears all grants for the workspace.
        store
            .set_mcp_tool_grant(McpToolGrant {
                workspace_root: ws.clone(),
                tool_name: "tool_a".to_owned(),
                decision: PermissionDecision::Allow,
                updated_at_ms: 2100,
            })
            .await?;
        store
            .set_mcp_tool_grant(McpToolGrant {
                workspace_root: ws.clone(),
                tool_name: "tool_b".to_owned(),
                decision: PermissionDecision::Deny,
                updated_at_ms: 2200,
            })
            .await?;
        assert_eq!(store.revoke_all_mcp_tool_grants(ws.clone(), 2300).await?, 2);
        assert!(store.list_mcp_tool_grants(ws.clone()).await?.is_empty());

        // Verify permission_audit records every grant/revoke independently of session_events.
        let audits = store.list_permission_audit(Some(ws), 20).await?;
        assert!(audits.len() >= 5);
        assert_eq!(audits[0].action, "mcp_revoke_all");
        Ok(())
    }

    #[tokio::test]
    async fn token_metrics_roundtrip_separates_estimated_and_real_tokens()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let session_id = SessionId::new("sess-metrics-1")?;
        let codex = RuntimeId::new("codex")?;
        let agy = RuntimeId::new("antigravity")?;
        store.ensure_session(session_id.clone(), None, 1000).await?;

        let rec1 = TokenMetricRecord {
            metric_id: None,
            session_id: session_id.clone(),
            runtime_id: codex,
            model_id: None,
            turn_id: TurnId::new("turn-1")?,
            estimated_original_bytes: 4_800,
            estimated_final_bytes: 1_200,
            estimated_original_tokens: 1_200,
            estimated_final_tokens: 300,
            savings: TokenSavingsBreakdown {
                baseline_full_history_tokens: 2_000,
                checkpoint_saved_tokens: 800,
                dedup_saved_tokens: 200,
                fts5_and_ref_saved_tokens: 450,
                mcp_progressive_saved_tokens: 100,
                compression_saved_tokens: 150,
            },
            real_input_tokens: Some(412),
            real_output_tokens: Some(98),
            compression_ms: 4,
            peak_rss_kb: Some(48_120),
            used_fallback: false,
            compressor_backend: "llmlingua-2-local".to_owned(),
            recorded_at_ms: 2000,
        };
        let rec2 = TokenMetricRecord {
            metric_id: None,
            session_id: session_id.clone(),
            runtime_id: agy,
            model_id: None,
            turn_id: TurnId::new("turn-2")?,
            estimated_original_bytes: 2_400,
            estimated_final_bytes: 2_400,
            estimated_original_tokens: 600,
            estimated_final_tokens: 600,
            savings: TokenSavingsBreakdown {
                baseline_full_history_tokens: 600,
                checkpoint_saved_tokens: 0,
                dedup_saved_tokens: 0,
                fts5_and_ref_saved_tokens: 0,
                mcp_progressive_saved_tokens: 0,
                compression_saved_tokens: 0,
            },
            real_input_tokens: None,
            real_output_tokens: None,
            compression_ms: 1,
            peak_rss_kb: None,
            used_fallback: true,
            compressor_backend: "llmlingua-reference".to_owned(),
            recorded_at_ms: 3000,
        };

        store.record_token_metric(rec1.clone()).await?;
        store.record_token_metric(rec2.clone()).await?;

        let metrics = store.list_token_metrics(session_id).await?;
        assert_eq!(metrics.len(), 2);
        assert_eq!(metrics[0].metric_id, Some(1));
        assert_eq!(metrics[0].estimated_final_tokens, 300);
        assert_eq!(metrics[0].real_input_tokens, Some(412));
        assert_eq!(metrics[0].real_output_tokens, Some(98));
        assert_eq!(metrics[0].savings, rec1.savings);
        assert_eq!(metrics[0].compressor_backend, "llmlingua-2-local");
        assert!(!metrics[0].used_fallback);

        assert_eq!(metrics[1].metric_id, Some(2));
        assert_eq!(metrics[1].real_input_tokens, None);
        assert_eq!(metrics[1].real_output_tokens, None);
        assert!(metrics[1].used_fallback);
        assert_eq!(metrics[1].compressor_backend, "llmlingua-reference");
        Ok(())
    }

    #[tokio::test]
    async fn fts5_v4_porter_unicode61_stopwords_technical_anchors_and_blob_isolation()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let s1 = SessionId::new("sess-fts-v4-a")?;
        let s2 = SessionId::new("sess-fts-v4-b")?;
        let codex = RuntimeId::new("codex")?;
        store.ensure_session(s1.clone(), None, 1000).await?;
        store.ensure_session(s2.clone(), None, 1000).await?;

        // Event 1: diacritics + Spanish + Rust error code E0382
        let ev1 = store
            .append_event(NewSessionEvent {
                session_id: s1.clone(),
                turn_id: TurnId::new("t1")?,
                runtime_id: codex.clone(),
                model_id: None,
                kind: EventKind::ToolResult,
                criticality: Criticality::Critical,
                content: "La compilación falló con error[E0382] en crates/acp/src/server.rs"
                    .to_owned(),
                created_at_ms: 1001,
            })
            .await?;

        // Event 2: English stemming test ("compiling" vs "compiled")
        let ev2 = store
            .append_event(NewSessionEvent {
                session_id: s1.clone(),
                turn_id: TurnId::new("t2")?,
                runtime_id: codex.clone(),
                model_id: None,
                kind: EventKind::AssistantMessage,
                criticality: Criticality::Compressible,
                content: "Successfully compiled the worker thread pool".to_owned(),
                created_at_ms: 1002,
            })
            .await?;

        // Event 3: Handoff event (must NEVER appear in search_events results)
        let _ev3 = store
            .append_event(NewSessionEvent {
                session_id: s1.clone(),
                turn_id: TurnId::new("t3")?,
                runtime_id: codex.clone(),
                model_id: None,
                kind: EventKind::Handoff,
                criticality: Criticality::Critical,
                content: "Internal handoff mentioning E0382 compilacion".to_owned(),
                created_at_ms: 1003,
            })
            .await?;

        // Event 4: payload_ref isolation test
        let blob = PayloadBlob::from_bytes(b"secret-safe-log".to_vec(), 1004);
        let blob_hash = blob.blob_hash.clone();
        store.put_payload_blob(blob).await?;
        let _ev4 = store
            .append_event(NewSessionEvent {
                session_id: s1.clone(),
                turn_id: TurnId::new("t4")?,
                runtime_id: codex,
                model_id: None,
                kind: EventKind::ToolResult,
                criticality: Criticality::Compressible,
                content: format!("spilled log [payload_ref:{}]", blob_hash.as_str()),
                created_at_ms: 1005,
            })
            .await?;

        // Long conversational Spanish prompt with >12 filler words before the key code "E0382"
        // and unaccented "compilacion" -> must match accented "compilación" + "E0382"!
        let hits = store
            .search_events(
                s1.clone(),
                "por favor puedes revisar este problema con la y de los datos sobre la compilacion del codigo E0382",
                5,
                Some(ev2.event_id),
            )
            .await?;
        assert!(!hits.is_empty());
        assert_eq!(hits[0].event_id, ev1.event_id);
        assert!(hits.iter().all(|h| h.kind != EventKind::Handoff));

        // English Porter stemming: "compiling" matches "compiled".
        let stem_hits = store
            .search_events(s1.clone(), "compiling", 5, None)
            .await?;
        assert_eq!(stem_hits.len(), 1);
        assert_eq!(stem_hits[0].event_id, ev2.event_id);

        // Session isolation for payload_ref blobs.
        assert!(store.session_references_blob(s1, blob_hash.clone()).await?);
        assert!(!store.session_references_blob(s2, blob_hash).await?);
        Ok(())
    }

    #[test]
    fn migrates_v1_to_v5_and_roundtrips_model_id_across_events_fts5_and_metrics()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::session::ContentHash;

        let dir = TempDir::new()?;
        let db_path = dir.path().join("legacy-v1-to-v5.db");

        // Seed a legacy v1 DB with an event that has no model_id column.
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(SCHEMA_MIGRATIONS_DDL)?;
            conn.execute_batch(MIGRATION_V1)?;
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms) VALUES (?1, ?2)",
                params![1_i64, 100_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["sess-v5", "/workspace/v5", 1000_i64],
            )?;
            let legacy_hash = ContentHash::from_bytes(b"legacy v1 event");
            conn.execute(
                "INSERT INTO session_events
                    (session_id, turn_id, runtime_id, kind, criticality, content_hash, content, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    "sess-v5",
                    "t-legacy",
                    "codex",
                    "user_prompt",
                    "critical",
                    legacy_hash.as_str(),
                    "legacy v1 event",
                    1001_i64,
                ],
            )?;
        }

        let upgraded = SqliteStore::open(&db_path)?;
        let health = upgraded.health_check()?;
        assert_eq!(health.schema_version, LATEST_SCHEMA_VERSION);

        let sid = SessionId::new("sess-v5")?;
        let agy = RuntimeId::new("antigravity")?;

        // Append a new v5 event with an explicit model_id.
        let ev_new = upgraded.append_event(&NewSessionEvent {
            session_id: sid.clone(),
            turn_id: TurnId::new("t-2")?,
            runtime_id: agy.clone(),
            model_id: Some("gemini-4-neon".to_owned()),
            kind: EventKind::AssistantMessage,
            criticality: Criticality::Compressible,
            content: "Diagnóstico con modelo gemini-4-neon sobre E0599".to_owned(),
            created_at_ms: 1002,
        })?;
        assert_eq!(ev_new.model_id.as_deref(), Some("gemini-4-neon"));

        // Verify legacy event reads back with `model_id = None` and new event with `Some(...)`.
        let all_events = upgraded.list_events_after(&sid, None)?;
        assert_eq!(all_events.len(), 2);
        assert_eq!(all_events[0].model_id, None);
        assert_eq!(all_events[1].model_id.as_deref(), Some("gemini-4-neon"));

        // Verify FTS5 search preserves `model_id` too.
        let hits = upgraded.search_events(&sid, "diagnostico E0599", 5, None)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].model_id.as_deref(), Some("gemini-4-neon"));

        // Verify `token_metrics.model_id` roundtrips cleanly.
        upgraded.record_token_metric(&TokenMetricRecord {
            metric_id: None,
            session_id: sid.clone(),
            runtime_id: agy,
            model_id: Some("claude-opus-5-5".to_owned()),
            turn_id: TurnId::new("t-2")?,
            estimated_original_bytes: 100,
            estimated_final_bytes: 50,
            estimated_original_tokens: 25,
            estimated_final_tokens: 12,
            savings: TokenSavingsBreakdown::default(),
            real_input_tokens: Some(40),
            real_output_tokens: Some(15),
            compression_ms: 1,
            peak_rss_kb: None,
            used_fallback: false,
            compressor_backend: "noop".to_owned(),
            recorded_at_ms: 1003,
        })?;
        let metrics = upgraded.list_token_metrics(&sid)?;
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].model_id.as_deref(), Some("claude-opus-5-5"));
        Ok(())
    }

    #[test]
    fn migrates_v5_to_v6_backfills_updated_at_and_paginates_by_workspace()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("legacy-v5.db");

        // Build a real v5 database populated with sessions across two workspaces.
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(SCHEMA_MIGRATIONS_DDL)?;
            conn.execute_batch(MIGRATION_V1)?;
            conn.execute_batch(
                r#"
                ALTER TABLE session_events ADD COLUMN model_id TEXT;
                CREATE TABLE IF NOT EXISTS runtime_sessions (
                    session_id TEXT NOT NULL,
                    runtime_id TEXT NOT NULL,
                    native_session_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (session_id, runtime_id)
                );
                CREATE TABLE IF NOT EXISTS task_state (
                    task_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (session_id, task_id)
                );
                CREATE TABLE IF NOT EXISTS workspace_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    git_head TEXT,
                    git_status_summary TEXT NOT NULL,
                    diff_stat TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    recorded_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS payload_blobs (
                    blob_hash TEXT PRIMARY KEY,
                    content_bytes BLOB NOT NULL,
                    byte_len INTEGER NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mcp_tool_grants (
                    workspace_root TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (workspace_root, tool_name)
                );
                CREATE TABLE IF NOT EXISTS token_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    runtime_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    estimated_original_tokens INTEGER NOT NULL,
                    estimated_final_tokens INTEGER NOT NULL,
                    real_input_tokens INTEGER,
                    real_output_tokens INTEGER,
                    compression_ms INTEGER NOT NULL,
                    used_fallback INTEGER NOT NULL,
                    recorded_at_ms INTEGER NOT NULL,
                    estimated_original_bytes INTEGER NOT NULL DEFAULT 0,
                    estimated_final_bytes INTEGER NOT NULL DEFAULT 0,
                    baseline_full_history_tokens INTEGER NOT NULL DEFAULT 0,
                    checkpoint_saved_tokens INTEGER NOT NULL DEFAULT 0,
                    dedup_saved_tokens INTEGER NOT NULL DEFAULT 0,
                    fts5_and_ref_saved_tokens INTEGER NOT NULL DEFAULT 0,
                    mcp_progressive_saved_tokens INTEGER NOT NULL DEFAULT 0,
                    compression_saved_tokens INTEGER NOT NULL DEFAULT 0,
                    peak_rss_kb INTEGER,
                    compressor_backend TEXT NOT NULL DEFAULT 'noop',
                    model_id TEXT
                );
                CREATE TABLE IF NOT EXISTS model_cache (
                    runtime_id TEXT PRIMARY KEY,
                    binary_version TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    cached_at_ms INTEGER NOT NULL,
                    ttl_secs INTEGER NOT NULL
                );
                "#,
            )?;
            for version in 1_i64..=5 {
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at_ms) VALUES (?1, 0)",
                    params![version],
                )?;
            }
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["ws-a-1", "/workspace/alpha", 1_000_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["ws-a-2", "/workspace/alpha", 2_000_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["ws-b-1", "/workspace/beta", 3_000_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, NULL, ?2)",
                params!["orphan-no-cwd", 4_000_i64],
            )?;
            // Give ws-a-1 a newer event so backfill sets its updated_at_ms = 5_500.
            let hash = kat0_nex0_core::session::ContentHash::from_bytes(b"v5 event");
            conn.execute(
                "INSERT INTO session_events
                    (session_id, turn_id, runtime_id, model_id, kind, criticality, content_hash, content, created_at_ms)
                 VALUES (?1, 't-1', 'codex', 'gpt-5.3', 'user_prompt', 'critical', ?2, 'v5 event', 5500)",
                params!["ws-a-1", hash.as_str()],
            )?;
        }

        let store = SqliteStore::open(&db_path)?;
        let health = store.health_check()?;
        assert!(health.schema_version >= 6);
        assert!(health.fts5_ready);

        // Verify backfill: ws-a-1 updated_at_ms = 5500 (from event), ws-a-2 = 2000 (from created_at_ms).
        let s_a1 = store
            .get_session_summary(&SessionId::new("ws-a-1")?)?
            .ok_or("missing ws-a-1")?;
        assert_eq!(s_a1.updated_at_ms, 5_500);
        assert_eq!(s_a1.title, None);

        let s_a2 = store
            .get_session_summary(&SessionId::new("ws-a-2")?)?
            .ok_or("missing ws-a-2")?;
        assert_eq!(s_a2.updated_at_ms, 2_000);

        // Strict workspace isolation & keyset pagination with page size 1.
        let alpha = CanonicalWorkspaceRoot::new("/workspace/alpha")?;
        let beta = CanonicalWorkspaceRoot::new("/workspace/beta")?;

        let page1 = store.list_session_summaries(Some(&alpha), None, 1)?;
        assert_eq!(page1.sessions.len(), 1);
        assert_eq!(page1.sessions[0].session_id.as_str(), "ws-a-1");
        let cur = page1.next_cursor.ok_or("expected next_cursor")?;

        let page2 = store.list_session_summaries(Some(&alpha), Some(&cur), 1)?;
        assert_eq!(page2.sessions.len(), 1);
        assert_eq!(page2.sessions[0].session_id.as_str(), "ws-a-2");
        assert!(page2.next_cursor.is_none());

        // Beta never sees alpha sessions, and unfiltered list omits NULL-cwd rows.
        let beta_page = store.list_session_summaries(Some(&beta), None, 10)?;
        assert_eq!(beta_page.sessions.len(), 1);
        assert_eq!(beta_page.sessions[0].session_id.as_str(), "ws-b-1");

        let all_with_cwd = store.list_session_summaries(None, None, 10)?;
        assert_eq!(all_with_cwd.sessions.len(), 3);
        assert!(
            all_with_cwd
                .sessions
                .iter()
                .all(|s| s.workspace_root.is_some())
        );

        // Title update persists and advances updated_at_ms.
        let new_title = SessionTitle::new("Alpha migration check")?;
        assert!(store.update_session_title(&SessionId::new("ws-a-2")?, &new_title, 9_000)?);
        let updated = store
            .get_session_summary(&SessionId::new("ws-a-2")?)?
            .ok_or("missing ws-a-2")?;
        assert_eq!(updated.title.as_deref(), Some("Alpha migration check"));
        assert_eq!(updated.updated_at_ms, 9_000);

        // Touching with an older timestamp never regresses updated_at_ms.
        store.touch_session_updated_at(&SessionId::new("ws-a-2")?, 1_000)?;
        let untouched = store
            .get_session_summary(&SessionId::new("ws-a-2")?)?
            .ok_or("missing ws-a-2")?;
        assert_eq!(untouched.updated_at_ms, 9_000);
        Ok(())
    }

    #[test]
    fn fork_session_copies_events_tasks_and_blob_refs_without_cloning_runtime_sessions_or_checkpoints()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = SqliteStore::open_in_memory()?;
        let parent = SessionId::new("parent-sess")?;
        let child = SessionId::new("child-fork")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/fork-demo")?;
        let codex = RuntimeId::new("codex")?;

        store.ensure_session(&parent, Some(&root), 1_000)?;
        let title = SessionTitle::new("Original thread")?;
        store.update_session_title(&parent, &title, 1_001)?;

        let blob = PayloadBlob::from_bytes(b"large diff payload".to_vec(), 1_002);
        let blob_hash = blob.blob_hash.clone();
        store.put_payload_blob(&blob)?;

        let ev1 = store.append_event(&NewSessionEvent {
            session_id: parent.clone(),
            turn_id: TurnId::new("t-1")?,
            runtime_id: codex.clone(),
            model_id: Some("gpt-5.3".to_owned()),
            kind: EventKind::UserPrompt,
            criticality: Criticality::Critical,
            content: format!("First prompt payload_ref:{}", blob_hash.as_str()),
            created_at_ms: 1_003,
        })?;
        let ev2 = store.append_event(&NewSessionEvent {
            session_id: parent.clone(),
            turn_id: TurnId::new("t-2")?,
            runtime_id: codex.clone(),
            model_id: Some("gpt-5.3".to_owned()),
            kind: EventKind::AssistantMessage,
            criticality: Criticality::Compressible,
            content: "Second reply after cutoff".to_owned(),
            created_at_ms: 1_004,
        })?;
        store.upsert_task(&TaskItem {
            task_id: "task-1".to_owned(),
            session_id: parent.clone(),
            title: "Verify fork".to_owned(),
            status: TaskStatus::InProgress,
            updated_at_ms: 1_005,
        })?;
        store.upsert_runtime_session(
            &parent,
            &NativeSessionHandle {
                runtime_id: codex.clone(),
                native_session_id: "native-parent-1".to_owned(),
            },
            kat0_nex0_core::session::RuntimeSessionStatus::Active,
            1_006,
        )?;
        store.set_checkpoint(&Checkpoint {
            session_id: parent.clone(),
            runtime_id: codex.clone(),
            last_confirmed_event_id: ev2.event_id,
            updated_at_ms: 1_007,
        })?;

        let copied = store.fork_session(&parent, &child, Some(ev1.event_id), None, 2_000)?;
        assert_eq!(copied, 1);

        // Child has ev1 only, FTS5 indexed, shared payload_blob accessible, task_state copied,
        // and ZERO runtime_sessions or checkpoints cloned!
        let child_events = store.list_events_after(&child, None)?;
        assert_eq!(child_events.len(), 1);
        assert!(child_events[0].content.contains("First prompt"));
        assert!(store.session_references_blob(&child, &blob_hash)?);
        assert_eq!(
            store.search_events(&child, "First prompt", 5, None)?.len(),
            1
        );
        assert_eq!(store.list_tasks(&child)?.len(), 1);
        assert!(store.list_runtime_sessions(&child)?.is_empty());
        assert!(store.list_checkpoints(&child)?.is_empty());

        // Appending to child never mutates parent.
        store.append_event(&NewSessionEvent {
            session_id: child.clone(),
            turn_id: TurnId::new("t-child")?,
            runtime_id: codex,
            model_id: None,
            kind: EventKind::UserPrompt,
            criticality: Criticality::Critical,
            content: "Child-only divergence".to_owned(),
            created_at_ms: 2_001,
        })?;
        assert_eq!(store.list_events_after(&parent, None)?.len(), 2);
        assert_eq!(store.list_events_after(&child, None)?.len(), 2);
        Ok(())
    }

    #[test]
    fn migration_v7_persists_parent_child_subagent_sessions()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = SqliteStore::open_in_memory()?;
        let health = store.health_check()?;
        assert_eq!(health.schema_version, LATEST_SCHEMA_VERSION);

        let parent = SessionId::new("parent-main")?;
        let child_a = SessionId::new("sub-a")?;
        let child_b = SessionId::new("sub-b")?;
        let root = CanonicalWorkspaceRoot::new("/workspace/subagents")?;

        store.ensure_session(&parent, Some(&root), 1_000)?;
        store.ensure_session(&child_a, Some(&root), 1_010)?;
        store.ensure_session(&child_b, Some(&root), 1_020)?;

        store.set_session_parent(&child_a, &parent)?;
        store.set_session_parent(&child_b, &parent)?;
        assert!(store.set_session_parent(&parent, &parent).is_err());

        let children = store.list_child_sessions(&parent)?;
        assert_eq!(children, vec![child_a, child_b]);
        Ok(())
    }

    #[test]
    fn concurrent_open_migrates_legacy_db_atomically_and_preserves_non_app_parent_mode()
    -> Result<(), Box<dyn std::error::Error>> {
        use kat0_nex0_core::session::ContentHash;
        use std::sync::{Arc, Barrier};

        let dir = TempDir::new()?;
        let custom_parent = dir.path().join("custom-workspace");
        std::fs::create_dir(&custom_parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&custom_parent, std::fs::Permissions::from_mode(0o755))?;
        }
        let db_path = custom_parent.join("concurrent-legacy.db");

        // Seed a legacy v1 DB with one event so migrations v2..=v8 run concurrently.
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(SCHEMA_MIGRATIONS_DDL)?;
            conn.execute_batch(MIGRATION_V1)?;
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms) VALUES (?1, ?2)",
                params![1_i64, 100_i64],
            )?;
            conn.execute(
                "INSERT INTO sessions (session_id, workspace_root, created_at_ms) VALUES (?1, ?2, ?3)",
                params!["sess-race", "/workspace/race", 1000_i64],
            )?;
            let legacy_hash = ContentHash::from_bytes(b"legacy concurrent race event");
            conn.execute(
                "INSERT INTO session_events
                    (session_id, turn_id, runtime_id, kind, criticality, content_hash, content, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    "sess-race",
                    "t-1",
                    "codex",
                    "user_prompt",
                    "critical",
                    legacy_hash.as_str(),
                    "legacy concurrent race event",
                    1001_i64,
                ],
            )?;
        }

        const THREADS: usize = 8;
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let b = Arc::clone(&barrier);
            let path = db_path.clone();
            handles.push(std::thread::spawn(move || -> Result<u32, String> {
                b.wait();
                let store = SqliteStore::open(&path).map_err(|e| e.to_string())?;
                let health = store.health_check().map_err(|e| e.to_string())?;
                Ok(health.schema_version)
            }));
        }

        for handle in handles {
            let version = handle.join().map_err(|_| "worker thread panicked")??;
            assert_eq!(version, LATEST_SCHEMA_VERSION);
        }

        // Verify v8 metadata: real applied_at_ms timestamps, workspace index, and external-content FTS5.
        {
            let conn = Connection::open(&db_path)?;
            let min_applied_v2_plus: i64 = conn.query_row(
                "SELECT MIN(applied_at_ms) FROM schema_migrations WHERE version >= 2",
                [],
                |r| r.get(0),
            )?;
            assert!(
                min_applied_v2_plus > 0,
                "expected real epoch ms timestamps in schema_migrations, got {min_applied_v2_plus}"
            );

            let has_audit_idx: i64 = conn.query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_permission_audit_workspace'",
                [],
                |r| r.get(0),
            )?;
            assert_eq!(has_audit_idx, 1);
        }

        let store = SqliteStore::open(&db_path)?;
        let sid = SessionId::new("sess-race")?;
        let hits = store.search_events(&sid, "concurrent race", 5, None)?;
        assert_eq!(hits.len(), 1);

        // Pre-existing non-app parent directory must NOT have its permissions clobbered to 0700.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&custom_parent)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o755);

            // A newly created app subdirectory (`kat0-nex0`) MUST be restricted to 0700.
            let app_dir = dir.path().join("kat0-nex0");
            let app_db = app_dir.join("sessions.db");
            let _ = SqliteStore::open(&app_db)?;
            let app_mode = std::fs::metadata(&app_dir)?.permissions().mode() & 0o777;
            assert_eq!(app_mode, 0o700);
        }

        Ok(())
    }
}
