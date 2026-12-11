// SPDX-License-Identifier: AGPL-3.0-only

//! Native ACP session lifecycle handlers: `session/list`, `session/resume`,
//! `session/set_title`, `session_info_update`, and redacted auto-titling.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use kat0_nex0_core::capabilities::TraceParent;
use kat0_nex0_core::mcp::summarize_client_mcp_server_names;
use kat0_nex0_core::redaction::SecretRedactor;
use kat0_nex0_core::session::{
    EventId, MAX_LIST_PAGE_SIZE, OpaqueListCursor, SessionId, SessionTitle, format_epoch_ms_iso8601,
};
use kat0_nex0_runtimes::UnifiedCatalog;
use kat0_nex0_runtimes::jsonrpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, JsonRpcError, build_notification,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::commands::build_available_commands_notification;
use crate::config_options::{SessionSelection, build_config_options_json};
use crate::server::{
    LogicalSessionState, ServerState, canonicalize_cwd, now_epoch_ms,
    process_client_forwarded_mcp_state, random_session_nonce,
};
use crate::updates::emit_usage_update;

/// Handles ACP `session/list` with strict canonical `cwd` workspace isolation,
/// validated opaque keyset pagination (`OpaqueListCursor`), and bounded page
/// size (`<= MAX_LIST_PAGE_SIZE`).
pub(crate) async fn handle_session_list(
    state: &Arc<ServerState>,
    params: Value,
) -> Result<Value, JsonRpcError> {
    let workspace_filter = match params.get("cwd") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw_cwd)) => {
            if raw_cwd.trim().is_empty() {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "session/list 'cwd' must not be empty",
                ));
            }
            Some(canonicalize_cwd(Path::new(raw_cwd))?)
        }
        Some(_) => {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "session/list 'cwd' must be a string",
            ));
        }
    };

    let decoded_cursor = match params.get("cursor") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw_cursor)) => Some(
            OpaqueListCursor::decode(raw_cursor)
                .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?,
        ),
        Some(_) => {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "session/list 'cursor' must be a string",
            ));
        }
    };

    let limit = match params.get("limit") {
        None | Some(Value::Null) => MAX_LIST_PAGE_SIZE,
        Some(val) => {
            let Some(n) = val.as_u64() else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "session/list 'limit' must be a positive integer",
                ));
            };
            if n == 0 {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "session/list 'limit' must be >= 1",
                ));
            }
            usize::try_from(n)
                .unwrap_or(MAX_LIST_PAGE_SIZE)
                .min(MAX_LIST_PAGE_SIZE)
        }
    };

    let page = state
        .store
        .list_session_summaries(workspace_filter, decoded_cursor, limit)
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    let redactor = state.redactor.read().await.clone();
    let mut sessions = Vec::with_capacity(page.sessions.len());
    for summary in page.sessions {
        let Some(ws) = summary.workspace_root else {
            continue;
        };
        let mut entry = json!({
            "sessionId": summary.session_id.as_str(),
            "cwd": ws.as_str(),
            "updatedAt": format_epoch_ms_iso8601(summary.updated_at_ms),
        });
        if let Some(title) = summary.title
            && let Some(obj) = entry.as_object_mut()
        {
            obj.insert("title".to_owned(), Value::String(redactor.redact(&title)));
        }
        sessions.push(entry);
    }

    let mut body = json!({
        "sessions": sessions,
    });
    if let Some(next_cursor) = page.next_cursor
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("nextCursor".to_owned(), Value::String(next_cursor.encode()));
    }
    Ok(body)
}

/// Handles ACP `session/set_title`: redacts, validates UTF-8/length, persists
/// to SQLite, marks the title as client-owned (preventing auto-title overwrite),
/// emits `session_info_update`, and returns `{ "title": ... }`.
pub(crate) async fn handle_session_set_title(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    params: Value,
) -> Result<Value, JsonRpcError> {
    let Some(raw_session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'sessionId'",
        ));
    };
    let Some(raw_title) = params.get("title").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'title'",
        ));
    };

    let session_id = SessionId::new(raw_session_id)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
    let redacted = state.redactor.read().await.redact(raw_title);
    let title = SessionTitle::new(&redacted)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let updated_at_ms = now_epoch_ms();
    let updated = state
        .store
        .update_session_title(session_id.clone(), title.clone(), updated_at_ms)
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
    if !updated {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!("unknown sessionId '{session_id}'"),
        ));
    }

    {
        let mut sessions = state.sessions.lock().await;
        if let Some(session) = sessions.get_mut(&session_id) {
            session.title_set_by_client = true;
        }
    }

    let redactor = state.redactor.read().await.clone();
    emit_session_info_update(
        out_tx,
        &session_id,
        Some(title.as_str()),
        updated_at_ms,
        &redactor,
    )
    .await;

    Ok(json!({
        "title": title.as_str(),
    }))
}

/// Handles ACP `session/resume`: restores a persisted logical session without
/// replaying historical message chunks (unlike `session/load`), enforces
/// workspace isolation, binds MCP context, emits `usage_update` if real
/// metrics exist, and schedules post-response `available_commands_update`.
pub(crate) async fn handle_session_resume(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    params: Value,
    catalog: UnifiedCatalog,
) -> Result<(Value, Vec<Value>), JsonRpcError> {
    let traceparent = TraceParent::from_meta_params(&params);
    let forwarded_mcp_names = summarize_client_mcp_server_names(&params);

    let Some(raw_session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'sessionId'",
        ));
    };
    let Some(raw_cwd) = params.get("cwd").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'cwd'",
        ));
    };

    let session_id = SessionId::new(raw_session_id)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
    let cwd = canonicalize_cwd(Path::new(raw_cwd))?;
    if let Some(ref tp) = traceparent {
        tracing::debug!(
            session_id = %session_id,
            traceparent = %tp,
            "resuming ACP session with propagated W3C traceparent"
        );
    }

    let Some(summary) = state
        .store
        .get_session_summary(session_id.clone())
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?
    else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!("unknown sessionId '{session_id}'"),
        ));
    };

    if let Some(stored_root) = &summary.workspace_root
        && stored_root != &cwd
    {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!(
                "session '{session_id}' belongs to workspace '{}' and cannot be resumed in '{}'",
                stored_root.as_str(),
                cwd.as_str()
            ),
        ));
    }

    let persisted_runtime_sessions = state
        .store
        .list_runtime_sessions(session_id.clone())
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    if let Some(mcp_mgr) = state.mcp_manager.read().await.clone() {
        mcp_mgr.bind_workspace(Some(cwd.clone())).await;
        mcp_mgr.bind_session(Some(session_id.clone())).await;
    }

    let negotiated_caps = *state.client_capabilities.read().await;
    let (config_options, active_model) = {
        let mut sessions = state.sessions.lock().await;
        let entry = sessions.entry(session_id.clone()).or_insert_with(|| {
            LogicalSessionState::new(
                cwd.clone(),
                SessionSelection::initial(
                    &catalog,
                    &state.config.orchestrator.default_agent,
                    state.config.context.compression.enabled,
                ),
                summary.title.is_some(),
            )
        });
        entry.cwd = cwd;
        for (handle, status) in persisted_runtime_sessions {
            if status == "active" {
                entry
                    .native_sessions
                    .entry(handle.runtime_id.clone())
                    .or_insert(handle);
            }
        }
        (
            build_config_options_json(&catalog, &entry.selection, negotiated_caps),
            entry.selection.model.clone(),
        )
    };

    if let Some(model) = active_model
        && let Some(window_size) = model.context_window_tokens.filter(|s| *s > 0)
        && let Ok(metrics) = state.store.list_token_metrics(session_id.clone()).await
        && let Some(real_used) = metrics
            .iter()
            .rev()
            .find(|m| m.runtime_id == model.runtime_id && m.real_input_tokens.is_some())
            .and_then(|m| m.real_input_tokens)
    {
        emit_usage_update(out_tx, &session_id, real_used, window_size).await;
    }

    let mut post_notifications = vec![build_available_commands_notification(&session_id)];
    if let Some(mcp_notice) =
        process_client_forwarded_mcp_state(state, &session_id, &forwarded_mcp_names).await
    {
        post_notifications.push(mcp_notice);
    }

    let mut body = json!({});
    if !config_options.is_empty()
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("configOptions".to_owned(), Value::Array(config_options));
    }
    Ok((body, post_notifications))
}

/// Handles ACP `session/close`: cancels any active turn or pending elicitation
/// for `sessionId`, evicts `LogicalSessionState` and ephemeral trusts from
/// memory without deleting persisted SQLite history, and leaves all other
/// sessions untouched.
pub(crate) async fn handle_session_close(
    state: &Arc<ServerState>,
    params: Value,
) -> Result<Value, JsonRpcError> {
    let Some(raw_session_id) = params.get("sessionId").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'sessionId'",
        ));
    };
    let session_id = SessionId::new(raw_session_id)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let removed = {
        let mut sessions = state.sessions.lock().await;
        sessions.remove(&session_id)
    };

    if let Some(mut closed) = removed {
        closed.lifecycle.mark_cancelling();
        closed.turn_released.notify_waiters();
        if let Some(active) = closed.active_turn
            && let Some(adapter) = state.registry.adapter(&active.runtime_id)
        {
            let _ = adapter.cancel_turn(&active.native_session).await;
        }
    }

    if let Some(broker) = state.elicitation_broker.read().await.clone() {
        broker.cancel_session_elicitations(&session_id).await;
    }
    if let Some(perm_mgr) = state.permission_manager.read().await.clone() {
        perm_mgr.clear_session_trust(&session_id).await;
    }
    state
        .pending_forwarded_mcp_consent
        .lock()
        .await
        .remove(&session_id);

    Ok(json!({}))
}

/// Handles ACP `session/fork`: atomically copies persisted `session_events`
/// (optionally up to `upToEventId` or, under `acp-unstable-v2`, `cursorId`)
/// and `task_state` into a brand-new `SessionId`, sharing immutable
/// `payload_blobs` and intentionally omitting `runtime_sessions` and
/// `checkpoints` so the first turn on the fork builds a clean conservative
/// handoff.
pub(crate) async fn handle_session_fork(
    state: &Arc<ServerState>,
    params: Value,
    catalog: UnifiedCatalog,
) -> Result<(Value, Vec<Value>), JsonRpcError> {
    let forwarded_mcp_names = summarize_client_mcp_server_names(&params);
    let Some(raw_source_id) = params.get("sessionId").and_then(Value::as_str) else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "missing string 'sessionId'",
        ));
    };
    let source_id = SessionId::new(raw_source_id)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let Some(source_summary) = state
        .store
        .get_session_summary(source_id.clone())
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?
    else {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!("unknown sessionId '{source_id}'"),
        ));
    };

    let target_cwd = match params.get("cwd") {
        Some(Value::String(raw_cwd)) => canonicalize_cwd(Path::new(raw_cwd))?,
        None | Some(Value::Null) => source_summary.workspace_root.ok_or_else(|| {
            JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "session/fork requires 'cwd' because source session has no workspace root",
            )
        })?,
        Some(_) => {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "session/fork 'cwd' must be a string",
            ));
        }
    };

    let explicit_cutoff = match params.get("upToEventId") {
        None | Some(Value::Null) => None,
        Some(val) => {
            let Some(n) = val.as_u64() else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "session/fork 'upToEventId' must be a non-negative integer",
                ));
            };
            Some(EventId(n))
        }
    };

    #[cfg(feature = "acp-unstable-v2")]
    let cursor_cutoff = {
        let sessions = state.sessions.lock().await;
        let empty = std::collections::HashMap::new();
        let known = sessions
            .get(&source_id)
            .map(|s| &s.fork_cursors)
            .unwrap_or(&empty);
        crate::unstable_v2::resolve_fork_cursor_event_id(&params, known)?
    };
    #[cfg(not(feature = "acp-unstable-v2"))]
    let cursor_cutoff: Option<EventId> = None;

    let up_to_event_id = cursor_cutoff.or(explicit_cutoff);

    let seq = state.next_session_seq.fetch_add(1, Ordering::Relaxed);
    let nonce =
        random_session_nonce().map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
    let new_session_id = SessionId::new(format!("nex0-s{seq}-{}-{nonce}", now_epoch_ms()))
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    let copied_events = state
        .store
        .fork_session(
            source_id.clone(),
            new_session_id.clone(),
            up_to_event_id,
            Some(target_cwd.clone()),
            now_epoch_ms(),
        )
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    tracing::debug!(
        source = %source_id,
        forked = %new_session_id,
        copied_events,
        "forked logical session atomically without cloning runtime_sessions or checkpoints"
    );

    let negotiated_caps = *state.client_capabilities.read().await;
    let initial_selection = {
        let sessions = state.sessions.lock().await;
        sessions
            .get(&source_id)
            .map(|s| {
                let mut sel = s.selection.clone();
                sel.force_fresh_handoff = false;
                sel
            })
            .unwrap_or_else(|| {
                SessionSelection::initial(
                    &catalog,
                    &state.config.orchestrator.default_agent,
                    state.config.context.compression.enabled,
                )
            })
    };
    let config_options = build_config_options_json(&catalog, &initial_selection, negotiated_caps);

    {
        let mut sessions = state.sessions.lock().await;
        sessions.insert(
            new_session_id.clone(),
            LogicalSessionState::new(
                target_cwd.clone(),
                initial_selection,
                source_summary.title.is_some(),
            ),
        );
    }

    if let Some(mcp_mgr) = state.mcp_manager.read().await.clone() {
        mcp_mgr.bind_workspace(Some(target_cwd)).await;
        mcp_mgr.bind_session(Some(new_session_id.clone())).await;
    }

    let mut post_notifications = vec![build_available_commands_notification(&new_session_id)];
    if let Some(mcp_notice) =
        process_client_forwarded_mcp_state(state, &new_session_id, &forwarded_mcp_names).await
    {
        post_notifications.push(mcp_notice);
    }

    let mut body = json!({
        "sessionId": new_session_id.as_str(),
    });
    if !config_options.is_empty()
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("configOptions".to_owned(), Value::Array(config_options));
    }
    Ok((body, post_notifications))
}

/// Emits a `session_info_update` notification with redacted title and ISO-8601 `updatedAt`.
pub(crate) async fn emit_session_info_update(
    out_tx: &mpsc::Sender<Value>,
    session_id: &SessionId,
    title: Option<&str>,
    updated_at_ms: i64,
    redactor: &SecretRedactor,
) {
    let mut update = json!({
        "sessionUpdate": "session_info_update",
        "updatedAt": format_epoch_ms_iso8601(updated_at_ms),
    });
    if let Some(raw_title) = title
        && let Some(obj) = update.as_object_mut()
    {
        obj.insert(
            "title".to_owned(),
            Value::String(redactor.redact(raw_title)),
        );
    }
    let notif = build_notification(
        "session/update",
        json!({
            "sessionId": session_id.as_str(),
            "update": update,
        }),
    );
    let _ = out_tx.send(notif).await;
}

/// Automatically derives and persists an initial session title from the first
/// `UserPrompt` strictly when no title exists yet and the client has not set one
/// via `session/set_title`.
pub(crate) async fn maybe_auto_title_session(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    session_id: &SessionId,
    prompt_text: &str,
) {
    let already_owned = {
        let sessions = state.sessions.lock().await;
        sessions
            .get(session_id)
            .is_some_and(|s| s.title_set_by_client)
    };
    if already_owned {
        return;
    }

    let Ok(Some(summary)) = state.store.get_session_summary(session_id.clone()).await else {
        return;
    };
    if summary.title.is_some() {
        return;
    }

    let redactor = state.redactor.read().await.clone();
    let redacted_prompt = redactor.redact(prompt_text);
    let Some(title) = SessionTitle::from_prompt(&redacted_prompt) else {
        return;
    };

    let updated_at_ms = now_epoch_ms();
    if state
        .store
        .update_session_title(session_id.clone(), title.clone(), updated_at_ms)
        .await
        .unwrap_or(false)
    {
        emit_session_info_update(
            out_tx,
            session_id,
            Some(title.as_str()),
            updated_at_ms,
            &redactor,
        )
        .await;
    }
}
