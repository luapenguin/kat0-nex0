// SPDX-License-Identifier: AGPL-3.0-only

//! Native ACP session lifecycle handlers: `session/list`, `session/resume`,
//! `session/set_title`, `session_info_update`, and redacted auto-titling.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use kat0_nex0_core::capabilities::TraceParent;
use kat0_nex0_core::mcp::summarize_client_mcp_server_names;
use kat0_nex0_core::redaction::SecretRedactor;
use kat0_nex0_core::session::{
    MAX_LIST_PAGE_SIZE, OpaqueListCursor, SessionId, SessionTitle, format_epoch_ms_iso8601,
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
    process_client_forwarded_mcp_state,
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
        let entry = sessions
            .entry(session_id.clone())
            .or_insert_with(|| LogicalSessionState {
                cwd: cwd.clone(),
                selection: SessionSelection::initial(
                    &catalog,
                    &state.config.orchestrator.default_agent,
                    state.config.context.compression.enabled,
                ),
                native_sessions: HashMap::new(),
                last_announced_model: None,
                title_set_by_client: summary.title.is_some(),
                turn_in_progress: false,
                cancel_requested: false,
                active_turn: None,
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
