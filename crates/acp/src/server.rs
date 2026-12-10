// SPDX-License-Identifier: Apache-2.0

//! Frontend ACP v1 server over STDIO (and generic `AsyncBufRead`/`AsyncWrite`
//! transports for deterministic contract tests).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, CancelNotification, ConfigOptionUpdate, ContentBlock, ContentChunk,
    Implementation, InitializeResponse, LoadSessionRequest, LoadSessionResponse, NewSessionRequest,
    NewSessionResponse, PromptRequest, PromptResponse, SessionId as AcpSessionId,
    SessionNotification, SessionUpdate, SetSessionConfigOptionResponse, StopReason, TextContent,
};
use kat0_nex0_core::config::Nex0Config;
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
use kat0_nex0_core::redaction::{SecretRedactor, WireDirection, WireTracer};
use kat0_nex0_core::runtime::{NativeSessionHandle, PromptInput, TurnEvent};
use kat0_nex0_core::session::{Criticality, EventKind, RuntimeId, SessionId, TurnId, TurnState};
use kat0_nex0_core::traits::NewSessionEvent;
use kat0_nex0_runtimes::jsonrpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, InboundFrame, JsonRpcError,
    build_notification, build_response_err, build_response_ok, parse_frame, read_bounded_line,
    write_bounded_frame,
};
use kat0_nex0_runtimes::{AgentRegistry, UnifiedCatalog};
use kat0_nex0_store::AsyncSqliteStore;
use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncWrite, BufReader};
use tokio::sync::{Mutex, mpsc};
use tokio::task::JoinSet;

use crate::config_options::{SessionSelection, build_config_options};

/// Upper bound on queued outbound ACP frames to provide backpressure.
const OUTBOUND_QUEUE_CAPACITY: usize = 128;

#[derive(Debug)]
struct ActiveTurn {
    runtime_id: RuntimeId,
    native_session: NativeSessionHandle,
}

#[derive(Debug)]
struct LogicalSessionState {
    cwd: CanonicalWorkspaceRoot,
    selection: SessionSelection,
    native_sessions: HashMap<RuntimeId, NativeSessionHandle>,
    active_turn: Option<ActiveTurn>,
}

#[derive(Debug)]
struct ServerState {
    config: Nex0Config,
    store: AsyncSqliteStore,
    registry: AgentRegistry,
    redactor: SecretRedactor,
    catalog: Mutex<Option<UnifiedCatalog>>,
    sessions: Mutex<HashMap<SessionId, LogicalSessionState>>,
    next_session_seq: AtomicU64,
    next_turn_seq: AtomicU64,
}

/// Frontend ACP v1 server bridging Zed (or any ACP client) to `kat0-nex0`'s
/// shared session store and native runtime adapters.
#[derive(Debug)]
pub struct AcpServer {
    state: Arc<ServerState>,
    tracer: WireTracer,
}

impl AcpServer {
    /// Creates a new [`AcpServer`] wired to `config`, `store`, `registry`,
    /// `redactor`, and `tracer`.
    #[must_use]
    pub fn new(
        config: Nex0Config,
        store: AsyncSqliteStore,
        registry: AgentRegistry,
        redactor: SecretRedactor,
        tracer: WireTracer,
    ) -> Self {
        Self {
            state: Arc::new(ServerState {
                config,
                store,
                registry,
                redactor,
                catalog: Mutex::new(None),
                sessions: Mutex::new(HashMap::new()),
                next_session_seq: AtomicU64::new(1),
                next_turn_seq: AtomicU64::new(1),
            }),
            tracer,
        }
    }

    /// Serves ACP JSON-RPC 2.0 over process `stdin` / `stdout` until `EOF`,
    /// cleanly shutting down all supervised child process groups before exit.
    pub async fn serve_stdio(&self) -> Result<(), CoreError> {
        let stdin = BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        self.serve_io(stdin, stdout).await
    }

    /// Serves ACP JSON-RPC 2.0 over arbitrary `reader` and `writer` streams
    /// until `EOF` on `reader`, always cleaning up child process groups on exit.
    pub async fn serve_io<R, W>(&self, mut reader: R, mut writer: W) -> Result<(), CoreError>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let limits = self.state.config.limits;
        let (out_tx, mut out_rx) = mpsc::channel::<Value>(OUTBOUND_QUEUE_CAPACITY);
        let writer_tracer = self.tracer.clone();

        let writer_task = tokio::spawn(async move {
            while let Some(frame) = out_rx.recv().await {
                if let Err(err) =
                    write_bounded_frame(&mut writer, &frame, "acp", limits, &writer_tracer).await
                {
                    tracing::error!("failed writing ACP frame: {err}");
                    break;
                }
            }
        });

        let mut prompt_tasks: JoinSet<()> = JoinSet::new();

        loop {
            let line = match read_bounded_line(&mut reader, limits).await {
                Ok(Some(line)) => line,
                Ok(None) => {
                    tracing::info!("ACP stdin reached EOF; initiating clean shutdown");
                    break;
                }
                Err(CoreError::BudgetExceeded { requested, limit }) => {
                    let err = JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!("ACP frame size {requested} exceeds limit {limit}"),
                    );
                    let _ = out_tx.send(build_response_err(Value::Null, &err)).await;
                    continue;
                }
                Err(err) => {
                    tracing::error!("ACP read error: {err}");
                    break;
                }
            };

            if line.trim().is_empty() {
                continue;
            }
            if let Some(trace_line) = self
                .tracer
                .format_frame("acp", WireDirection::Inbound, &line)
            {
                eprintln!("{trace_line}");
            }

            let frame = match parse_frame(&line) {
                Ok(frame) => frame,
                Err(rpc_err) => {
                    let _ = out_tx.send(build_response_err(Value::Null, &rpc_err)).await;
                    continue;
                }
            };

            match frame {
                InboundFrame::Request { id, method, params } => {
                    if method == "session/prompt" {
                        let state = Arc::clone(&self.state);
                        let tx = out_tx.clone();
                        prompt_tasks.spawn(async move {
                            handle_session_prompt(state, tx, id, params).await;
                        });
                    } else {
                        let response = self.handle_sync_request(&out_tx, id, &method, params).await;
                        if out_tx.send(response).await.is_err() {
                            break;
                        }
                    }
                }
                InboundFrame::Notification { method, params } => {
                    if method == "session/cancel" {
                        self.handle_session_cancel(params).await;
                    }
                }
                InboundFrame::Response { .. } => {}
            }
        }

        // Reap or abort in-flight turn tasks and shut down every supervised runtime group.
        prompt_tasks.abort_all();
        while prompt_tasks.join_next().await.is_some() {}
        self.state.registry.shutdown_all().await;

        drop(out_tx);
        let _ = writer_task.await;
        Ok(())
    }

    async fn handle_sync_request(
        &self,
        out_tx: &mpsc::Sender<Value>,
        id: Value,
        method: &str,
        params: Value,
    ) -> Value {
        let outcome = match method {
            "initialize" => self.handle_initialize(),
            "session/new" => self.handle_session_new(params).await,
            "session/load" => self.handle_session_load(out_tx, params).await,
            "session/set_config_option" => self.handle_set_config_option(out_tx, params).await,
            other => Err(JsonRpcError::new(
                ERR_METHOD_NOT_FOUND,
                format!("unsupported ACP method '{other}'"),
            )),
        };

        match outcome {
            Ok(result) => build_response_ok(id, result),
            Err(err) => build_response_err(id, &err),
        }
    }

    fn handle_initialize(&self) -> Result<Value, JsonRpcError> {
        let caps = AgentCapabilities::new().load_session(true);
        let resp = InitializeResponse::new(ProtocolVersion::V1)
            .agent_info(Implementation::new("kat0-nex0", env!("CARGO_PKG_VERSION")))
            .agent_capabilities(caps);
        serde_json::to_value(&resp)
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
    }

    async fn ensure_catalog(&self) -> UnifiedCatalog {
        let cached = self.state.catalog.lock().await.clone();
        if let Some(catalog) = cached {
            return catalog;
        }
        let discovered = self.state.registry.discover_all(false).await;
        let mut guard = self.state.catalog.lock().await;
        *guard = Some(discovered.clone());
        discovered
    }

    async fn handle_session_new(&self, params: Value) -> Result<Value, JsonRpcError> {
        let req: NewSessionRequest = serde_json::from_value(params.clone()).map_err(|err| {
            JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/new: {err}"))
        })?;

        let cwd = canonicalize_cwd(&req.cwd)?;
        let catalog = self.ensure_catalog().await;
        let mut selection =
            SessionSelection::initial(&catalog, &self.state.config.orchestrator.default_agent);

        // Apply optional initial configOptions entries if provided.
        if let Some(initial_opts) = params.get("configOptions").and_then(Value::as_array) {
            for entry in initial_opts {
                let Some(config_id) = entry.get("configId").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "configOptions entry missing string 'configId'",
                    ));
                };
                let Some(value) = entry.get("value").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "configOptions entry missing string 'value'",
                    ));
                };
                // Per ACP session-options spec: well-formed unknown values are ignored on setup.
                let _ = selection.apply(&catalog, config_id, value);
            }
        }

        let seq = self.state.next_session_seq.fetch_add(1, Ordering::Relaxed);
        let session_id = SessionId::new(format!("nex0-s{seq}-{}", now_epoch_ms()))
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

        self.state
            .store
            .ensure_session(session_id.clone(), Some(cwd.clone()), now_epoch_ms())
            .await
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

        let config_options = build_config_options(&catalog, &selection);

        {
            let mut sessions = self.state.sessions.lock().await;
            sessions.insert(
                session_id.clone(),
                LogicalSessionState {
                    cwd,
                    selection,
                    native_sessions: HashMap::new(),
                    active_turn: None,
                },
            );
        }

        let mut resp = NewSessionResponse::new(AcpSessionId::new(session_id.as_str()));
        if !config_options.is_empty() {
            resp = resp.config_options(config_options);
        }
        serde_json::to_value(&resp)
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
    }

    async fn handle_session_load(
        &self,
        out_tx: &mpsc::Sender<Value>,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let req: LoadSessionRequest = serde_json::from_value(params).map_err(|err| {
            JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/load: {err}"))
        })?;

        let session_id = SessionId::new(req.session_id.0.as_ref())
            .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
        let cwd = canonicalize_cwd(&req.cwd)?;

        let known_sessions = self
            .state
            .store
            .list_sessions()
            .await
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
        if !known_sessions.contains(&session_id) {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                format!("unknown sessionId '{session_id}'"),
            ));
        }

        // Replay persisted observable events before returning LoadSessionResponse (ACP v1 contract).
        let events = self
            .state
            .store
            .list_events_after(session_id.clone(), None)
            .await
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
        for event in events {
            let update = match event.kind {
                EventKind::UserPrompt => Some(SessionUpdate::UserMessageChunk(ContentChunk::new(
                    ContentBlock::Text(TextContent::new(event.content)),
                ))),
                EventKind::AssistantMessage => Some(SessionUpdate::AgentMessageChunk(
                    ContentChunk::new(ContentBlock::Text(TextContent::new(event.content))),
                )),
                _ => None,
            };
            if let Some(update) = update {
                let notif =
                    SessionNotification::new(AcpSessionId::new(session_id.as_str()), update);
                if let Ok(notif_val) = serde_json::to_value(&notif) {
                    let _ = out_tx
                        .send(build_notification("session/update", notif_val))
                        .await;
                }
            }
        }

        let catalog = self.ensure_catalog().await;
        let config_options = {
            let mut sessions = self.state.sessions.lock().await;
            let entry = sessions
                .entry(session_id.clone())
                .or_insert_with(|| LogicalSessionState {
                    cwd: cwd.clone(),
                    selection: SessionSelection::initial(
                        &catalog,
                        &self.state.config.orchestrator.default_agent,
                    ),
                    native_sessions: HashMap::new(),
                    active_turn: None,
                });
            entry.cwd = cwd;
            build_config_options(&catalog, &entry.selection)
        };

        let mut resp = LoadSessionResponse::new();
        if !config_options.is_empty() {
            resp = resp.config_options(config_options);
        }
        serde_json::to_value(&resp)
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
    }

    async fn handle_set_config_option(
        &self,
        out_tx: &mpsc::Sender<Value>,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let Some(raw_session_id) = params.get("sessionId").and_then(Value::as_str) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "missing string 'sessionId'",
            ));
        };
        let Some(config_id) = params.get("configId").and_then(Value::as_str) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "missing string 'configId'",
            ));
        };
        let Some(value) = params.get("value").and_then(Value::as_str) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "missing string 'value'",
            ));
        };

        let session_id = SessionId::new(raw_session_id)
            .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
        let catalog = self.ensure_catalog().await;

        let updated_options = {
            let mut sessions = self.state.sessions.lock().await;
            let Some(session) = sessions.get_mut(&session_id) else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    format!("unknown sessionId '{session_id}'"),
                ));
            };
            if session.active_turn.is_some() {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "cannot switch model or runtime while a turn is active; cancel first",
                ));
            }
            session
                .selection
                .apply(&catalog, config_id, value)
                .map_err(|msg| JsonRpcError::new(ERR_INVALID_PARAMS, msg))?;
            build_config_options(&catalog, &session.selection)
        };

        // Publish config_option_update notification to keep editor state synchronized.
        let update_notif = SessionNotification::new(
            AcpSessionId::new(session_id.as_str()),
            SessionUpdate::ConfigOptionUpdate(ConfigOptionUpdate::new(updated_options.clone())),
        );
        if let Ok(notif_val) = serde_json::to_value(&update_notif) {
            let _ = out_tx
                .send(build_notification("session/update", notif_val))
                .await;
        }

        let resp = SetSessionConfigOptionResponse::new(updated_options);
        serde_json::to_value(&resp)
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
    }

    async fn handle_session_cancel(&self, params: Value) {
        let Ok(cancel) = serde_json::from_value::<CancelNotification>(params) else {
            return;
        };
        let Ok(session_id) = SessionId::new(cancel.session_id.0.as_ref()) else {
            return;
        };

        let active_handle = {
            let sessions = self.state.sessions.lock().await;
            sessions.get(&session_id).and_then(|s| {
                s.active_turn
                    .as_ref()
                    .map(|t| (t.runtime_id.clone(), t.native_session.clone()))
            })
        };

        if let Some((runtime_id, native_session)) = active_handle
            && let Some(adapter) = self.state.registry.adapter(&runtime_id)
        {
            let _ = adapter.cancel_turn(&native_session).await;
        }
    }
}

async fn handle_session_prompt(
    state: Arc<ServerState>,
    out_tx: mpsc::Sender<Value>,
    id: Value,
    params: Value,
) {
    let result = execute_session_prompt(&state, &out_tx, params).await;
    let frame = match result {
        Ok(val) => build_response_ok(id, val),
        Err(err) => build_response_err(id, &err),
    };
    let _ = out_tx.send(frame).await;
}

async fn execute_session_prompt(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    params: Value,
) -> Result<Value, JsonRpcError> {
    let req: PromptRequest = serde_json::from_value(params).map_err(|err| {
        JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/prompt: {err}"))
    })?;

    let session_id = SessionId::new(req.session_id.0.as_ref())
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let prompt_text = extract_prompt_text(&req.prompt);
    if prompt_text.trim().is_empty() {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "prompt must contain at least one non-empty text block",
        ));
    }
    state
        .config
        .limits
        .check_message_bytes(prompt_text.len())
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let (cwd, model, reasoning, existing_native) = {
        let sessions = state.sessions.lock().await;
        let Some(session) = sessions.get(&session_id) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                format!("unknown sessionId '{session_id}'"),
            ));
        };
        if session.active_turn.is_some() {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "a turn is already running for this session",
            ));
        }
        let Some(model) = session.selection.model.clone() else {
            return Err(JsonRpcError::new(
                ERR_INTERNAL,
                "no available runtime models discovered for this session",
            ));
        };
        let existing = session.native_sessions.get(&model.runtime_id).cloned();
        (
            session.cwd.clone(),
            model,
            session.selection.reasoning.clone(),
            existing,
        )
    };

    let Some(adapter) = state.registry.adapter(&model.runtime_id) else {
        return Err(JsonRpcError::new(
            ERR_INTERNAL,
            format!("runtime adapter '{}' is not registered", model.runtime_id),
        ));
    };

    let turn_seq = state.next_turn_seq.fetch_add(1, Ordering::Relaxed);
    let turn_id = TurnId::new(format!("turn-{turn_seq}"))
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    let redacted_prompt = state.redactor.redact(&prompt_text);
    state
        .store
        .append_event(NewSessionEvent {
            session_id: session_id.clone(),
            turn_id: turn_id.clone(),
            runtime_id: model.runtime_id.clone(),
            kind: EventKind::UserPrompt,
            criticality: Criticality::Critical,
            content: redacted_prompt,
            created_at_ms: now_epoch_ms(),
        })
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    let native_session = match existing_native {
        Some(handle) => handle,
        None => {
            let started = adapter
                .start_session(&session_id, &cwd, &model.model_id, reasoning.as_deref())
                .await
                .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
            state
                .store
                .upsert_runtime_session(
                    session_id.clone(),
                    started.clone(),
                    "active",
                    now_epoch_ms(),
                )
                .await
                .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
            let mut sessions = state.sessions.lock().await;
            if let Some(session) = sessions.get_mut(&session_id) {
                session
                    .native_sessions
                    .insert(model.runtime_id.clone(), started.clone());
            }
            started
        }
    };

    {
        let mut sessions = state.sessions.lock().await;
        if let Some(session) = sessions.get_mut(&session_id) {
            session.active_turn = Some(ActiveTurn {
                runtime_id: model.runtime_id.clone(),
                native_session: native_session.clone(),
            });
        }
    }

    let chunk_tx = out_tx.clone();
    let acp_session_id = AcpSessionId::new(session_id.as_str());
    let chunk_redactor = state.redactor.clone();
    let sink = Box::new(move |event: TurnEvent| {
        if let TurnEvent::TextDelta(text) = event {
            let safe_text = chunk_redactor.redact(&text);
            let notif = SessionNotification::new(
                acp_session_id.clone(),
                SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(
                    TextContent::new(safe_text),
                ))),
            );
            if let Ok(notif_val) = serde_json::to_value(&notif) {
                let _ = chunk_tx.try_send(build_notification("session/update", notif_val));
            }
        }
    });

    let input = PromptInput {
        session_id: session_id.clone(),
        turn_id: turn_id.clone(),
        native_session,
        model_id: model.model_id.clone(),
        reasoning_effort: reasoning,
        prompt: prompt_text,
    };

    let turn_res = adapter.run_turn(input, sink).await;

    // Always clear active turn slot before returning.
    {
        let mut sessions = state.sessions.lock().await;
        if let Some(session) = sessions.get_mut(&session_id) {
            session.active_turn = None;
        }
    }

    let outcome = turn_res.map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;

    if !outcome.final_text.is_empty() {
        let redacted_reply = state.redactor.redact(&outcome.final_text);
        let _ = state
            .store
            .append_event(NewSessionEvent {
                session_id,
                turn_id,
                runtime_id: model.runtime_id,
                kind: EventKind::AssistantMessage,
                criticality: Criticality::Compressible,
                content: redacted_reply,
                created_at_ms: now_epoch_ms(),
            })
            .await;
    }

    let stop_reason = match outcome.state {
        TurnState::Completed => StopReason::EndTurn,
        TurnState::Cancelled => StopReason::Cancelled,
        TurnState::Failed | TurnState::Uncertain | TurnState::Running => StopReason::Refusal,
    };

    serde_json::to_value(PromptResponse::new(stop_reason))
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
}

fn extract_prompt_text(blocks: &[ContentBlock]) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        if let ContentBlock::Text(text) = block {
            parts.push(text.text.as_str());
        }
    }
    parts.join("\n")
}

fn canonicalize_cwd(path: &Path) -> Result<CanonicalWorkspaceRoot, JsonRpcError> {
    if !path.is_absolute() {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "ACP cwd must be an absolute path",
        ));
    }
    let resolved = if path.exists() {
        std::fs::canonicalize(path).map_err(|err| {
            JsonRpcError::new(
                ERR_INVALID_PARAMS,
                format!("failed to canonicalize cwd '{}': {err}", path.display()),
            )
        })?
    } else {
        path.to_path_buf()
    };
    let as_str = resolved
        .to_str()
        .ok_or_else(|| JsonRpcError::new(ERR_INVALID_PARAMS, "ACP cwd is not valid UTF-8"))?;
    CanonicalWorkspaceRoot::new(as_str)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}
