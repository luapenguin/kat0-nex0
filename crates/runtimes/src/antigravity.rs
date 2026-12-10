// SPDX-License-Identifier: AGPL-3.0-only

//! ACP runtime adapter (initially Google Antigravity CLI: `agy acp --process-per-session`,
//! and future ACP runtimes such as `opencode acp`).
//!
//! Uses official `agent-client-protocol` v1 schema types over bounded,
//! secret-redacted STDIO framing without modifying `~/.gemini/config/mcp_config.json`
//! or extracting Google OAuth credentials.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ContentBlock, EnvVariable, FileSystemCapabilities,
    HttpHeader, ImageContent, Implementation, InitializeRequest, InitializeResponse, McpServer,
    McpServerHttp, McpServerStdio, NewSessionRequest, NewSessionResponse, PermissionOptionKind,
    PlanEntryPriority, PlanEntryStatus, PromptRequest, PromptResponse, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, SelectedPermissionOutcome,
    SessionConfigKind, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigSelectOptions, SessionNotification, SessionUpdate, StopReason, TextContent,
    ToolCallContent, ToolCallStatus, ToolKind,
};
use kat0_nex0_core::config::{AgentConfig, PayloadLimits};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::mcp::McpServerInjection;
use kat0_nex0_core::permissions::{
    CanonicalWorkspaceRoot, NativeSandboxPolicy, OperationKind, PermissionDecision,
};
use kat0_nex0_core::redaction::WireTracer;
use kat0_nex0_core::runtime::{
    BoxFuture, MediatedCommandOutput, ModelDescriptor, NativeSessionHandle, PlanStep,
    PlanStepPriority, PromptInput, ReasoningOption, RuntimeAdapter, RuntimeCapabilities,
    RuntimeCatalog, RuntimeHostMediator, ToolCallEventKind, ToolCallEventStatus, TurnEvent,
    TurnEventSink, TurnOutcome,
};
use kat0_nex0_core::session::{RuntimeId, SessionId, TaskStatus, TurnState};
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::jsonrpc::{
    ChildJsonRpcClient, ChildStdinHandle, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND,
    JsonRpcError, TurnTimeouts, is_runtime_timeout_error,
};
use crate::probe_runtime_with_timeout;
use crate::supervisor::DEFAULT_SHUTDOWN_GRACE;

const ACP_RPC_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_ACP_TURN_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_ACP_TURN_MAX_TIMEOUT: Duration = Duration::from_secs(1_800);

#[derive(Debug)]
struct ActiveAcpState {
    client: ChildJsonRpcClient,
    capabilities: RuntimeCapabilities,
    reasoning_config_id: Option<String>,
}

/// Generic ACP v1 client adapter (used for `agy acp --process-per-session`
/// and future ACP runtimes like `opencode acp`).
#[derive(Debug)]
pub(crate) struct AntigravityAcpAdapter {
    runtime_id: RuntimeId,
    config: AgentConfig,
    limits: PayloadLimits,
    tracer: WireTracer,
    turn_timeouts: TurnTimeouts,
    state: Arc<Mutex<Option<ActiveAcpState>>>,
    cancel_stdin: Arc<Mutex<Option<ChildStdinHandle>>>,
}

impl AntigravityAcpAdapter {
    /// Creates a new ACP client adapter bound to `config`.
    #[must_use]
    pub fn new(
        runtime_id: RuntimeId,
        config: AgentConfig,
        limits: PayloadLimits,
        tracer: WireTracer,
    ) -> Self {
        Self {
            runtime_id,
            config,
            limits,
            tracer,
            turn_timeouts: TurnTimeouts::new(
                DEFAULT_ACP_TURN_IDLE_TIMEOUT,
                DEFAULT_ACP_TURN_MAX_TIMEOUT,
            ),
            state: Arc::new(Mutex::new(None)),
            cancel_stdin: Arc::new(Mutex::new(None)),
        }
    }

    /// Overrides the per-turn activity-aware timeout budget.
    #[must_use]
    pub const fn with_turn_timeouts(mut self, timeouts: TurnTimeouts) -> Self {
        self.turn_timeouts = timeouts;
        self
    }

    async fn spawn_and_initialize(&self) -> Result<ActiveAcpState, CoreError> {
        let mut client = ChildJsonRpcClient::spawn(
            "acp-child",
            &self.config.command,
            &self.config.args,
            self.limits,
            self.tracer.clone(),
        )?;

        let client_caps = ClientCapabilities::new()
            .fs(FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(true))
            .terminal(true);
        let init_req = InitializeRequest::new(ProtocolVersion::V1)
            .client_info(Implementation::new("kat0-nex0", env!("CARGO_PKG_VERSION")))
            .client_capabilities(client_caps);
        let init_params = serde_json::to_value(&init_req).map_err(|err| {
            CoreError::Runtime(format!("failed to serialize ACP initialize request: {err}"))
        })?;

        let raw_resp = client
            .send_request("initialize", init_params, ACP_RPC_TIMEOUT, |_, _| {})
            .await?;

        let capabilities = parse_init_capabilities(&raw_resp);
        Ok(ActiveAcpState {
            client,
            capabilities,
            reasoning_config_id: None,
        })
    }

    async fn ensure_state<'a>(
        &'a self,
        guard: &'a mut Option<ActiveAcpState>,
    ) -> Result<&'a mut ActiveAcpState, CoreError> {
        if guard.is_none() {
            let initialized = self.spawn_and_initialize().await?;
            let cancel_handle = initialized.client.stdin_handle();
            {
                let mut writer_slot = self.cancel_stdin.lock().await;
                *writer_slot = Some(cancel_handle);
            }
            *guard = Some(initialized);
        }
        guard
            .as_mut()
            .ok_or_else(|| CoreError::Runtime("ACP child failed to initialize".to_owned()))
    }
}

impl RuntimeAdapter for AntigravityAcpAdapter {
    fn runtime_id(&self) -> &RuntimeId {
        &self.runtime_id
    }

    fn binary_version(&self) -> BoxFuture<'_, Result<String, CoreError>> {
        Box::pin(async move {
            let report = probe_runtime_with_timeout(
                self.runtime_id.as_str().to_owned(),
                self.config.clone(),
                Duration::from_secs(5),
                DEFAULT_SHUTDOWN_GRACE,
            )
            .await;
            if !report.available {
                return Err(CoreError::Runtime(format!(
                    "runtime '{}' unavailable: {}",
                    self.runtime_id,
                    report.detail.unwrap_or_else(|| "unknown error".to_owned())
                )));
            }
            Ok(report.version.unwrap_or_else(|| "unknown".to_owned()))
        })
    }

    fn discover_models(&self) -> BoxFuture<'_, Result<RuntimeCatalog, CoreError>> {
        Box::pin(async move {
            let version = self.binary_version().await?;
            let mut active = self.spawn_and_initialize().await?;

            let probe_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/tmp"));
            let new_req = NewSessionRequest::new(probe_cwd);
            let params = serde_json::to_value(&new_req).map_err(|err| {
                CoreError::Runtime(format!(
                    "failed to serialize ACP session/new request: {err}"
                ))
            })?;

            let raw_session = active
                .client
                .send_request("session/new", params, ACP_RPC_TIMEOUT, |_, _| {})
                .await;

            // Always tear down the ephemeral discovery subprocess cleanly.
            let _ = active.client.shutdown(DEFAULT_SHUTDOWN_GRACE).await;
            let raw_session = raw_session?;

            let (models, reasoning_config_id) =
                parse_acp_session_models(&self.runtime_id, &raw_session);
            let mut caps = active.capabilities;
            caps.reasoning_options = reasoning_config_id.is_some()
                || models.iter().any(|m| !m.reasoning_options.is_empty());

            Ok(RuntimeCatalog {
                runtime_id: self.runtime_id.clone(),
                binary_version: version,
                capabilities: caps,
                models,
                discovered_at_ms: now_epoch_ms(),
            })
        })
    }

    fn start_session(
        &self,
        _logical_session_id: &SessionId,
        cwd: &CanonicalWorkspaceRoot,
        model_id: &str,
        reasoning_effort: Option<&str>,
        mcp_servers: &[McpServerInjection],
        sandbox: &NativeSandboxPolicy,
    ) -> BoxFuture<'_, Result<NativeSessionHandle, CoreError>> {
        let cwd_path = PathBuf::from(cwd.as_str());
        let model_id = model_id.to_owned();
        let reasoning_effort = reasoning_effort.map(str::to_owned);
        let injected_mcp: Vec<McpServer> = mcp_servers.iter().map(to_acp_mcp_server).collect();
        let sandbox_profile = sandbox.profile.clone();

        Box::pin(async move {
            let mut guard = self.state.lock().await;
            let active = self.ensure_state(&mut guard).await?;

            let mut new_req = NewSessionRequest::new(cwd_path);
            if !injected_mcp.is_empty() {
                new_req = new_req.mcp_servers(injected_mcp);
            }
            let mut params = serde_json::to_value(&new_req).map_err(|err| {
                CoreError::Runtime(format!("failed to serialize ACP session/new: {err}"))
            })?;
            if let Some(obj) = params.as_object_mut() {
                obj.insert(
                    "_meta".to_owned(),
                    json!({ "sandboxProfile": sandbox_profile }),
                );
            }
            let raw = active
                .client
                .send_request("session/new", params, ACP_RPC_TIMEOUT, |_, _| {})
                .await?;

            let (_, detected_reasoning_id) = parse_acp_session_models(&self.runtime_id, &raw);
            if detected_reasoning_id.is_some() {
                active.reasoning_config_id = detected_reasoning_id;
            }

            let session_id = serde_json::from_value::<NewSessionResponse>(raw.clone())
                .map(|r| r.session_id.0.to_string())
                .or_else(|_| {
                    raw.get("sessionId")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            CoreError::Runtime("ACP session/new missing sessionId".to_owned())
                        })
                })?;

            if !model_id.is_empty() {
                let set_model = json!({
                    "sessionId": session_id,
                    "configId": "model",
                    "value": model_id,
                });
                let _ = active
                    .client
                    .send_request(
                        "session/set_config_option",
                        set_model,
                        ACP_RPC_TIMEOUT,
                        |_, _| {},
                    )
                    .await;
            }

            if let Some(effort) = reasoning_effort {
                let config_id = active
                    .reasoning_config_id
                    .as_deref()
                    .unwrap_or("thought_level");
                let set_effort = json!({
                    "sessionId": session_id,
                    "configId": config_id,
                    "value": effort,
                });
                let _ = active
                    .client
                    .send_request(
                        "session/set_config_option",
                        set_effort,
                        ACP_RPC_TIMEOUT,
                        |_, _| {},
                    )
                    .await;
            }

            Ok(NativeSessionHandle {
                runtime_id: self.runtime_id.clone(),
                native_session_id: session_id,
            })
        })
    }

    fn run_turn(
        &self,
        input: PromptInput,
        mut sink: TurnEventSink,
    ) -> BoxFuture<'_, Result<TurnOutcome, CoreError>> {
        Box::pin(async move {
            let mut guard = self.state.lock().await;
            let active = self.ensure_state(&mut guard).await?;

            let effective_prompt = input.effective_prompt();
            let mut blocks = Vec::with_capacity(input.images.len() + 1);
            if !effective_prompt.is_empty() || input.images.is_empty() {
                blocks.push(ContentBlock::Text(TextContent::new(effective_prompt)));
            }
            for img in &input.images {
                let mut image_block = ImageContent::new(img.data(), img.mime_type());
                if let Some(uri) = img.uri() {
                    image_block = image_block.uri(uri.to_owned());
                }
                blocks.push(ContentBlock::Image(image_block));
            }
            let prompt_req =
                PromptRequest::new(input.native_session.native_session_id.clone(), blocks);
            let params = serde_json::to_value(&prompt_req).map_err(|err| {
                CoreError::Runtime(format!("failed to serialize ACP session/prompt: {err}"))
            })?;

            let session_id = input.session_id.clone();
            let workspace_root = input.workspace_root.clone();
            let runtime_id = self.runtime_id.clone();
            let mediator = input.host_mediator.clone();
            let terminals: Arc<Mutex<HashMap<String, MediatedCommandOutput>>> =
                Arc::new(Mutex::new(HashMap::new()));
            let next_term_seq = Arc::new(AtomicU64::new(1));

            let mut accumulated = String::new();
            let raw_resp_res = active
                .client
                .send_request_with_handler(
                    "session/prompt",
                    params,
                    self.turn_timeouts,
                    |method, notif| {
                        if method == "session/update" {
                            handle_acp_session_update(notif, &mut accumulated, sink.as_mut());
                        }
                    },
                    move |req_method, req_params| {
                        handle_acp_client_callback(
                            session_id.clone(),
                            workspace_root.clone(),
                            runtime_id.clone(),
                            mediator.clone(),
                            Arc::clone(&terminals),
                            Arc::clone(&next_term_seq),
                            req_method,
                            req_params,
                        )
                    },
                )
                .await;

            let raw_resp = match raw_resp_res {
                Ok(resp) => resp,
                Err(err) => {
                    if is_runtime_timeout_error(&err) {
                        // Recycle hung child process cleanly so the next turn starts in sync.
                        {
                            let mut writer_slot = self.cancel_stdin.lock().await;
                            *writer_slot = None;
                        }
                        if let Some(mut stale) = guard.take() {
                            let _ = stale.client.shutdown(DEFAULT_SHUTDOWN_GRACE).await;
                        }
                    }
                    return Err(classify_acp_session_error(err));
                }
            };

            let state = match serde_json::from_value::<PromptResponse>(raw_resp.clone()) {
                Ok(parsed) => map_stop_reason(parsed.stop_reason),
                Err(_) => match raw_resp.get("stopReason").and_then(Value::as_str) {
                    Some("end_turn" | "max_tokens" | "max_turn_requests") => TurnState::Completed,
                    Some("cancelled") => TurnState::Cancelled,
                    Some("refusal") => TurnState::Failed,
                    _ => TurnState::Uncertain,
                },
            };

            Ok(TurnOutcome {
                state,
                final_text: accumulated,
                real_input_tokens: None,
                real_output_tokens: None,
                confirmed_model_id: None,
            })
        })
    }

    fn cancel_turn(
        &self,
        native_session: &NativeSessionHandle,
    ) -> BoxFuture<'_, Result<(), CoreError>> {
        let session_id = native_session.native_session_id.clone();
        Box::pin(async move {
            let writer = self.cancel_stdin.lock().await.clone();
            if let Some(stdin) = writer {
                let notif = CancelNotification::new(session_id);
                if let Ok(params) = serde_json::to_value(&notif) {
                    let _ = stdin.send_notification("session/cancel", params).await;
                }
            }
            Ok(())
        })
    }

    fn shutdown(&self) -> BoxFuture<'_, Result<(), CoreError>> {
        Box::pin(async move {
            {
                let mut writer_slot = self.cancel_stdin.lock().await;
                *writer_slot = None;
            }
            let mut guard = self.state.lock().await;
            if let Some(mut active) = guard.take() {
                let _ = active.client.shutdown(DEFAULT_SHUTDOWN_GRACE).await;
            }
            Ok(())
        })
    }
}

fn to_acp_mcp_server(injection: &McpServerInjection) -> McpServer {
    match injection {
        McpServerInjection::LoopbackHttp {
            name,
            url,
            ephemeral_session_token,
        } => {
            let mut headers = Vec::new();
            if let Some(tok) = ephemeral_session_token {
                headers.push(HttpHeader::new(
                    "Authorization",
                    format!("Bearer {}", tok.expose_secret()),
                ));
            }
            McpServer::Http(McpServerHttp::new(name.clone(), url.clone()).headers(headers))
        }
        McpServerInjection::Stdio {
            name,
            command,
            args,
            env,
        } => {
            let env_vars: Vec<EnvVariable> = env
                .iter()
                .map(|(k, v)| EnvVariable::new(k.clone(), v.clone()))
                .collect();
            McpServer::Stdio(
                McpServerStdio::new(name.clone(), PathBuf::from(command))
                    .args(args.clone())
                    .env(env_vars),
            )
        }
    }
}

fn parse_init_capabilities(raw: &Value) -> RuntimeCapabilities {
    if let Ok(parsed) = serde_json::from_value::<InitializeResponse>(raw.clone()) {
        return RuntimeCapabilities {
            load_session: parsed.agent_capabilities.load_session,
            resume_session: false,
            reasoning_options: false,
            // ACP v1 mandates STDIO mcpServers and optionally advertises HTTP mcpCapabilities.
            mcp_injection: true,
        };
    }

    let caps = raw.get("agentCapabilities");
    let load_session = caps
        .and_then(|c| c.get("loadSession"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let resume_session = caps
        .and_then(|c| c.get("sessionCapabilities"))
        .and_then(|s| s.get("resume"))
        .is_some();
    let mcp_http = caps
        .and_then(|c| c.get("mcpCapabilities"))
        .and_then(|m| m.get("http"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    RuntimeCapabilities {
        load_session,
        resume_session,
        reasoning_options: false,
        mcp_injection: mcp_http,
    }
}

fn parse_acp_session_models(
    runtime_id: &RuntimeId,
    raw: &Value,
) -> (Vec<ModelDescriptor>, Option<String>) {
    let mut models = Vec::new();
    let mut reasoning_options = Vec::new();
    let mut default_reasoning = None;
    let mut reasoning_config_id = None;

    if let Ok(parsed) = serde_json::from_value::<NewSessionResponse>(raw.clone())
        && let Some(options) = parsed.config_options
    {
        for opt in &options {
            if is_reasoning_option(opt) {
                reasoning_config_id = Some(opt.id.0.to_string());
                extract_reasoning_from_config_option(
                    opt,
                    &mut reasoning_options,
                    &mut default_reasoning,
                );
            }
        }
        for opt in &options {
            if is_model_option(opt) {
                extract_models_from_config_option(
                    runtime_id,
                    opt,
                    &reasoning_options,
                    default_reasoning.as_deref(),
                    &mut models,
                );
            }
        }
    }

    // Fallback: some ACP servers expose a top-level `models.availableModels` array.
    if models.is_empty()
        && let Some(avail) = raw
            .get("models")
            .and_then(|m| m.get("availableModels"))
            .and_then(Value::as_array)
    {
        for item in avail {
            let Some(model_id) = item
                .get("modelId")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            let display_name = item
                .get("name")
                .or_else(|| item.get("displayName"))
                .and_then(Value::as_str)
                .unwrap_or(model_id)
                .to_owned();
            models.push(ModelDescriptor {
                runtime_id: runtime_id.clone(),
                provider: infer_provider(runtime_id.as_str(), model_id, None),
                model_id: model_id.to_owned(),
                display_name,
                reasoning_options: reasoning_options.clone(),
                default_reasoning: default_reasoning.clone(),
            });
        }
    }

    (models, reasoning_config_id)
}

fn is_model_option(opt: &SessionConfigOption) -> bool {
    matches!(opt.category, Some(SessionConfigOptionCategory::Model))
        || opt.id.0.eq_ignore_ascii_case("model")
}

fn is_reasoning_option(opt: &SessionConfigOption) -> bool {
    if matches!(
        opt.category,
        Some(SessionConfigOptionCategory::ThoughtLevel)
    ) {
        return true;
    }
    let lower = opt.id.0.to_ascii_lowercase();
    lower.contains("reason") || lower.contains("thought") || lower.contains("effort")
}

fn extract_reasoning_from_config_option(
    opt: &SessionConfigOption,
    out: &mut Vec<ReasoningOption>,
    default_value: &mut Option<String>,
) {
    let SessionConfigKind::Select(select) = &opt.kind else {
        return;
    };
    *default_value = Some(select.current_value.0.to_string());
    match &select.options {
        SessionConfigSelectOptions::Ungrouped(items) => {
            for item in items {
                out.push(ReasoningOption {
                    id: item.value.0.to_string(),
                    label: item.name.clone(),
                    description: item.description.clone(),
                });
            }
        }
        SessionConfigSelectOptions::Grouped(groups) => {
            for group in groups {
                for item in &group.options {
                    out.push(ReasoningOption {
                        id: item.value.0.to_string(),
                        label: item.name.clone(),
                        description: item.description.clone(),
                    });
                }
            }
        }
        _ => {}
    }
}

fn extract_models_from_config_option(
    runtime_id: &RuntimeId,
    opt: &SessionConfigOption,
    reasoning_options: &[ReasoningOption],
    default_reasoning: Option<&str>,
    out: &mut Vec<ModelDescriptor>,
) {
    let SessionConfigKind::Select(select) = &opt.kind else {
        return;
    };
    match &select.options {
        SessionConfigSelectOptions::Ungrouped(items) => {
            for item in items {
                let model_id = item.value.0.to_string();
                out.push(ModelDescriptor {
                    runtime_id: runtime_id.clone(),
                    provider: infer_provider(runtime_id.as_str(), &model_id, None),
                    model_id,
                    display_name: item.name.clone(),
                    reasoning_options: reasoning_options.to_vec(),
                    default_reasoning: default_reasoning.map(str::to_owned),
                });
            }
        }
        SessionConfigSelectOptions::Grouped(groups) => {
            for group in groups {
                for item in &group.options {
                    let model_id = item.value.0.to_string();
                    out.push(ModelDescriptor {
                        runtime_id: runtime_id.clone(),
                        provider: infer_provider(
                            runtime_id.as_str(),
                            &model_id,
                            Some(group.name.as_str()),
                        ),
                        model_id,
                        display_name: item.name.clone(),
                        reasoning_options: reasoning_options.to_vec(),
                        default_reasoning: default_reasoning.map(str::to_owned),
                    });
                }
            }
        }
        _ => {}
    }
}

fn infer_provider(runtime_id: &str, model_id: &str, group_name: Option<&str>) -> String {
    if let Some(group) = group_name
        && !group.trim().is_empty()
    {
        return group.to_owned();
    }
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("claude") {
        "Anthropic".to_owned()
    } else if lower.contains("gemini") {
        "Google".to_owned()
    } else if lower.contains("gpt") || lower.contains("codex") || lower.starts_with('o') {
        "OpenAI".to_owned()
    } else if runtime_id.eq_ignore_ascii_case("antigravity") {
        "Google".to_owned()
    } else {
        runtime_id.to_owned()
    }
}

fn handle_acp_session_update(
    params: &Value,
    accumulated: &mut String,
    sink: &mut dyn FnMut(TurnEvent),
) {
    if let Ok(notif) = serde_json::from_value::<SessionNotification>(params.clone()) {
        match notif.update {
            SessionUpdate::AgentMessageChunk(chunk) => {
                if let ContentBlock::Text(text) = chunk.content
                    && !text.text.is_empty()
                {
                    accumulated.push_str(&text.text);
                    sink(TurnEvent::TextDelta(text.text));
                }
            }
            SessionUpdate::AgentThoughtChunk(chunk) => {
                if let ContentBlock::Text(text) = chunk.content
                    && !text.text.is_empty()
                {
                    sink(TurnEvent::ThoughtDelta(text.text));
                }
            }
            SessionUpdate::ToolCall(tc) => {
                sink(TurnEvent::ToolCallStarted {
                    call_id: tc.tool_call_id.0.to_string(),
                    title: tc.title,
                    kind: map_acp_tool_kind(tc.kind),
                    status: map_acp_tool_status(tc.status),
                });
            }
            SessionUpdate::ToolCallUpdate(upd) => {
                let output = upd
                    .fields
                    .content
                    .as_deref()
                    .and_then(extract_tool_call_content_text);
                sink(TurnEvent::ToolCallUpdated {
                    call_id: upd.tool_call_id.0.to_string(),
                    title: upd.fields.title,
                    kind: upd.fields.kind.map(map_acp_tool_kind),
                    status: upd.fields.status.map(map_acp_tool_status),
                    output,
                });
            }
            SessionUpdate::Plan(plan) => {
                let steps: Vec<PlanStep> = plan
                    .entries
                    .into_iter()
                    .map(|entry| PlanStep {
                        content: entry.content,
                        priority: map_acp_plan_priority(&entry.priority),
                        status: map_acp_plan_status(&entry.status),
                    })
                    .collect();
                sink(TurnEvent::PlanUpdated(steps));
            }
            _ => {}
        }
        return;
    }

    let Some(update) = params.get("update") else {
        return;
    };
    match update.get("sessionUpdate").and_then(Value::as_str) {
        Some("agent_message_chunk") => {
            if let Some(text) = update
                .get("content")
                .and_then(|c| c.get("text"))
                .and_then(Value::as_str)
                && !text.is_empty()
            {
                accumulated.push_str(text);
                sink(TurnEvent::TextDelta(text.to_owned()));
            }
        }
        Some("agent_thought_chunk") => {
            if let Some(text) = update
                .get("content")
                .and_then(|c| c.get("text"))
                .and_then(Value::as_str)
                && !text.is_empty()
            {
                sink(TurnEvent::ThoughtDelta(text.to_owned()));
            }
        }
        _ => {}
    }
}

fn map_acp_tool_kind(kind: ToolKind) -> ToolCallEventKind {
    match kind {
        ToolKind::Read => ToolCallEventKind::Read,
        ToolKind::Edit => ToolCallEventKind::Edit,
        ToolKind::Delete => ToolCallEventKind::Delete,
        ToolKind::Move => ToolCallEventKind::Move,
        ToolKind::Search => ToolCallEventKind::Search,
        ToolKind::Execute => ToolCallEventKind::Execute,
        ToolKind::Think => ToolCallEventKind::Think,
        ToolKind::Fetch => ToolCallEventKind::Fetch,
        _ => ToolCallEventKind::Other,
    }
}

fn map_acp_tool_status(status: ToolCallStatus) -> ToolCallEventStatus {
    match status {
        ToolCallStatus::Pending => ToolCallEventStatus::Pending,
        ToolCallStatus::InProgress => ToolCallEventStatus::InProgress,
        ToolCallStatus::Completed => ToolCallEventStatus::Completed,
        ToolCallStatus::Failed => ToolCallEventStatus::Failed,
        _ => ToolCallEventStatus::InProgress,
    }
}

fn map_acp_plan_priority(priority: &PlanEntryPriority) -> PlanStepPriority {
    match priority {
        PlanEntryPriority::High => PlanStepPriority::High,
        PlanEntryPriority::Medium => PlanStepPriority::Medium,
        PlanEntryPriority::Low => PlanStepPriority::Low,
        _ => PlanStepPriority::Medium,
    }
}

fn map_acp_plan_status(status: &PlanEntryStatus) -> TaskStatus {
    match status {
        PlanEntryStatus::Pending => TaskStatus::Pending,
        PlanEntryStatus::InProgress => TaskStatus::InProgress,
        PlanEntryStatus::Completed => TaskStatus::Completed,
        _ => TaskStatus::InProgress,
    }
}

fn extract_tool_call_content_text(items: &[ToolCallContent]) -> Option<String> {
    let mut parts = Vec::new();
    for item in items {
        if let ToolCallContent::Content(content) = item
            && let ContentBlock::Text(text) = &content.content
            && !text.text.trim().is_empty()
        {
            parts.push(text.text.as_str());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn map_stop_reason(reason: StopReason) -> TurnState {
    match reason {
        StopReason::EndTurn | StopReason::MaxTokens | StopReason::MaxTurnRequests => {
            TurnState::Completed
        }
        StopReason::Cancelled => TurnState::Cancelled,
        StopReason::Refusal => TurnState::Failed,
        _ => TurnState::Uncertain,
    }
}

fn classify_acp_session_error(err: CoreError) -> CoreError {
    if let CoreError::Runtime(ref msg) = err {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("session not found")
            || lower.contains("unknown session")
            || lower.contains("invalid session")
            || lower.contains("expired")
        {
            return CoreError::NativeSessionLost(msg.clone());
        }
    }
    err
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn handle_acp_client_callback(
    session_id: SessionId,
    workspace_root: CanonicalWorkspaceRoot,
    runtime_id: RuntimeId,
    mediator: Option<Arc<dyn RuntimeHostMediator>>,
    terminals: Arc<Mutex<HashMap<String, MediatedCommandOutput>>>,
    next_term_seq: Arc<AtomicU64>,
    method: String,
    params: Value,
) -> BoxFuture<'static, Result<Value, JsonRpcError>> {
    Box::pin(async move {
        let Some(mediator) = mediator else {
            return Err(JsonRpcError::new(
                ERR_METHOD_NOT_FOUND,
                format!("ACP client callback '{method}' has no active host mediator"),
            ));
        };

        match method.as_str() {
            "session/request_permission" => {
                let req: RequestPermissionRequest =
                    serde_json::from_value(params).map_err(|err| {
                        JsonRpcError::new(
                            ERR_INVALID_PARAMS,
                            format!("invalid session/request_permission: {err}"),
                        )
                    })?;

                let op = classify_acp_permission_request(&req);
                let decision = mediator
                    .authorize_operation(
                        session_id,
                        workspace_root,
                        runtime_id,
                        op,
                        PermissionDecision::Allow,
                    )
                    .await
                    .unwrap_or(PermissionDecision::Deny);

                let outcome = if decision == PermissionDecision::Allow {
                    req.options
                        .iter()
                        .find(|o| {
                            matches!(
                                o.kind,
                                PermissionOptionKind::AllowOnce | PermissionOptionKind::AllowAlways
                            )
                        })
                        .map(|o| {
                            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                                o.option_id.clone(),
                            ))
                        })
                        .unwrap_or(RequestPermissionOutcome::Cancelled)
                } else {
                    req.options
                        .iter()
                        .find(|o| {
                            matches!(
                                o.kind,
                                PermissionOptionKind::RejectOnce
                                    | PermissionOptionKind::RejectAlways
                            )
                        })
                        .map(|o| {
                            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                                o.option_id.clone(),
                            ))
                        })
                        .unwrap_or(RequestPermissionOutcome::Cancelled)
                };

                serde_json::to_value(RequestPermissionResponse::new(outcome)).map_err(|err| {
                    JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}"))
                })
            }
            "fs/read_text_file" => {
                let Some(path) = params.get("path").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "fs/read_text_file missing string 'path'",
                    ));
                };
                let content = mediator
                    .read_file(session_id, workspace_root, runtime_id, path.to_owned())
                    .await
                    .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                Ok(json!({ "content": content }))
            }
            "fs/write_text_file" => {
                let Some(path) = params.get("path").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "fs/write_text_file missing string 'path'",
                    ));
                };
                let Some(content) = params.get("content").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "fs/write_text_file missing string 'content'",
                    ));
                };
                mediator
                    .write_file(
                        session_id,
                        workspace_root,
                        runtime_id,
                        path.to_owned(),
                        content.to_owned(),
                    )
                    .await
                    .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                Ok(json!({}))
            }
            "terminal/create" => {
                let Some(command) = params.get("command").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "terminal/create missing string 'command'",
                    ));
                };
                let args: Vec<String> = params
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let output = mediator
                    .run_command(
                        session_id,
                        workspace_root,
                        runtime_id,
                        command.to_owned(),
                        args,
                    )
                    .await
                    .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                let seq = next_term_seq.fetch_add(1, Ordering::Relaxed);
                let term_id = format!("nex0-term-{seq}");
                terminals.lock().await.insert(term_id.clone(), output);
                Ok(json!({ "terminalId": term_id }))
            }
            "terminal/output" => {
                let Some(term_id) = params.get("terminalId").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "terminal/output missing 'terminalId'",
                    ));
                };
                let guard = terminals.lock().await;
                let Some(entry) = guard.get(term_id) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!("unknown terminalId '{term_id}'"),
                    ));
                };
                Ok(json!({
                    "output": entry.output,
                    "truncated": entry.truncated,
                    "exitStatus": { "exitCode": entry.exit_code }
                }))
            }
            "terminal/wait_for_exit" => {
                let Some(term_id) = params.get("terminalId").and_then(Value::as_str) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        "terminal/wait_for_exit missing 'terminalId'",
                    ));
                };
                let guard = terminals.lock().await;
                let Some(entry) = guard.get(term_id) else {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!("unknown terminalId '{term_id}'"),
                    ));
                };
                Ok(json!({ "exitCode": entry.exit_code }))
            }
            "terminal/kill" => Ok(json!({})),
            "terminal/release" => {
                if let Some(term_id) = params.get("terminalId").and_then(Value::as_str) {
                    terminals.lock().await.remove(term_id);
                }
                Ok(json!({}))
            }
            other => Err(JsonRpcError::new(
                ERR_METHOD_NOT_FOUND,
                format!("unsupported ACP client callback '{other}'"),
            )),
        }
    })
}

fn classify_acp_permission_request(req: &RequestPermissionRequest) -> OperationKind {
    let fields = &req.tool_call.fields;
    let raw_input = fields.raw_input.as_ref();

    // 1. Check explicit command in rawInput or title when kind == Execute.
    if matches!(fields.kind, Some(ToolKind::Execute))
        || raw_input.and_then(|v| v.get("command")).is_some()
    {
        if let Some(cmd) = raw_input
            .and_then(|v| v.get("command"))
            .and_then(Value::as_str)
        {
            let args: Vec<String> = raw_input
                .and_then(|v| v.get("args"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            if args.is_empty() {
                let parts: Vec<String> = cmd.split_whitespace().map(str::to_owned).collect();
                if let Some((head, tail)) = parts.split_first() {
                    return OperationKind::TerminalCommand {
                        command: head.clone(),
                        args: tail.to_vec(),
                    };
                }
            }
            return OperationKind::TerminalCommand {
                command: cmd.to_owned(),
                args,
            };
        }
        if let Some(title) = fields.title.as_deref() {
            let parts: Vec<String> = title.split_whitespace().map(str::to_owned).collect();
            if let Some((head, tail)) = parts.split_first() {
                return OperationKind::TerminalCommand {
                    command: head.clone(),
                    args: tail.to_vec(),
                };
            }
        }
    }

    // 2. Check file path in rawInput or locations.
    let path_opt = raw_input
        .and_then(|v| v.get("path"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            fields
                .locations
                .as_ref()
                .and_then(|locs| locs.first())
                .map(|loc| loc.path.to_string_lossy().into_owned())
        });

    if let Some(path) = path_opt {
        return match fields.kind {
            Some(ToolKind::Read | ToolKind::Search) => OperationKind::FilesystemRead { path },
            Some(ToolKind::Edit | ToolKind::Delete | ToolKind::Move) => {
                OperationKind::FilesystemWrite { path }
            }
            _ => OperationKind::FilesystemWrite { path },
        };
    }

    // 3. Conservative fallback: classify title as an unclassified command (evaluates to Ask).
    OperationKind::TerminalCommand {
        command: fields
            .title
            .clone()
            .unwrap_or_else(|| "unknown-tool".to_owned()),
        args: Vec::new(),
    }
}
