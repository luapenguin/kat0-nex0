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
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ContentBlock, EmbeddedResource,
    EmbeddedResourceResource, EnvVariable, FileSystemCapabilities, HttpHeader, ImageContent,
    Implementation, InitializeRequest, InitializeResponse, McpServer, McpServerHttp,
    McpServerStdio, NewSessionRequest, NewSessionResponse, PermissionOptionKind, PlanEntryPriority,
    PlanEntryStatus, PromptRequest, PromptResponse, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, ResourceLink, SelectedPermissionOutcome,
    SessionConfigKind, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigSelectOptions, SessionNotification, SessionUpdate, StopReason, TextContent,
    TextResourceContents, ToolCallContent, ToolCallStatus, ToolKind,
};
use kat0_nex0_core::config::{AgentConfig, PayloadLimits};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::jsonrpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, JsonRpcError,
};
use kat0_nex0_core::mcp::McpServerInjection;
use kat0_nex0_core::permissions::{
    CanonicalWorkspaceRoot, NativeSandboxPolicy, OperationKind, PermissionDecision,
    has_shell_metacharacters,
};
use kat0_nex0_core::redaction::WireTracer;
use kat0_nex0_core::runtime::{
    BoxFuture, ConfirmedSessionConfig, MediatedCommandOutput, ModeOption, ModelDescriptor,
    NativeSessionHandle, PlanStep, PlanStepPriority, PromptInput, PromptResourceKind,
    ReasoningOption, RuntimeAdapter, RuntimeCapabilities, RuntimeCatalog, RuntimeHostMediator,
    SessionConfigRequest, ToolCallEventKind, ToolCallEventStatus, ToolDiff, ToolLocation,
    TurnEvent, TurnEventSink, TurnOutcome, classify_runtime_error,
};
use kat0_nex0_core::session::{RuntimeId, SessionId, TaskStatus, TurnState};
use kat0_nex0_core::time::now_epoch_ms;
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::jsonrpc::{
    ChildJsonRpcClient, ChildJsonRpcSpawn, ChildStdinHandle, TurnTimeouts, is_runtime_timeout_error,
};
use crate::probe_runtime_with_timeout;
use crate::supervisor::DEFAULT_SHUTDOWN_GRACE;

const ACP_RPC_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_ACP_TURN_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_ACP_TURN_MAX_TIMEOUT: Duration = Duration::from_secs(1_800);

#[derive(Debug, Clone)]
struct AppliedAcpSessionConfig {
    model_id: String,
    reasoning_effort: Option<String>,
    available_reasoning_values: Vec<String>,
    reasoning_option_absent: bool,
    mode_id: Option<String>,
    mode_option_absent: bool,
    verified_by_runtime: bool,
}

#[derive(Debug, Default, Clone)]
struct AcpConfigSnapshot {
    has_config_options: bool,
    model_config_id: Option<String>,
    current_model: Option<String>,
    reasoning_config_id: Option<String>,
    current_reasoning: Option<String>,
    reasoning_values: Vec<String>,
    mode_config_id: Option<String>,
    current_mode: Option<String>,
    modes: Vec<ModeOption>,
    has_legacy_models: bool,
    has_legacy_modes: bool,
}

#[derive(Debug)]
struct ActiveAcpState {
    client: ChildJsonRpcClient,
    capabilities: RuntimeCapabilities,
    model_config_id: Option<String>,
    reasoning_config_id: Option<String>,
    mode_config_id: Option<String>,
    uses_legacy_set_model: bool,
    uses_legacy_set_mode: bool,
    applied_configs: HashMap<String, AppliedAcpSessionConfig>,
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
    blocked_env_vars: Vec<String>,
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
            blocked_env_vars: Vec::new(),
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

    /// Configures environment variable names stripped from the child process environment.
    #[must_use]
    pub fn with_blocked_env_vars(mut self, vars: Vec<String>) -> Self {
        self.blocked_env_vars = vars;
        self
    }

    async fn spawn_and_initialize(&self) -> Result<ActiveAcpState, CoreError> {
        let mut client = ChildJsonRpcClient::spawn_with_env(ChildJsonRpcSpawn {
            channel: "acp-child",
            program: &self.config.command,
            args: &self.config.args,
            extra_env: &[],
            blocked_env_vars: &self.blocked_env_vars,
            limits: self.limits,
            tracer: self.tracer.clone(),
        })?;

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
            model_config_id: None,
            reasoning_config_id: None,
            mode_config_id: None,
            uses_legacy_set_model: false,
            uses_legacy_set_mode: false,
            applied_configs: HashMap::new(),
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
                self.blocked_env_vars.clone(),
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
            let snapshot = parse_acp_config_snapshot(&raw_session);
            let default_mode = resolve_default_mode(&snapshot.modes, snapshot.current_mode);
            let mut caps = active.capabilities;
            caps.reasoning_options = reasoning_config_id.is_some()
                || models.iter().any(|m| !m.reasoning_options.is_empty());

            Ok(RuntimeCatalog {
                runtime_id: self.runtime_id.clone(),
                binary_version: version,
                capabilities: caps,
                models,
                modes: snapshot.modes,
                default_mode,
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

            let snapshot = parse_acp_config_snapshot(&raw);
            if snapshot.model_config_id.is_some() {
                active.model_config_id = snapshot.model_config_id.clone();
            }
            if snapshot.reasoning_config_id.is_some() {
                active.reasoning_config_id = snapshot.reasoning_config_id.clone();
            }
            if snapshot.mode_config_id.is_some() {
                active.mode_config_id = snapshot.mode_config_id.clone();
            }
            if !snapshot.has_config_options && snapshot.has_legacy_models {
                active.uses_legacy_set_model = true;
            }
            if snapshot.mode_config_id.is_none() && snapshot.has_legacy_modes {
                active.uses_legacy_set_mode = true;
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

            if snapshot.current_model.is_some() || snapshot.current_mode.is_some() {
                let verified_initial = snapshot.has_config_options;
                active.applied_configs.insert(
                    session_id.clone(),
                    AppliedAcpSessionConfig {
                        model_id: snapshot.current_model.unwrap_or_default(),
                        reasoning_effort: snapshot.current_reasoning,
                        available_reasoning_values: snapshot.reasoning_values,
                        reasoning_option_absent: snapshot.has_config_options
                            && snapshot.reasoning_config_id.is_none(),
                        mode_id: snapshot.current_mode,
                        mode_option_absent: snapshot.has_config_options
                            && snapshot.mode_config_id.is_none()
                            && !snapshot.has_legacy_modes,
                        verified_by_runtime: verified_initial,
                    },
                );
            }

            if !model_id.is_empty() || reasoning_effort.is_some() {
                apply_acp_session_config(
                    active,
                    &session_id,
                    &model_id,
                    reasoning_effort.as_deref(),
                    None,
                )
                .await?;
            }

            Ok(NativeSessionHandle {
                runtime_id: self.runtime_id.clone(),
                native_session_id: session_id,
            })
        })
    }

    fn configure_session(
        &self,
        native_session: &NativeSessionHandle,
        config: SessionConfigRequest<'_>,
    ) -> BoxFuture<'_, Result<ConfirmedSessionConfig, CoreError>> {
        let native_session_id = native_session.native_session_id.clone();
        let model_id = config.model_id.to_owned();
        let reasoning_effort = config.reasoning_effort.map(str::to_owned);
        let mode_id = config.mode_id.map(str::to_owned);
        Box::pin(async move {
            let mut guard = self.state.lock().await;
            let active = self.ensure_state(&mut guard).await?;
            apply_acp_session_config(
                active,
                &native_session_id,
                &model_id,
                reasoning_effort.as_deref(),
                mode_id.as_deref(),
            )
            .await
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

            // Defensively ensure the native ACP session has the requested model,
            // compatible reasoning level, and native mode applied before `session/prompt`.
            let confirmed_config = if !input.model_id.is_empty()
                || input.reasoning_effort.is_some()
                || input.mode_id.is_some()
            {
                Some(
                    apply_acp_session_config(
                        active,
                        &input.native_session.native_session_id,
                        &input.model_id,
                        input.reasoning_effort.as_deref(),
                        input.mode_id.as_deref(),
                    )
                    .await?,
                )
            } else {
                None
            };

            let effective_prompt = input.effective_prompt();
            let mut blocks =
                Vec::with_capacity(input.images.len() + input.embedded_resources.len() + 1);
            if !effective_prompt.is_empty()
                || (input.images.is_empty() && input.embedded_resources.is_empty())
            {
                blocks.push(ContentBlock::Text(TextContent::new(effective_prompt)));
            }
            for resource in &input.embedded_resources {
                match resource.kind() {
                    PromptResourceKind::EmbeddedText => {
                        let mut text_res = TextResourceContents::new(
                            resource.text().unwrap_or_default(),
                            resource.uri(),
                        );
                        if let Some(mime) = resource.mime_type() {
                            text_res = text_res.mime_type(mime.to_owned());
                        }
                        blocks.push(ContentBlock::Resource(EmbeddedResource::new(
                            EmbeddedResourceResource::TextResourceContents(text_res),
                        )));
                    }
                    PromptResourceKind::ResourceLink => {
                        let mut link = ResourceLink::new(
                            resource.name().unwrap_or(resource.uri()),
                            resource.uri(),
                        );
                        if let Some(mime) = resource.mime_type() {
                            link = link.mime_type(mime.to_owned());
                        }
                        blocks.push(ContentBlock::ResourceLink(link));
                    }
                }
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
            let mut params = serde_json::to_value(&prompt_req).map_err(|err| {
                CoreError::Runtime(format!("failed to serialize ACP session/prompt: {err}"))
            })?;
            if let Some(ref traceparent) = input.traceparent
                && let Some(obj) = params.as_object_mut()
            {
                let meta_entry = obj
                    .entry("_meta".to_owned())
                    .or_insert_with(|| serde_json::json!({}));
                if let Some(meta_obj) = meta_entry.as_object_mut() {
                    meta_obj.insert(
                        "traceparent".to_owned(),
                        Value::String(traceparent.as_str().to_owned()),
                    );
                }
            }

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
                            AcpCallbackContext {
                                session_id: session_id.clone(),
                                workspace_root: workspace_root.clone(),
                                runtime_id: runtime_id.clone(),
                                mediator: mediator.clone(),
                                terminals: Arc::clone(&terminals),
                                next_term_seq: Arc::clone(&next_term_seq),
                            },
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

            let confirmed_model_id = confirmed_config
                .map(|cfg| cfg.model_id)
                .or_else(|| {
                    active
                        .applied_configs
                        .get(&input.native_session.native_session_id)
                        .map(|cfg| cfg.model_id.clone())
                })
                .or_else(|| (!input.model_id.is_empty()).then_some(input.model_id));

            Ok(TurnOutcome {
                state,
                final_text: accumulated,
                real_input_tokens: None,
                real_output_tokens: None,
                confirmed_model_id,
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
                if let Ok(params) = serde_json::to_value(&notif)
                    && let Err(err) = stdin.send_notification("session/cancel", params).await
                {
                    tracing::warn!("failed sending ACP session/cancel notification: {err}");
                    return Err(err);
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

fn is_method_not_found_error(err: &CoreError) -> bool {
    match err {
        CoreError::Runtime(msg) => {
            let lower = msg.to_ascii_lowercase();
            lower.contains("-32601") || lower.contains("method not found")
        }
        _ => false,
    }
}

/// Applies `model_id` first, then a compatible `reasoning_effort`, and finally
/// `mode_id` to an open ACP native session, verifying the runtime's response
/// instead of ignoring errors.
///
/// Empirically verified against `agy acp 1.5.28`:
/// - `session/set_config_option` (`configId: "model"`) echoes updated `configOptions`
///   including model-specific `thought_level.options` (for example `gemini-4-neon`
///   supports `xhigh`, while `gemini-4-carbon` and `claude-opus-5-5` cap at `high`)
///   and preserves the active `mode`.
/// - `session/set_config_option` (`configId: "mode"`) echoes updated `configOptions`
///   with confirmed `currentValue`; legacy ACP servers fall back to `session/set_mode`.
/// - Unknown models or modes fail explicitly with JSON-RPC `-32602`.
/// - Servers that do not advertise `configOptions` for model selection (or return
///   `-32601`) fall back explicitly to `session/set_model`.
async fn apply_acp_session_config(
    active: &mut ActiveAcpState,
    native_session_id: &str,
    requested_model_id: &str,
    requested_reasoning: Option<&str>,
    requested_mode: Option<&str>,
) -> Result<ConfirmedSessionConfig, CoreError> {
    let existing = active.applied_configs.get(native_session_id).cloned();

    // Fast path: requested model, reasoning, and mode are already active on this native session.
    if let Some(ref applied) = existing {
        let model_matches = requested_model_id.is_empty() || applied.model_id == requested_model_id;
        let reasoning_matches = match requested_reasoning {
            None => true,
            Some(_) if applied.reasoning_option_absent => true,
            Some(req) if applied.reasoning_effort.as_deref() == Some(req) => true,
            Some(req)
                if !applied.available_reasoning_values.is_empty()
                    && !applied.available_reasoning_values.iter().any(|v| v == req) =>
            {
                // Requested reasoning is unsupported by the currently active model;
                // runtime-clamped reasoning is already active.
                true
            }
            Some(_) => false,
        };
        let mode_matches = match requested_mode {
            None | Some("") => true,
            Some(_) if applied.mode_option_absent => true,
            Some(req) => applied.mode_id.as_deref() == Some(req),
        };
        if model_matches && reasoning_matches && mode_matches {
            return Ok(ConfirmedSessionConfig {
                model_id: applied.model_id.clone(),
                reasoning_effort: applied.reasoning_effort.clone(),
                confirmed_mode_id: applied.mode_id.clone(),
                verified_by_runtime: applied.verified_by_runtime,
            });
        }
    }

    let mut effective_model = existing
        .as_ref()
        .map(|a| a.model_id.clone())
        .unwrap_or_default();
    let mut effective_reasoning = existing.as_ref().and_then(|a| a.reasoning_effort.clone());
    let mut available_reasoning = existing
        .as_ref()
        .map(|a| a.available_reasoning_values.clone())
        .unwrap_or_default();
    let mut reasoning_option_absent = existing.as_ref().is_some_and(|a| a.reasoning_option_absent);
    let mut effective_mode = existing.as_ref().and_then(|a| a.mode_id.clone());
    let mut mode_option_absent = existing.as_ref().is_some_and(|a| a.mode_option_absent);
    let mut verified_by_runtime = existing.as_ref().is_some_and(|a| a.verified_by_runtime);

    // 1. Apply model change FIRST so the runtime updates model-specific thought_level options.
    let need_model_switch = !requested_model_id.is_empty() && effective_model != requested_model_id;
    if need_model_switch {
        let model_resp = if active.uses_legacy_set_model {
            active
                .client
                .send_request(
                    "session/set_model",
                    json!({
                        "sessionId": native_session_id,
                        "modelId": requested_model_id,
                    }),
                    ACP_RPC_TIMEOUT,
                    |_, _| {},
                )
                .await
                .map_err(classify_acp_session_error)?
        } else {
            let model_cfg_id = active.model_config_id.as_deref().unwrap_or("model");
            let set_model = json!({
                "sessionId": native_session_id,
                "configId": model_cfg_id,
                "value": requested_model_id,
            });
            match active
                .client
                .send_request(
                    "session/set_config_option",
                    set_model,
                    ACP_RPC_TIMEOUT,
                    |_, _| {},
                )
                .await
            {
                Ok(resp) => resp,
                Err(err) if is_method_not_found_error(&err) => {
                    let fallback_resp = active
                        .client
                        .send_request(
                            "session/set_model",
                            json!({
                                "sessionId": native_session_id,
                                "modelId": requested_model_id,
                            }),
                            ACP_RPC_TIMEOUT,
                            |_, _| {},
                        )
                        .await
                        .map_err(classify_acp_session_error)?;
                    active.uses_legacy_set_model = true;
                    fallback_resp
                }
                Err(err) => return Err(classify_acp_session_error(err)),
            }
        };

        let snap = parse_acp_config_snapshot(&model_resp);
        if snap.model_config_id.is_some() {
            active.model_config_id = snap.model_config_id.clone();
        }
        if snap.reasoning_config_id.is_some() {
            active.reasoning_config_id = snap.reasoning_config_id.clone();
        }

        if let Some(actual_model) = snap.current_model {
            if actual_model != requested_model_id {
                return Err(CoreError::Runtime(format!(
                    "ACP runtime did not confirm model switch to '{requested_model_id}'; active model remains '{actual_model}'"
                )));
            }
            effective_model = actual_model;
            verified_by_runtime = true;
        } else {
            effective_model = requested_model_id.to_owned();
            verified_by_runtime = false;
        }

        if snap.has_config_options {
            effective_reasoning = snap.current_reasoning;
            available_reasoning = snap.reasoning_values;
            reasoning_option_absent = snap.reasoning_config_id.is_none();
            if snap.mode_config_id.is_some() {
                active.mode_config_id = snap.mode_config_id.clone();
            }
            if snap.current_mode.is_some() {
                effective_mode = snap.current_mode;
            }
            mode_option_absent = snap.mode_config_id.is_none()
                && !snap.has_legacy_modes
                && !active.uses_legacy_set_mode;
        }
    } else if effective_model.is_empty() && !requested_model_id.is_empty() {
        effective_model = requested_model_id.to_owned();
    }

    // 2. Apply reasoning effort SECOND, respecting dynamic per-model option clamping.
    if let Some(req_effort) = requested_reasoning {
        if reasoning_option_absent {
            tracing::info!(
                "ACP model '{}' exposes no reasoning/thought_level option; omitting '{}'",
                effective_model,
                req_effort
            );
            effective_reasoning = None;
        } else if !available_reasoning.is_empty()
            && !available_reasoning.iter().any(|v| v == req_effort)
        {
            tracing::info!(
                "ACP model '{}' does not support reasoning '{}'; keeping runtime value {:?}",
                effective_model,
                req_effort,
                effective_reasoning
            );
        } else if effective_reasoning.as_deref() != Some(req_effort) {
            let reasoning_cfg_id = active
                .reasoning_config_id
                .as_deref()
                .unwrap_or("thought_level");
            let set_effort = json!({
                "sessionId": native_session_id,
                "configId": reasoning_cfg_id,
                "value": req_effort,
            });
            let effort_resp = active
                .client
                .send_request(
                    "session/set_config_option",
                    set_effort,
                    ACP_RPC_TIMEOUT,
                    |_, _| {},
                )
                .await
                .map_err(classify_acp_session_error)?;

            let snap = parse_acp_config_snapshot(&effort_resp);
            if let Some(actual_model) = snap.current_model
                && !effective_model.is_empty()
                && actual_model != effective_model
            {
                return Err(CoreError::Runtime(format!(
                    "ACP runtime changed active model unexpectedly to '{actual_model}' while applying reasoning '{req_effort}'"
                )));
            }
            if snap.has_config_options {
                if let Some(actual_reasoning) = snap.current_reasoning {
                    effective_reasoning = Some(actual_reasoning);
                } else {
                    effective_reasoning = Some(req_effort.to_owned());
                }
                if !snap.reasoning_values.is_empty() {
                    available_reasoning = snap.reasoning_values;
                }
                reasoning_option_absent = snap.reasoning_config_id.is_none();
                if snap.mode_config_id.is_some() {
                    active.mode_config_id = snap.mode_config_id.clone();
                }
                if snap.current_mode.is_some() {
                    effective_mode = snap.current_mode;
                }
                mode_option_absent = snap.mode_config_id.is_none()
                    && !snap.has_legacy_modes
                    && !active.uses_legacy_set_mode;
            } else {
                effective_reasoning = Some(req_effort.to_owned());
            }
        }
    }

    // 3. Apply native mode THIRD (modern `session/set_config_option` with explicit
    //    `session/set_mode` fallback on legacy ACP servers).
    if let Some(req_mode) = requested_mode.filter(|m| !m.is_empty()) {
        if mode_option_absent {
            tracing::info!(
                "ACP runtime exposes no mode option; omitting requested mode '{}'",
                req_mode
            );
            effective_mode = None;
        } else if effective_mode.as_deref() != Some(req_mode) {
            let mode_resp = if active.uses_legacy_set_mode {
                active
                    .client
                    .send_request(
                        "session/set_mode",
                        json!({
                            "sessionId": native_session_id,
                            "modeId": req_mode,
                        }),
                        ACP_RPC_TIMEOUT,
                        |_, _| {},
                    )
                    .await
                    .map_err(classify_acp_session_error)?
            } else {
                let mode_cfg_id = active.mode_config_id.as_deref().unwrap_or("mode");
                let set_mode = json!({
                    "sessionId": native_session_id,
                    "configId": mode_cfg_id,
                    "value": req_mode,
                });
                match active
                    .client
                    .send_request(
                        "session/set_config_option",
                        set_mode,
                        ACP_RPC_TIMEOUT,
                        |_, _| {},
                    )
                    .await
                {
                    Ok(resp) => resp,
                    Err(err) if is_method_not_found_error(&err) => {
                        let fallback_resp = active
                            .client
                            .send_request(
                                "session/set_mode",
                                json!({
                                    "sessionId": native_session_id,
                                    "modeId": req_mode,
                                }),
                                ACP_RPC_TIMEOUT,
                                |_, _| {},
                            )
                            .await
                            .map_err(classify_acp_session_error)?;
                        active.uses_legacy_set_mode = true;
                        fallback_resp
                    }
                    Err(err) => return Err(classify_acp_session_error(err)),
                }
            };

            let snap = parse_acp_config_snapshot(&mode_resp);
            if snap.mode_config_id.is_some() {
                active.mode_config_id = snap.mode_config_id.clone();
            }
            if let Some(actual_model) = snap.current_model
                && !effective_model.is_empty()
                && actual_model != effective_model
            {
                return Err(CoreError::Runtime(format!(
                    "ACP runtime changed active model unexpectedly to '{actual_model}' while applying mode '{req_mode}'"
                )));
            }
            if let Some(actual_mode) = snap.current_mode {
                if actual_mode != req_mode {
                    return Err(CoreError::Runtime(format!(
                        "ACP runtime did not confirm mode switch to '{req_mode}'; active mode remains '{actual_mode}'"
                    )));
                }
                effective_mode = Some(actual_mode);
                verified_by_runtime = true;
            } else {
                effective_mode = Some(req_mode.to_owned());
            }
        }
    }

    active.applied_configs.insert(
        native_session_id.to_owned(),
        AppliedAcpSessionConfig {
            model_id: effective_model.clone(),
            reasoning_effort: effective_reasoning.clone(),
            available_reasoning_values: available_reasoning,
            reasoning_option_absent,
            mode_id: effective_mode.clone(),
            mode_option_absent,
            verified_by_runtime,
        },
    );

    Ok(ConfirmedSessionConfig {
        model_id: effective_model,
        reasoning_effort: effective_reasoning,
        confirmed_mode_id: effective_mode,
        verified_by_runtime,
    })
}

fn parse_acp_config_snapshot(raw: &Value) -> AcpConfigSnapshot {
    let mut snapshot = AcpConfigSnapshot {
        has_legacy_models: raw
            .get("models")
            .and_then(|m| m.get("availableModels"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        has_legacy_modes: raw
            .get("modes")
            .and_then(|m| m.get("availableModes"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        ..AcpConfigSnapshot::default()
    };

    let options: Vec<SessionConfigOption> = raw
        .get("configOptions")
        .and_then(|v| serde_json::from_value::<Vec<SessionConfigOption>>(v.clone()).ok())
        .or_else(|| {
            serde_json::from_value::<NewSessionResponse>(raw.clone())
                .ok()
                .and_then(|parsed| parsed.config_options)
        })
        .unwrap_or_default();

    if !options.is_empty() {
        snapshot.has_config_options = true;
    }

    for opt in &options {
        if is_model_option(opt) {
            snapshot.model_config_id = Some(opt.id.0.to_string());
            if let SessionConfigKind::Select(select) = &opt.kind {
                snapshot.current_model = Some(select.current_value.0.to_string());
            }
        } else if is_reasoning_option(opt) {
            snapshot.reasoning_config_id = Some(opt.id.0.to_string());
            let mut extracted = Vec::new();
            extract_reasoning_from_config_option(
                opt,
                &mut extracted,
                &mut snapshot.current_reasoning,
            );
            snapshot.reasoning_values = extracted.into_iter().map(|r| r.id).collect();
        } else if is_mode_option(opt) {
            snapshot.mode_config_id = Some(opt.id.0.to_string());
            extract_modes_from_config_option(opt, &mut snapshot.modes, &mut snapshot.current_mode);
        }
    }

    if snapshot.current_model.is_none()
        && let Some(cur) = raw
            .get("models")
            .and_then(|m| m.get("currentModelId"))
            .and_then(Value::as_str)
    {
        snapshot.current_model = Some(cur.to_owned());
    }

    if snapshot.modes.is_empty() && snapshot.has_legacy_modes {
        let (legacy_modes, legacy_current) = extract_legacy_modes(raw);
        snapshot.modes = legacy_modes;
        if snapshot.current_mode.is_none() {
            snapshot.current_mode = legacy_current;
        }
    } else if snapshot.current_mode.is_none()
        && let Some(cur) = raw
            .get("modes")
            .and_then(|m| m.get("currentModeId"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        snapshot.current_mode = Some(cur.to_owned());
    }

    snapshot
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
                context_window_tokens: extract_acp_context_window(item),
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

fn is_mode_option(opt: &SessionConfigOption) -> bool {
    matches!(opt.category, Some(SessionConfigOptionCategory::Mode))
        || opt.id.0.eq_ignore_ascii_case("mode")
}

fn extract_modes_from_config_option(
    opt: &SessionConfigOption,
    out: &mut Vec<ModeOption>,
    default_value: &mut Option<String>,
) {
    let SessionConfigKind::Select(select) = &opt.kind else {
        return;
    };
    let current = select.current_value.0.to_string();
    if !current.trim().is_empty() {
        *default_value = Some(current);
    }
    match &select.options {
        SessionConfigSelectOptions::Ungrouped(items) => {
            for item in items {
                let id = item.value.0.to_string();
                if id.trim().is_empty() {
                    continue;
                }
                out.push(ModeOption {
                    id,
                    label: item.name.clone(),
                    description: item.description.clone(),
                });
            }
        }
        SessionConfigSelectOptions::Grouped(groups) => {
            for group in groups {
                for item in &group.options {
                    let id = item.value.0.to_string();
                    if id.trim().is_empty() {
                        continue;
                    }
                    out.push(ModeOption {
                        id,
                        label: item.name.clone(),
                        description: item.description.clone(),
                    });
                }
            }
        }
        _ => {}
    }
}

fn extract_legacy_modes(raw: &Value) -> (Vec<ModeOption>, Option<String>) {
    let Some(modes_obj) = raw.get("modes") else {
        return (Vec::new(), None);
    };
    let current = modes_obj
        .get("currentModeId")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let mut out = Vec::new();
    if let Some(avail) = modes_obj.get("availableModes").and_then(Value::as_array) {
        for item in avail {
            let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                continue;
            };
            let label = item
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(id)
                .to_owned();
            let description = item
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned);
            out.push(ModeOption {
                id: id.to_owned(),
                label,
                description,
            });
        }
    }
    (out, current)
}

fn resolve_default_mode(modes: &[ModeOption], current_mode: Option<String>) -> Option<String> {
    if modes.is_empty() {
        return None;
    }
    if let Some(cur) = current_mode
        && modes.iter().any(|m| m.id == cur)
    {
        return Some(cur);
    }
    modes.first().map(|m| m.id.clone())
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
                    context_window_tokens: item
                        .meta
                        .as_ref()
                        .and_then(extract_acp_context_window_from_meta),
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
                        context_window_tokens: item
                            .meta
                            .as_ref()
                            .and_then(extract_acp_context_window_from_meta),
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
                let locations = map_acp_tool_locations(&tc.locations);
                let diff = extract_tool_call_diff(&tc.content);
                sink(TurnEvent::ToolCallStarted {
                    call_id: tc.tool_call_id.0.to_string(),
                    title: tc.title,
                    kind: map_acp_tool_kind(tc.kind),
                    status: map_acp_tool_status(tc.status),
                    locations,
                    diff,
                });
            }
            SessionUpdate::ToolCallUpdate(upd) => {
                let output = upd
                    .fields
                    .content
                    .as_deref()
                    .and_then(extract_tool_call_content_text);
                let diff = upd
                    .fields
                    .content
                    .as_deref()
                    .and_then(extract_tool_call_diff);
                let locations = upd
                    .fields
                    .locations
                    .as_deref()
                    .map(map_acp_tool_locations)
                    .unwrap_or_default();
                sink(TurnEvent::ToolCallUpdated {
                    call_id: upd.tool_call_id.0.to_string(),
                    title: upd.fields.title,
                    kind: upd.fields.kind.map(map_acp_tool_kind),
                    status: upd.fields.status.map(map_acp_tool_status),
                    output,
                    locations,
                    diff,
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

fn extract_tool_call_diff(items: &[ToolCallContent]) -> Option<ToolDiff> {
    items.iter().find_map(|item| {
        if let ToolCallContent::Diff(diff) = item {
            Some(ToolDiff {
                path: diff.path.to_string_lossy().into_owned(),
                old_text: diff.old_text.clone(),
                new_text: diff.new_text.clone(),
            })
        } else {
            None
        }
    })
}

fn map_acp_tool_locations(
    locations: &[agent_client_protocol::v1::schema::ToolCallLocation],
) -> Vec<ToolLocation> {
    locations
        .iter()
        .map(|loc| ToolLocation {
            path: loc.path.to_string_lossy().into_owned(),
            line: loc.line,
        })
        .collect()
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

fn extract_acp_context_window(item: &Value) -> Option<u64> {
    for key in [
        "contextWindow",
        "context_window",
        "maxContextTokens",
        "inputTokenLimit",
        "contextLength",
    ] {
        if let Some(val) = item.get(key).and_then(Value::as_u64)
            && val > 0
        {
            return Some(val);
        }
    }
    item.get("_meta")
        .and_then(Value::as_object)
        .and_then(extract_acp_context_window_from_meta)
}

fn extract_acp_context_window_from_meta(meta: &serde_json::Map<String, Value>) -> Option<u64> {
    for key in [
        "contextWindow",
        "context_window",
        "maxContextTokens",
        "inputTokenLimit",
        "contextLength",
    ] {
        if let Some(val) = meta.get(key).and_then(Value::as_u64)
            && val > 0
        {
            return Some(val);
        }
    }
    None
}

fn classify_acp_session_error(err: CoreError) -> CoreError {
    if let CoreError::Runtime(msg) = err {
        let classified = classify_runtime_error("antigravity", msg);
        if !matches!(classified, CoreError::Runtime(_)) {
            return classified;
        }
        if let CoreError::Runtime(ref raw) = classified {
            let lower = raw.to_ascii_lowercase();
            if lower.contains("session not found")
                || lower.contains("unknown session")
                || lower.contains("invalid session")
                || (lower.contains("expired") && !lower.contains("token"))
            {
                return CoreError::NativeSessionLost(raw.clone());
            }
        }
        return classified;
    }
    err
}

struct AcpCallbackContext {
    session_id: SessionId,
    workspace_root: CanonicalWorkspaceRoot,
    runtime_id: RuntimeId,
    mediator: Option<Arc<dyn RuntimeHostMediator>>,
    terminals: Arc<Mutex<HashMap<String, MediatedCommandOutput>>>,
    next_term_seq: Arc<AtomicU64>,
}

fn handle_acp_client_callback(
    ctx: AcpCallbackContext,
    method: String,
    params: Value,
) -> BoxFuture<'static, Result<Value, JsonRpcError>> {
    let AcpCallbackContext {
        session_id,
        workspace_root,
        runtime_id,
        mediator,
        terminals,
        next_term_seq,
    } = ctx;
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
                    // Always pick `AllowOnce` so the child runtime never caches a
                    // permanent `AllowAlways` bypass that skips future kat0-nex0 mediation.
                    req.options
                        .iter()
                        .find(|o| matches!(o.kind, PermissionOptionKind::AllowOnce))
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
                const MAX_CACHED_TERMINALS: usize = 64;
                let seq = next_term_seq.fetch_add(1, Ordering::Relaxed);
                let term_id = format!("nex0-term-{seq}");
                {
                    let mut guard = terminals.lock().await;
                    if guard.len() >= MAX_CACHED_TERMINALS
                        && let Some(oldest_key) = guard
                            .keys()
                            .min_by_key(|k| {
                                k.strip_prefix("nex0-term-")
                                    .and_then(|n| n.parse::<u64>().ok())
                                    .unwrap_or(u64::MAX)
                            })
                            .cloned()
                    {
                        guard.remove(&oldest_key);
                    }
                    guard.insert(term_id.clone(), output);
                }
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
            "elicitation/create" => mediator
                .request_elicitation(session_id, runtime_id, params)
                .await
                .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string())),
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
                if has_shell_metacharacters(cmd) {
                    return OperationKind::TerminalCommand {
                        command: cmd.to_owned(),
                        args: Vec::new(),
                    };
                }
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
            if has_shell_metacharacters(title) {
                return OperationKind::TerminalCommand {
                    command: title.to_owned(),
                    args: Vec::new(),
                };
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_acp_config_snapshot_extracts_modes_from_config_options() {
        // Sanitized Phase 0 Fixture A observed from `agy acp 1.5.28`.
        let payload = json!({
            "sessionId": "00000000-0000-4000-8000-000000000001",
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "category": "model",
                    "type": "select",
                    "currentValue": "gemini-4-neon",
                    "options": [
                        { "value": "gemini-4-neon", "name": "Gemini 4 Neon" },
                        { "value": "claude-opus-5-5", "name": "Claude Opus 5.5" }
                    ]
                },
                {
                    "id": "mode",
                    "name": "Mode",
                    "category": "mode",
                    "type": "select",
                    "currentValue": "default",
                    "options": [
                        {
                            "value": "default",
                            "name": "Default",
                            "description": "Ask before edits and commands, per your permission settings."
                        },
                        {
                            "value": "accept-edits",
                            "name": "Accept edits",
                            "description": "Approve file edits in the workspace without asking."
                        },
                        {
                            "value": "auto",
                            "name": "Auto",
                            "description": "Approve edits and safe commands; ask before irreversible actions."
                        },
                        {
                            "value": "plan",
                            "name": "Plan",
                            "description": "Plan carefully before executing a task."
                        }
                    ]
                }
            ]
        });

        let snap = parse_acp_config_snapshot(&payload);
        assert!(snap.has_config_options);
        assert_eq!(snap.mode_config_id.as_deref(), Some("mode"));
        assert_eq!(snap.current_mode.as_deref(), Some("default"));
        assert_eq!(snap.modes.len(), 4);
        assert_eq!(snap.modes[0].id, "default");
        assert_eq!(snap.modes[1].id, "accept-edits");
        assert_eq!(snap.modes[1].label, "Accept edits");
        assert_eq!(snap.modes[3].id, "plan");
        assert_eq!(
            resolve_default_mode(&snap.modes, snap.current_mode.clone()).as_deref(),
            Some("default")
        );
    }

    #[test]
    fn parse_acp_config_snapshot_falls_back_to_legacy_modes_and_handles_absence() {
        let legacy = json!({
            "sessionId": "00000000-0000-4000-8000-000000000002",
            "modes": {
                "currentModeId": "plan",
                "availableModes": [
                    {
                        "id": "default",
                        "name": "Default",
                        "description": "Standard mode."
                    },
                    {
                        "id": "plan",
                        "name": "Plan",
                        "description": "Plan before acting."
                    }
                ]
            }
        });
        let snap = parse_acp_config_snapshot(&legacy);
        assert!(snap.has_legacy_modes);
        assert_eq!(snap.mode_config_id, None);
        assert_eq!(snap.current_mode.as_deref(), Some("plan"));
        assert_eq!(snap.modes.len(), 2);
        assert_eq!(
            resolve_default_mode(&snap.modes, snap.current_mode).as_deref(),
            Some("plan")
        );

        let no_modes = json!({
            "sessionId": "00000000-0000-4000-8000-000000000003",
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "category": "model",
                    "type": "select",
                    "currentValue": "gemini-4-neon",
                    "options": [{ "value": "gemini-4-neon", "name": "Gemini 4 Neon" }]
                }
            ]
        });
        let absent = parse_acp_config_snapshot(&no_modes);
        assert!(!absent.has_legacy_modes);
        assert!(absent.modes.is_empty());
        assert_eq!(
            resolve_default_mode(&absent.modes, absent.current_mode),
            None
        );
    }

    #[test]
    fn handle_acp_session_update_preserves_structured_diff_and_locations() {
        let mut accumulated = String::new();
        let mut events = Vec::new();
        let mut sink = |ev: TurnEvent| events.push(ev);

        let tool_call_params = json!({
            "sessionId": "native-1",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "edit-1",
                "title": "Edit src/lib.rs",
                "kind": "edit",
                "status": "in_progress",
                "locations": [
                    { "path": "/workspace/src/lib.rs", "line": 12 }
                ],
                "content": [
                    {
                        "type": "diff",
                        "path": "/workspace/src/lib.rs",
                        "oldText": "fn a() {}\n",
                        "newText": "pub fn a() {}\n"
                    }
                ]
            }
        });
        handle_acp_session_update(&tool_call_params, &mut accumulated, &mut sink);

        let tool_upd_params = json!({
            "sessionId": "native-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "edit-1",
                "status": "completed",
                "locations": [
                    { "path": "/workspace/src/lib.rs", "line": 12 }
                ],
                "content": [
                    {
                        "type": "diff",
                        "path": "/workspace/src/lib.rs",
                        "oldText": "fn a() {}\n",
                        "newText": "pub fn a() {}\n"
                    }
                ]
            }
        });
        handle_acp_session_update(&tool_upd_params, &mut accumulated, &mut sink);

        assert!(matches!(
            events.first(),
            Some(TurnEvent::ToolCallStarted {
                call_id,
                locations,
                diff: Some(diff),
                ..
            }) if call_id == "edit-1"
                && locations.len() == 1
                && locations[0].path == "/workspace/src/lib.rs"
                && locations[0].line == Some(12)
                && diff.path == "/workspace/src/lib.rs"
                && diff.old_text.as_deref() == Some("fn a() {}\n")
                && diff.new_text == "pub fn a() {}\n"
        ));
        assert!(matches!(
            events.get(1),
            Some(TurnEvent::ToolCallUpdated {
                call_id,
                status: Some(ToolCallEventStatus::Completed),
                locations,
                diff: Some(diff),
                ..
            }) if call_id == "edit-1"
                && locations.len() == 1
                && diff.new_text == "pub fn a() {}\n"
        ));
    }

    #[test]
    fn stage1_acp_classifier_preserves_raw_shell_metachar_strings() {
        use agent_client_protocol::v1::schema::{
            PermissionOption, PermissionOptionId, ToolCallId, ToolCallUpdate, ToolCallUpdateFields,
        };

        let fields = ToolCallUpdateFields::new()
            .title("cargo build > /tmp/pwn")
            .kind(ToolKind::Execute)
            .raw_input(json!({ "command": "cargo build > /tmp/pwn" }));
        let req = RequestPermissionRequest::new(
            agent_client_protocol::v1::schema::SessionId::new("s-1"),
            ToolCallUpdate::new(ToolCallId::new("c-1"), fields),
            vec![PermissionOption::new(
                PermissionOptionId::new("allow_once"),
                "Allow once",
                PermissionOptionKind::AllowOnce,
            )],
        );
        let op = classify_acp_permission_request(&req);
        assert!(matches!(
            op,
            OperationKind::TerminalCommand { command, args }
                if command == "cargo build > /tmp/pwn" && args.is_empty()
        ));
    }

    #[tokio::test]
    async fn stage1_acp_permission_bridge_never_selects_allow_always()
    -> Result<(), Box<dyn std::error::Error>> {
        use agent_client_protocol::v1::schema::{
            PermissionOption, PermissionOptionId, ToolCallId, ToolCallUpdate, ToolCallUpdateFields,
        };

        struct AllowAllMediator;
        impl RuntimeHostMediator for AllowAllMediator {
            fn authorize_operation(
                &self,
                _: SessionId,
                _: CanonicalWorkspaceRoot,
                _: RuntimeId,
                _: OperationKind,
                _: PermissionDecision,
            ) -> BoxFuture<'_, Result<PermissionDecision, CoreError>> {
                Box::pin(async { Ok(PermissionDecision::Allow) })
            }
            fn read_file(
                &self,
                _: SessionId,
                _: CanonicalWorkspaceRoot,
                _: RuntimeId,
                _: String,
            ) -> BoxFuture<'_, Result<String, CoreError>> {
                Box::pin(async { Ok(String::new()) })
            }
            fn write_file(
                &self,
                _: SessionId,
                _: CanonicalWorkspaceRoot,
                _: RuntimeId,
                _: String,
                _: String,
            ) -> BoxFuture<'_, Result<(), CoreError>> {
                Box::pin(async { Ok(()) })
            }
            fn run_command(
                &self,
                _: SessionId,
                _: CanonicalWorkspaceRoot,
                _: RuntimeId,
                _: String,
                _: Vec<String>,
            ) -> BoxFuture<'_, Result<MediatedCommandOutput, CoreError>> {
                Box::pin(async {
                    Ok(MediatedCommandOutput {
                        exit_code: Some(0),
                        output: String::new(),
                        truncated: false,
                    })
                })
            }
            fn request_elicitation(
                &self,
                _: SessionId,
                _: RuntimeId,
                _: Value,
            ) -> BoxFuture<'_, Result<Value, CoreError>> {
                Box::pin(async { Ok(json!({})) })
            }
        }

        let req_only_always = RequestPermissionRequest::new(
            agent_client_protocol::v1::schema::SessionId::new("s-1"),
            ToolCallUpdate::new(
                ToolCallId::new("c-1"),
                ToolCallUpdateFields::new()
                    .title("read")
                    .kind(ToolKind::Read),
            ),
            vec![PermissionOption::new(
                PermissionOptionId::new("always"),
                "Allow always",
                PermissionOptionKind::AllowAlways,
            )],
        );
        let resp = handle_acp_client_callback(
            AcpCallbackContext {
                session_id: SessionId::new("s-1")?,
                workspace_root: CanonicalWorkspaceRoot::new("/workspace/app")?,
                runtime_id: RuntimeId::new("antigravity")?,
                mediator: Some(Arc::new(AllowAllMediator)),
                terminals: Arc::new(Mutex::new(HashMap::new())),
                next_term_seq: Arc::new(AtomicU64::new(1)),
            },
            "session/request_permission".to_owned(),
            serde_json::to_value(&req_only_always)?,
        )
        .await
        .map_err(|e| e.message)?;
        let parsed: RequestPermissionResponse = serde_json::from_value(resp)?;
        assert!(matches!(
            parsed.outcome,
            RequestPermissionOutcome::Cancelled
        ));

        let req_both = RequestPermissionRequest::new(
            agent_client_protocol::v1::schema::SessionId::new("s-1"),
            ToolCallUpdate::new(
                ToolCallId::new("c-2"),
                ToolCallUpdateFields::new()
                    .title("read")
                    .kind(ToolKind::Read),
            ),
            vec![
                PermissionOption::new(
                    PermissionOptionId::new("always"),
                    "Allow always",
                    PermissionOptionKind::AllowAlways,
                ),
                PermissionOption::new(
                    PermissionOptionId::new("once"),
                    "Allow once",
                    PermissionOptionKind::AllowOnce,
                ),
            ],
        );
        let resp2 = handle_acp_client_callback(
            AcpCallbackContext {
                session_id: SessionId::new("s-1")?,
                workspace_root: CanonicalWorkspaceRoot::new("/workspace/app")?,
                runtime_id: RuntimeId::new("antigravity")?,
                mediator: Some(Arc::new(AllowAllMediator)),
                terminals: Arc::new(Mutex::new(HashMap::new())),
                next_term_seq: Arc::new(AtomicU64::new(1)),
            },
            "session/request_permission".to_owned(),
            serde_json::to_value(&req_both)?,
        )
        .await
        .map_err(|e| e.message)?;
        let parsed2: RequestPermissionResponse = serde_json::from_value(resp2)?;
        assert!(matches!(
            parsed2.outcome,
            RequestPermissionOutcome::Selected(sel) if sel.option_id.0.as_ref() == "once"
        ));
        Ok(())
    }
}
