// SPDX-License-Identifier: AGPL-3.0-only

//! Frontend ACP v1 server over STDIO (and generic `AsyncBufRead`/`AsyncWrite`
//! transports for deterministic contract tests).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, PoisonError, RwLock as StdRwLock};
use std::time::Duration;

#[cfg(not(feature = "acp-unstable-v2"))]
use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, CancelNotification, ContentBlock, ContentChunk, CurrentModeUpdate, Diff,
    EmbeddedResourceResource, Implementation, InitializeResponse, LoadSessionRequest,
    NewSessionRequest, Plan, PlanEntry, PlanEntryPriority, PlanEntryStatus, PromptCapabilities,
    PromptRequest, PromptResponse, SessionId as AcpSessionId, SessionNotification, SessionUpdate,
    StopReason, TextContent, ToolCall, ToolCallContent, ToolCallLocation, ToolCallStatus,
    ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use kat0_nex0_context::{
    HandoffBuilder, HandoffInput, Llmlingua2Compressor, NoopCompressor, count_tokens,
    read_peak_rss_kb,
};
use kat0_nex0_core::capabilities::{ClientIdentity, NegotiatedClientCapabilities, TraceParent};
use kat0_nex0_core::config::{
    ClientForwardedMcpPolicy, Nex0Config, PayloadLimits, ToolDiscoveryMode,
};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::jsonrpc::{
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, InboundFrame, JsonRpcError,
    build_notification, build_response_err, build_response_ok, parse_frame,
};
use kat0_nex0_core::mcp::{scrub_inbound_acp_line_for_trace, summarize_client_mcp_server_names};
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, NativeSandboxPolicy, TrustScope};
use kat0_nex0_core::redaction::{SecretRedactor, SharedRedactor, WireDirection, WireTracer};
use kat0_nex0_core::runtime::{
    MAX_PROMPT_IMAGES, MAX_PROMPT_RESOURCES, NativeSessionHandle, PlanStep, PlanStepPriority,
    PromptImage, PromptInput, PromptResource, RuntimeHostMediator, SessionConfigRequest,
    ToolCallEventKind, ToolCallEventStatus, ToolDiff, ToolLocation, TurnEvent, TurnEventSink,
    extract_file_uri_path,
};
use kat0_nex0_core::session::{
    Checkpoint, ContentHash, Criticality, EventId, EventKind, HandoffPackage, PayloadBlob,
    RuntimeId, RuntimeSessionStatus, SessionEvent, SessionId, TaskItem, TaskStatus, TokenBudget,
    TokenMetricRecord, TokenSavingsBreakdown, ToolOutputRef, TurnId, TurnState, WorkspaceSnapshot,
};
use kat0_nex0_core::time::now_epoch_ms;
use kat0_nex0_core::traits::{NewSessionEvent, PromptCompressor};
use kat0_nex0_mcp::{BrokerCredentialResolver, LocalMcpManager, LocalMcpStartOptions};
use kat0_nex0_runtimes::jsonrpc::{read_bounded_line, write_bounded_frame};
use kat0_nex0_runtimes::{
    AgentRegistry, UnifiedCatalog, capture_workspace_snapshot, probe_configured_runtimes,
    resolve_linked_git_worktree,
};
use kat0_nex0_store::AsyncSqliteStore;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncWrite, BufReader};
use tokio::sync::{Mutex, Notify, RwLock, mpsc};
use tokio::task::JoinSet;

use crate::commands::{
    build_available_commands_notification, execute_local_command, parse_local_command,
};
use crate::config_options::{
    CONFIG_ID_COMPRESSION, CONFIG_ID_FRESH_HANDOFF, CONFIG_ID_MODE, SessionSelection,
    build_config_options_json,
};
use crate::elicitation::ElicitationBroker;
use crate::errors::{core_to_rpc, core_to_rpc_with_config};
use crate::fs_bridge::{ClientFsBridge, resolve_contained_workspace_path};
use crate::mcp_bridge::{
    AcpMcpEventRecorder, AcpMcpPrompter, ActiveTurnAttribution, OutboundClientRpc,
};
use crate::permissions::{PermissionManagerInit, WorkspacePermissionManager};
use crate::session_lifecycle::{
    handle_session_close, handle_session_fork, handle_session_list, handle_session_resume,
    handle_session_set_title, maybe_auto_title_session,
};
use crate::subagents::{SubagentManager, handle_subagent_spawn};
use crate::terminal_stream::AgentTerminalStreamer;
use crate::updates::{
    build_ephemeral_notice, emit_compaction_completed, emit_compaction_failed,
    emit_compaction_in_progress, emit_notice_if_supported, emit_state_update, emit_usage_update,
};

/// Upper bound on queued outbound ACP frames to provide backpressure.
const OUTBOUND_QUEUE_CAPACITY: usize = 128;
/// Bounded drain window for "Send now" (`session/cancel` -> immediate `session/prompt`).
const CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);
/// Embedded text resources larger than this threshold are spilled to
/// `payload_blobs` (`blake3`) when persisting `UserPrompt` in `session_events`.
const RESOURCE_SPILL_THRESHOLD_BYTES: usize = 4_096;
/// Maximum UTF-8 byte length for synthesized blocked task titles and tool output previews.
const MAX_COMPACT_PREVIEW_BYTES: usize = 160;
/// Maximum UTF-8 byte length for persisted per-turn tool activity summaries.
const MAX_TOOL_SUMMARY_BYTES: usize = 1_536;
/// Number of intermediary meta-tools advertised in progressive MCP discovery mode.
const PROGRESSIVE_DISCOVERY_META_TOOL_COUNT: usize = 3;
/// Conservative average schema token footprint saved per hidden upstream MCP tool.
const ESTIMATED_TOKENS_PER_MCP_SCHEMA: usize = 120;
/// Maximum UTF-8 byte length for spilled payload previews included in handoffs.
const MAX_PAYLOAD_REF_PREVIEW_BYTES: usize = 120;

#[derive(Debug)]
pub(crate) struct ActiveTurn {
    pub(crate) runtime_id: RuntimeId,
    pub(crate) native_session: NativeSessionHandle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AnnouncedSessionState {
    pub(crate) runtime_id: RuntimeId,
    pub(crate) model_id: String,
    pub(crate) reasoning: Option<String>,
    pub(crate) mode: Option<String>,
}

/// Explicit per-session turn execution lifecycle supporting bounded "Send now"
/// cancel-drain transitions (`Running -> Cancelling -> Idle`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TurnLifecycle {
    /// No turn is executing; prompt or config updates may proceed immediately.
    Idle,
    /// A turn is actively running.
    Running { turn_id: TurnId },
    /// Cancellation was requested for the active turn; awaiting clean drain.
    Cancelling { turn_id: TurnId },
}

impl TurnLifecycle {
    #[must_use]
    pub(crate) const fn is_active(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    #[must_use]
    pub(crate) const fn is_cancelling(&self) -> bool {
        matches!(self, Self::Cancelling { .. })
    }

    pub(crate) fn mark_cancelling(&mut self) {
        if let Self::Running { turn_id } = self {
            *self = Self::Cancelling {
                turn_id: turn_id.clone(),
            };
        }
    }
}

#[derive(Debug)]
pub(crate) struct LogicalSessionState {
    pub(crate) cwd: CanonicalWorkspaceRoot,
    pub(crate) additional_roots: Vec<CanonicalWorkspaceRoot>,
    pub(crate) parent_session_id: Option<SessionId>,
    pub(crate) selection: SessionSelection,
    pub(crate) native_sessions: HashMap<RuntimeId, NativeSessionHandle>,
    pub(crate) last_announced_model: Option<AnnouncedSessionState>,
    pub(crate) title_set_by_client: bool,
    pub(crate) lifecycle: TurnLifecycle,
    pub(crate) turn_released: Arc<Notify>,
    pub(crate) queued_prompts: usize,
    pub(crate) active_turn: Option<ActiveTurn>,
    #[cfg(feature = "acp-unstable-v2")]
    pub(crate) fork_cursors: HashMap<String, EventId>,
}

impl LogicalSessionState {
    #[must_use]
    pub(crate) fn new(
        cwd: CanonicalWorkspaceRoot,
        selection: SessionSelection,
        title_set_by_client: bool,
    ) -> Self {
        Self {
            cwd,
            additional_roots: Vec::new(),
            parent_session_id: None,
            selection,
            native_sessions: HashMap::new(),
            last_announced_model: None,
            title_set_by_client,
            lifecycle: TurnLifecycle::Idle,
            turn_released: Arc::new(Notify::new()),
            queued_prompts: 0,
            active_turn: None,
            #[cfg(feature = "acp-unstable-v2")]
            fork_cursors: HashMap::new(),
        }
    }

    #[must_use]
    pub(crate) fn root_set(&self) -> kat0_nex0_core::permissions::WorkspaceRootSet {
        kat0_nex0_core::permissions::WorkspaceRootSet::new(
            self.cwd.clone(),
            self.additional_roots.clone(),
        )
        .unwrap_or_else(|_| kat0_nex0_core::permissions::WorkspaceRootSet::single(self.cwd.clone()))
    }
}

pub(crate) struct ServerState {
    pub(crate) config: Nex0Config,
    pub(crate) store: AsyncSqliteStore,
    pub(crate) registry: AgentRegistry,
    pub(crate) compressor: Arc<dyn PromptCompressor>,
    pub(crate) redactor: SharedRedactor,
    pub(crate) catalog: Mutex<Option<UnifiedCatalog>>,
    pub(crate) sessions: Mutex<HashMap<SessionId, LogicalSessionState>>,
    pub(crate) mcp_manager: RwLock<Option<Arc<LocalMcpManager>>>,
    pub(crate) permission_manager: RwLock<Option<Arc<WorkspacePermissionManager>>>,
    pub(crate) elicitation_broker: RwLock<Option<Arc<ElicitationBroker>>>,
    pub(crate) subagents: SubagentManager,
    pub(crate) active_turn_attribution: Arc<StdRwLock<Option<ActiveTurnAttribution>>>,
    pub(crate) client_capabilities: Arc<RwLock<NegotiatedClientCapabilities>>,
    pub(crate) client_identity: RwLock<Option<ClientIdentity>>,
    pub(crate) initialized: AtomicBool,
    pub(crate) pending_forwarded_mcp_consent: Mutex<HashMap<SessionId, Vec<String>>>,
    pub(crate) config_path: Option<PathBuf>,
    pub(crate) db_path: Option<PathBuf>,
    pub(crate) next_session_seq: AtomicU64,
    pub(crate) next_turn_seq: AtomicU64,
    pub(crate) next_compaction_seq: AtomicU64,
}

impl std::fmt::Debug for ServerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerState")
            .field("registry", &self.registry)
            .field("initialized", &self.initialized.load(Ordering::Acquire))
            .finish()
    }
}

fn build_configured_compressor(config: &Nex0Config) -> Arc<dyn PromptCompressor> {
    if config
        .context
        .compression
        .backend
        .eq_ignore_ascii_case("noop")
    {
        Arc::new(NoopCompressor)
    } else {
        Arc::new(Llmlingua2Compressor::local_default())
    }
}

/// Frontend ACP v1 server bridging Zed (or any ACP client) to `kat0-nex0`'s
/// shared session store, local MCP manager, and native runtime adapters.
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
        redactor: impl Into<SharedRedactor>,
        tracer: WireTracer,
    ) -> Self {
        Self::with_mcp_paths(config, store, registry, redactor, tracer, None, None)
    }

    /// Creates a new [`AcpServer`] carrying explicit `config_path` and `db_path`
    /// for STDIO MCP bridge spawning when `mcp.broker.transport = "stdio"`.
    #[must_use]
    pub fn with_mcp_paths(
        config: Nex0Config,
        store: AsyncSqliteStore,
        registry: AgentRegistry,
        redactor: impl Into<SharedRedactor>,
        tracer: WireTracer,
        config_path: Option<PathBuf>,
        db_path: Option<PathBuf>,
    ) -> Self {
        let compressor = build_configured_compressor(&config);
        let max_parallel_agents = config.orchestrator.max_parallel_agents;
        let shared_redactor = tracer.shared_redactor();
        let initial_redactor: SharedRedactor = redactor.into();
        shared_redactor.merge_from(&initial_redactor.snapshot());
        Self {
            state: Arc::new(ServerState {
                config,
                store,
                registry,
                compressor,
                redactor: shared_redactor,
                catalog: Mutex::new(None),
                sessions: Mutex::new(HashMap::new()),
                mcp_manager: RwLock::new(None),
                permission_manager: RwLock::new(None),
                elicitation_broker: RwLock::new(None),
                subagents: SubagentManager::new(max_parallel_agents),
                active_turn_attribution: Arc::new(StdRwLock::new(None)),
                client_capabilities: Arc::new(RwLock::new(NegotiatedClientCapabilities::default())),
                client_identity: RwLock::new(None),
                initialized: AtomicBool::new(false),
                pending_forwarded_mcp_consent: Mutex::new(HashMap::new()),
                config_path,
                db_path,
                next_session_seq: AtomicU64::new(1),
                next_turn_seq: AtomicU64::new(1),
                next_compaction_seq: AtomicU64::new(1),
            }),
            tracer,
        }
    }

    /// Overrides the injected [`PromptCompressor`] used for non-critical handoff
    /// narrative compression (for custom backends or deterministic tests).
    #[must_use]
    pub fn with_compressor(mut self, compressor: Arc<dyn PromptCompressor>) -> Self {
        if let Some(state) = Arc::get_mut(&mut self.state) {
            state.compressor = compressor;
        }
        self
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

        let outbound_rpc = Arc::new(OutboundClientRpc::new(out_tx.clone()));
        let elicitation_broker = Arc::new(ElicitationBroker::new(
            Arc::clone(&outbound_rpc),
            out_tx.clone(),
            Arc::clone(&self.state.client_capabilities),
            self.state.redactor.clone(),
        ));
        {
            let mut slot = self.state.elicitation_broker.write().await;
            *slot = Some(Arc::clone(&elicitation_broker));
        }
        let fs_bridge = Arc::new(ClientFsBridge::new(
            Arc::clone(&outbound_rpc),
            Arc::clone(&self.state.client_capabilities),
            self.state.config.limits,
            self.state.redactor.clone(),
        ));
        let perm_manager = Arc::new(WorkspacePermissionManager::new(PermissionManagerInit {
            permissions_cfg: self.state.config.permissions.clone(),
            workspace_cfg: self.state.config.workspace.clone(),
            limits: self.state.config.limits,
            store: self.state.store.clone(),
            redactor: self.state.redactor.clone(),
            rpc: Arc::clone(&outbound_rpc),
            out_tx: out_tx.clone(),
            client_capabilities: Arc::clone(&self.state.client_capabilities),
            client_fs: Some(fs_bridge),
            elicitation_broker,
        }));
        {
            let mut slot = self.state.permission_manager.write().await;
            *slot = Some(perm_manager);
        }

        let prompter = Arc::new(AcpMcpPrompter::new(
            Arc::clone(&outbound_rpc),
            Arc::clone(&self.state.active_turn_attribution),
        ));
        let recorder = Arc::new(AcpMcpEventRecorder::new(
            self.state.store.clone(),
            self.state.redactor.clone(),
            self.state.config.limits,
            Arc::clone(&self.state.active_turn_attribution),
        ));
        let cred_resolver = BrokerCredentialResolver::default();
        match LocalMcpManager::start(LocalMcpStartOptions {
            config: &self.state.config,
            store: Some(Arc::new(self.state.store.clone())),
            redactor: &self.state.redactor,
            credential_resolver: &cred_resolver,
            prompter,
            recorder,
            self_binary: None,
            config_path: self.state.config_path.clone(),
            db_path: self.state.db_path.clone(),
        })
        .await
        {
            Ok((manager, report)) => {
                for dup in &report.duplicate_warnings {
                    tracing::warn!(
                        "duplicate global MCP entry '{}' in {} ({}): {}",
                        dup.entry_name,
                        dup.runtime_or_editor,
                        dup.config_path.display(),
                        dup.detail
                    );
                }
                for warn in &report.discovery_warnings {
                    tracing::warn!(
                        "local MCP server '{}' discovery warning: {}",
                        warn.server_name,
                        warn.reason
                    );
                }
                let mut slot = self.state.mcp_manager.write().await;
                *slot = Some(Arc::new(manager));
            }
            Err(err) => {
                tracing::warn!("local MCP manager initialization degraded cleanly: {err}");
            }
        }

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
            if self.tracer.is_enabled() || self.tracer.has_sink() {
                let scrubbed_line = scrub_inbound_acp_line_for_trace(&line);
                if let Some(trace_line) =
                    self.tracer
                        .format_frame("acp", WireDirection::Inbound, &scrubbed_line)
                {
                    eprintln!("{trace_line}");
                }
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
                        let (response, post_notifications) =
                            self.handle_sync_request(&out_tx, id, &method, params).await;
                        if out_tx.send(response).await.is_err() {
                            break;
                        }
                        let mut write_failed = false;
                        for notif in post_notifications {
                            if out_tx.send(notif).await.is_err() {
                                write_failed = true;
                                break;
                            }
                        }
                        if write_failed {
                            break;
                        }
                    }
                }
                InboundFrame::Notification { method, params } => {
                    if method == "session/cancel" {
                        self.handle_session_cancel(params).await;
                    } else if method == "_nex0/workspace/revoke" {
                        self.handle_workspace_revoke_notification(params).await;
                    } else if method == "nex0/workspace/revoke" {
                        tracing::warn!(
                            "deprecated ACP extension notification 'nex0/workspace/revoke' received; use '_nex0/workspace/revoke'"
                        );
                        self.handle_workspace_revoke_notification(params).await;
                    }
                }
                InboundFrame::Response { id, result, error } => {
                    outbound_rpc.resolve_response(id, result, error).await;
                }
            }
        }

        // Reap or abort in-flight turn tasks, shut down local MCP brokers/servers,
        // drop outbound RPC holders, and terminate every supervised runtime process group.
        prompt_tasks.abort_all();
        while prompt_tasks.join_next().await.is_some() {}
        if let Some(mcp_mgr) = self.state.mcp_manager.write().await.take() {
            mcp_mgr.shutdown().await;
            drop(mcp_mgr);
        }
        let _ = self.state.permission_manager.write().await.take();
        let _ = self.state.elicitation_broker.write().await.take();
        self.state.registry.shutdown_all().await;

        drop(outbound_rpc);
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
    ) -> (Value, Vec<Value>) {
        let mut post_notifications = Vec::new();
        let outcome = match method {
            "initialize" => self.handle_initialize(&params).await,
            "auth/status" => self.handle_auth_status().await,
            "session/new" => match self.handle_session_new(params).await {
                Ok((val, post)) => {
                    post_notifications = post;
                    Ok(val)
                }
                Err(err) => Err(err),
            },
            "session/load" => match self.handle_session_load(out_tx, params).await {
                Ok((val, post)) => {
                    post_notifications = post;
                    Ok(val)
                }
                Err(err) => Err(err),
            },
            "session/list" => handle_session_list(&self.state, params).await,
            "session/resume" => {
                let catalog = self.ensure_catalog().await;
                match handle_session_resume(&self.state, out_tx, params, catalog).await {
                    Ok((val, post)) => {
                        post_notifications = post;
                        Ok(val)
                    }
                    Err(err) => Err(err),
                }
            }
            "session/close" => handle_session_close(&self.state, params).await,
            "session/fork" => {
                let catalog = self.ensure_catalog().await;
                match handle_session_fork(&self.state, params, catalog).await {
                    Ok((val, post)) => {
                        post_notifications = post;
                        Ok(val)
                    }
                    Err(err) => Err(err),
                }
            }
            "session/set_title" => handle_session_set_title(&self.state, out_tx, params).await,
            "session/set_config_option" => self.handle_set_config_option(out_tx, params).await,
            "session/set_mode" => self.handle_set_mode(out_tx, params).await,
            "_nex0/subagent/spawn" => {
                let catalog = self.ensure_catalog().await;
                match handle_subagent_spawn(&self.state, out_tx, params, catalog).await {
                    Ok((val, post)) => {
                        post_notifications = post;
                        Ok(val)
                    }
                    Err(err) => Err(err),
                }
            }
            other => Err(JsonRpcError::new(
                ERR_METHOD_NOT_FOUND,
                format!("unsupported ACP method '{other}'"),
            )),
        };

        let response = match outcome {
            Ok(result) => build_response_ok(id, result),
            Err(err) => build_response_err(id, &err),
        };
        (response, post_notifications)
    }

    async fn handle_initialize(&self, params: &Value) -> Result<Value, JsonRpcError> {
        let negotiated = NegotiatedClientCapabilities::from_initialize_params(params);
        let identity = ClientIdentity::from_initialize_params(params);
        if !self.state.initialized.swap(true, Ordering::SeqCst) {
            *self.state.client_capabilities.write().await = negotiated;
            *self.state.client_identity.write().await = identity.clone();
            tracing::info!(
                client_name = identity
                    .as_ref()
                    .map(|i| i.name.as_str())
                    .unwrap_or("unknown"),
                client_version = identity.as_ref().map(|i| i.version.as_str()).unwrap_or(""),
                fs_read = negotiated.fs_read_text_file,
                fs_write = negotiated.fs_write_text_file,
                notices = negotiated.session_notices,
                compaction = negotiated.session_compaction,
                auth_terminal = negotiated.auth_terminal,
                boolean_opts = negotiated.config_options_boolean,
                "negotiated ACP client capabilities"
            );
        }

        let mut agent_meta = serde_json::Map::new();
        agent_meta.insert("nex0".to_owned(), json!({ "workspaceRevoke": 1 }));
        let caps = AgentCapabilities::new()
            .load_session(true)
            .prompt_capabilities(PromptCapabilities::new().image(true).embedded_context(true))
            .meta(agent_meta);
        #[cfg(feature = "acp-unstable-v2")]
        let protocol_version = crate::unstable_v2::negotiate_protocol_version(params);
        #[cfg(not(feature = "acp-unstable-v2"))]
        let protocol_version = ProtocolVersion::V1;

        let resp = InitializeResponse::new(protocol_version)
            .agent_info(Implementation::new("kat0-nex0", env!("CARGO_PKG_VERSION")))
            .agent_capabilities(caps);
        let mut resp_val = serde_json::to_value(&resp)
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))?;

        if let Some(agent_caps) = resp_val
            .get_mut("agentCapabilities")
            .and_then(Value::as_object_mut)
        {
            agent_caps.insert(
                "sessionCapabilities".to_owned(),
                json!({
                    "list": {},
                    "resume": {},
                    "title": {},
                    "close": {},
                    "fork": {},
                    "additionalDirectories": {},
                }),
            );
        }

        if negotiated.auth_terminal {
            let auth_methods = self.build_terminal_auth_methods();
            if !auth_methods.is_empty()
                && let Some(obj) = resp_val.as_object_mut()
            {
                obj.insert("authMethods".to_owned(), Value::Array(auth_methods));
            }
        }
        Ok(resp_val)
    }

    fn build_terminal_auth_methods(&self) -> Vec<Value> {
        let mut methods = Vec::new();
        for (name, cfg) in &self.state.config.agents {
            if !cfg.enabled {
                continue;
            }
            let method_id = format!("{name}-login");
            let label = format!("Log in to {name} ({} login)", cfg.command);
            methods.push(json!({
                "id": method_id,
                "name": label,
                "description": format!(
                    "Run official '{} login' directly in the editor terminal (kat0-nex0 never reads OAuth tokens)",
                    cfg.command
                ),
                "type": "terminal",
                "args": ["login"],
                "_meta": {
                    "terminal-auth": {
                        "command": cfg.command,
                        "args": ["login"],
                        "label": label,
                    }
                }
            }));
        }
        methods
    }

    async fn handle_auth_status(&self) -> Result<Value, JsonRpcError> {
        let probes = probe_configured_runtimes(&self.state.config).await;
        let cached_catalog = self.state.catalog.lock().await.clone();
        let redactor = self.state.redactor.snapshot();

        let mut runtimes = Vec::with_capacity(probes.len());
        let mut any_ready = false;
        for probe in probes {
            if !probe.enabled {
                continue;
            }
            let discovery_failure = cached_catalog.as_ref().and_then(|cat| {
                cat.failures
                    .iter()
                    .find(|f| f.runtime_id.as_str() == probe.name)
                    .map(|f| redactor.redact(&f.reason))
            });
            let auth_failed = discovery_failure.as_deref().is_some_and(|reason| {
                let lower = reason.to_ascii_lowercase();
                lower.contains("auth") || lower.contains("login") || lower.contains("unauthorized")
            });
            let authenticated = probe.available && !auth_failed;
            if authenticated {
                any_ready = true;
            }
            let detail = discovery_failure.or_else(|| probe.detail.map(|d| redactor.redact(&d)));
            runtimes.push(json!({
                "runtimeId": probe.name,
                "available": probe.available,
                "authenticated": authenticated,
                "version": probe.version,
                "loginMethodId": format!("{}-login", probe.name),
                "loginCommand": format!("{} login", probe.command),
                "detail": detail,
            }));
        }

        Ok(json!({
            "authenticated": any_ready,
            "runtimes": runtimes,
        }))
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

    async fn handle_session_new(&self, params: Value) -> Result<(Value, Vec<Value>), JsonRpcError> {
        let traceparent = TraceParent::from_meta_params(&params);
        let forwarded_mcp_names = summarize_client_mcp_server_names(&params);
        enum InitialConfigVal {
            Str(String),
            Bool(bool),
        }
        let initial_opts: Vec<(String, InitialConfigVal)> = match params.get("configOptions") {
            Some(Value::Array(arr)) => {
                let mut parsed = Vec::with_capacity(arr.len());
                for entry in arr {
                    let Some(config_id) = entry.get("configId").and_then(Value::as_str) else {
                        return Err(JsonRpcError::new(
                            ERR_INVALID_PARAMS,
                            "configOptions entry missing string 'configId'",
                        ));
                    };
                    let val = match entry.get("value") {
                        Some(Value::String(s)) => InitialConfigVal::Str(s.clone()),
                        Some(Value::Bool(b)) => InitialConfigVal::Bool(*b),
                        _ => {
                            return Err(JsonRpcError::new(
                                ERR_INVALID_PARAMS,
                                "configOptions entry missing string or boolean 'value'",
                            ));
                        }
                    };
                    parsed.push((config_id.to_owned(), val));
                }
                parsed
            }
            _ => Vec::new(),
        };

        let raw_additional_params = params.get("additionalDirectories").cloned();
        let req: NewSessionRequest = serde_json::from_value(params).map_err(|err| {
            JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/new: {err}"))
        })?;

        let cwd = canonicalize_cwd(&req.cwd)?;
        let root_set = crate::session_lifecycle::parse_additional_directories(
            &json!({ "additionalDirectories": raw_additional_params }),
            &cwd,
        )?;
        if let Some(worktree) = resolve_linked_git_worktree(&cwd) {
            tracing::debug!(
                worktree = worktree.worktree_root.as_str(),
                gitdir_readonly = worktree.gitdir_readonly.as_str(),
                "detected linked Git worktree with strictly read-only gitdir"
            );
        }
        let catalog = self.ensure_catalog().await;
        let mut selection = SessionSelection::initial(
            &catalog,
            &self.state.config.orchestrator.default_agent,
            self.state.config.context.compression.enabled,
        );

        // Apply optional initial configOptions entries if provided.
        for (config_id, val) in &initial_opts {
            // Per ACP session-options spec: well-formed unknown values are ignored on setup.
            let _ = match val {
                InitialConfigVal::Str(s) => selection.apply(&catalog, config_id, s),
                InitialConfigVal::Bool(b) => selection.apply_bool(config_id, *b),
            };
        }

        let seq = self.state.next_session_seq.fetch_add(1, Ordering::Relaxed);
        let nonce =
            random_session_nonce().map_err(|err| core_to_rpc(&err, &self.state.redactor))?;
        let session_id = SessionId::new(format!("nex0-s{seq}-{}-{nonce}", now_epoch_ms()))
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;

        if let Some(ref tp) = traceparent {
            tracing::debug!(
                session_id = %session_id,
                traceparent = %tp,
                "created ACP session with propagated W3C traceparent"
            );
        }

        self.state
            .store
            .ensure_session(session_id.clone(), Some(cwd.clone()), now_epoch_ms())
            .await
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;

        let negotiated_caps = *self.state.client_capabilities.read().await;
        let config_options = build_config_options_json(&catalog, &selection, negotiated_caps);

        if let Some(mcp_mgr) = self.state.mcp_manager.read().await.clone() {
            mcp_mgr
                .bind_context(Some(session_id.clone()), Some(cwd.clone()))
                .await;
        }

        if let Some(perm_mgr) = self.state.permission_manager.read().await.clone() {
            perm_mgr
                .register_session_roots(session_id.clone(), root_set.clone())
                .await;
        }

        {
            let mut sessions = self.state.sessions.lock().await;
            let mut session_state = LogicalSessionState::new(cwd, selection, false);
            session_state.additional_roots = root_set.additional().to_vec();
            sessions.insert(session_id.clone(), session_state);
        }

        let mut post_notifs = vec![build_available_commands_notification(&session_id)];
        if let Some(mcp_notif) =
            process_client_forwarded_mcp_state(&self.state, &session_id, &forwarded_mcp_names).await
        {
            post_notifs.push(mcp_notif);
        }

        let mut body = json!({
            "sessionId": session_id.as_str(),
        });
        if !config_options.is_empty()
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("configOptions".to_owned(), Value::Array(config_options));
        }
        Ok((body, post_notifs))
    }

    async fn handle_session_load(
        &self,
        out_tx: &mpsc::Sender<Value>,
        params: Value,
    ) -> Result<(Value, Vec<Value>), JsonRpcError> {
        let traceparent = TraceParent::from_meta_params(&params);
        let forwarded_mcp_names = summarize_client_mcp_server_names(&params);
        let raw_additional_params = params.get("additionalDirectories").cloned();
        let req: LoadSessionRequest = serde_json::from_value(params).map_err(|err| {
            JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/load: {err}"))
        })?;

        let session_id = SessionId::new(req.session_id.0.as_ref())
            .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
        let cwd = canonicalize_cwd(&req.cwd)?;
        let root_set = crate::session_lifecycle::parse_additional_directories(
            &json!({ "additionalDirectories": raw_additional_params }),
            &cwd,
        )?;
        if let Some(worktree) = resolve_linked_git_worktree(&cwd) {
            tracing::debug!(
                worktree = worktree.worktree_root.as_str(),
                gitdir_readonly = worktree.gitdir_readonly.as_str(),
                "detected linked Git worktree with strictly read-only gitdir"
            );
        }
        if let Some(ref tp) = traceparent {
            tracing::debug!(
                session_id = %session_id,
                traceparent = %tp,
                "loading ACP session with propagated W3C traceparent"
            );
        }

        let known_sessions = self
            .state
            .store
            .list_sessions()
            .await
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;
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
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;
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

        let persisted_runtime_sessions = self
            .state
            .store
            .list_runtime_sessions(session_id.clone())
            .await
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;

        if let Some(mcp_mgr) = self.state.mcp_manager.read().await.clone() {
            mcp_mgr
                .bind_context(Some(session_id.clone()), Some(cwd.clone()))
                .await;
        }

        let persisted_summary = self
            .state
            .store
            .get_session_summary(session_id.clone())
            .await
            .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;
        let has_existing_title = persisted_summary
            .as_ref()
            .and_then(|s| s.title.as_ref())
            .is_some();

        if let Some(perm_mgr) = self.state.permission_manager.read().await.clone() {
            perm_mgr
                .register_session_roots(session_id.clone(), root_set.clone())
                .await;
        }

        let catalog = self.ensure_catalog().await;
        let negotiated_caps = *self.state.client_capabilities.read().await;
        let (config_options, active_model) = {
            let mut sessions = self.state.sessions.lock().await;
            let entry = sessions.entry(session_id.clone()).or_insert_with(|| {
                LogicalSessionState::new(
                    cwd.clone(),
                    SessionSelection::initial(
                        &catalog,
                        &self.state.config.orchestrator.default_agent,
                        self.state.config.context.compression.enabled,
                    ),
                    has_existing_title,
                )
            });
            entry.cwd = cwd;
            entry.additional_roots = root_set.additional().to_vec();
            for (handle, status) in persisted_runtime_sessions {
                if status == RuntimeSessionStatus::Active {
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

        // Emit `usage_update` on session/load strictly when real runtime token
        // usage and a known positive model context window are available.
        if let Some(model) = active_model
            && let Some(window_size) = model.context_window_tokens.filter(|s| *s > 0)
            && let Ok(metrics) = self
                .state
                .store
                .list_token_metrics(session_id.clone())
                .await
            && let Some(real_used) = metrics
                .iter()
                .rev()
                .find(|m| m.runtime_id == model.runtime_id && m.real_input_tokens.is_some())
                .and_then(|m| m.real_input_tokens)
        {
            emit_usage_update(out_tx, &session_id, real_used, window_size).await;
        }

        let mut post_notifs = vec![build_available_commands_notification(&session_id)];
        if let Some(mcp_notif) =
            process_client_forwarded_mcp_state(&self.state, &session_id, &forwarded_mcp_names).await
        {
            post_notifs.push(mcp_notif);
        }

        let mut body = json!({});
        if !config_options.is_empty()
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("configOptions".to_owned(), Value::Array(config_options));
        }
        Ok((body, post_notifs))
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
        let value = match params.get("value") {
            Some(Value::String(s)) => ConfigMutationValue::Str(s.as_str()),
            Some(Value::Bool(b)) => ConfigMutationValue::Bool(*b),
            _ => {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "missing string or boolean 'value'",
                ));
            }
        };

        let updated_options = self
            .apply_config_option_mutation(out_tx, raw_session_id, config_id, value)
            .await?;
        Ok(json!({ "configOptions": updated_options }))
    }

    async fn handle_set_mode(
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
        let Some(mode_id) = params.get("modeId").and_then(Value::as_str) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "missing string 'modeId'",
            ));
        };

        let _ = self
            .apply_config_option_mutation(
                out_tx,
                raw_session_id,
                CONFIG_ID_MODE,
                ConfigMutationValue::Str(mode_id),
            )
            .await?;
        Ok(json!({}))
    }

    async fn apply_config_option_mutation(
        &self,
        out_tx: &mpsc::Sender<Value>,
        raw_session_id: &str,
        config_id: &str,
        value: ConfigMutationValue<'_>,
    ) -> Result<Vec<Value>, JsonRpcError> {
        let session_id = SessionId::new(raw_session_id)
            .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
        let catalog = self.ensure_catalog().await;
        let is_local_toggle = matches!(config_id, CONFIG_ID_COMPRESSION | CONFIG_ID_FRESH_HANDOFF);

        // 1. Validate the requested selection against a cloned copy without holding
        //    the sessions lock across any runtime RPC.
        let (mut candidate_selection, existing_native) = {
            let sessions = self.state.sessions.lock().await;
            let Some(session) = sessions.get(&session_id) else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    format!("unknown sessionId '{session_id}'"),
                ));
            };
            if session.lifecycle.is_active() || session.active_turn.is_some() {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "cannot switch model, mode, or runtime while a turn is active; cancel first",
                ));
            }
            let mut candidate = session.selection.clone();
            match value {
                ConfigMutationValue::Str(s) => candidate.apply(&catalog, config_id, s),
                ConfigMutationValue::Bool(b) => candidate.apply_bool(config_id, b),
            }
            .map_err(|msg| JsonRpcError::new(ERR_INVALID_PARAMS, msg))?;
            let native = if is_local_toggle {
                None
            } else {
                candidate
                    .model
                    .as_ref()
                    .and_then(|m| session.native_sessions.get(&m.runtime_id))
                    .cloned()
            };
            (candidate, native)
        };

        // 2. If the target runtime already has an open native session, synchronize
        //    the change immediately. Local-only composer toggles skip runtime RPCs
        //    so initial `default_config_options` bursts remain fast and idempotent.
        let mut lost_native: Option<NativeSessionHandle> = None;
        if let (Some(target_model), Some(native_handle)) =
            (candidate_selection.model.as_ref(), existing_native.as_ref())
            && let Some(adapter) = self.state.registry.adapter(&target_model.runtime_id)
        {
            match adapter
                .configure_session(
                    native_handle,
                    SessionConfigRequest {
                        model_id: &target_model.model_id,
                        reasoning_effort: candidate_selection.reasoning.as_deref(),
                        mode_id: candidate_selection.mode.as_deref(),
                    },
                )
                .await
            {
                Ok(confirmed) => {
                    // Adopt runtime-clamped reasoning effort (e.g., xhigh -> high) and
                    // confirmed mode when the runtime explicitly echoed them.
                    if confirmed.verified_by_runtime {
                        candidate_selection.reasoning = confirmed.reasoning_effort;
                        candidate_selection.mode = confirmed.confirmed_mode_id;
                    }
                }
                Err(CoreError::NativeSessionLost(reason)) => {
                    let safe_reason = self.state.redactor.redact(&reason);
                    tracing::warn!(
                        "native session '{}' lost during config switch for runtime '{}': {}; evicting stale handle for next-turn reconstruction",
                        native_handle.native_session_id,
                        target_model.runtime_id,
                        safe_reason
                    );
                    self.state
                        .store
                        .upsert_runtime_session(
                            session_id.clone(),
                            native_handle.clone(),
                            RuntimeSessionStatus::Lost,
                            now_epoch_ms(),
                        )
                        .await
                        .map_err(|err| core_to_rpc(&err, &self.state.redactor))?;
                    lost_native = Some(native_handle.clone());
                }
                Err(err) => {
                    return Err(JsonRpcError::new(
                        ERR_INTERNAL,
                        format!("runtime rejected model/reasoning/mode switch: {err}"),
                    ));
                }
            }
        }

        // 3. Commit the validated (and runtime-confirmed) selection.
        let negotiated_caps = *self.state.client_capabilities.read().await;
        let (updated_options, previous_mode, active_mode) = {
            let mut sessions = self.state.sessions.lock().await;
            let Some(session) = sessions.get_mut(&session_id) else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    format!("unknown sessionId '{session_id}'"),
                ));
            };
            if session.lifecycle.is_active() || session.active_turn.is_some() {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "cannot switch model, mode, or runtime while a turn is active; cancel first",
                ));
            }
            if let Some(ref lost) = lost_native
                && session
                    .native_sessions
                    .get(&lost.runtime_id)
                    .is_some_and(|h| h.native_session_id == lost.native_session_id)
            {
                session.native_sessions.remove(&lost.runtime_id);
                session.last_announced_model = None;
            }
            let prev_mode = session.selection.mode.clone();
            let next_mode = candidate_selection.mode.clone();
            tracing::info!(
                session_id = %session_id,
                config_id = %config_id,
                mode = ?candidate_selection.mode,
                model = ?candidate_selection.model.as_ref().map(|m| m.qualified_id()),
                "applied ACP session config option"
            );
            session.selection = candidate_selection;
            (
                build_config_options_json(&catalog, &session.selection, negotiated_caps),
                prev_mode,
                next_mode,
            )
        };

        // Publish config_option_update notification to keep editor state synchronized.
        let _ = out_tx
            .send(build_notification(
                "session/update",
                json!({
                    "sessionId": session_id.as_str(),
                    "update": {
                        "sessionUpdate": "config_option_update",
                        "configOptions": updated_options,
                    }
                }),
            ))
            .await;

        // Also emit `current_mode_update` when native mode changed (or was explicitly set)
        // for broad ACP v1 client compatibility.
        if (config_id == CONFIG_ID_MODE || active_mode != previous_mode)
            && let Some(mode_id) = active_mode
        {
            let mode_notif = SessionNotification::new(
                AcpSessionId::new(session_id.as_str()),
                SessionUpdate::CurrentModeUpdate(CurrentModeUpdate::new(mode_id)),
            );
            if let Ok(mode_val) = serde_json::to_value(&mode_notif) {
                let _ = out_tx
                    .send(build_notification("session/update", mode_val))
                    .await;
            }
        }

        Ok(updated_options)
    }

    async fn handle_session_cancel(&self, params: Value) {
        let Ok(cancel) = serde_json::from_value::<CancelNotification>(params) else {
            return;
        };
        let Ok(session_id) = SessionId::new(cancel.session_id.0.as_ref()) else {
            return;
        };

        // Cascade cancellation to all active descendant subagents as well.
        let mut target_ids = vec![session_id.clone()];
        target_ids.extend(self.state.subagents.descendants_of(&session_id).await);

        let active_handles: Vec<(RuntimeId, NativeSessionHandle)> = {
            let mut sessions = self.state.sessions.lock().await;
            let mut handles = Vec::new();
            for sid in &target_ids {
                if let Some(s) = sessions.get_mut(sid) {
                    s.lifecycle.mark_cancelling();
                    if let Some(t) = s.active_turn.as_ref() {
                        handles.push((t.runtime_id.clone(), t.native_session.clone()));
                    }
                }
            }
            handles
        };

        if let Some(broker) = self.state.elicitation_broker.read().await.clone() {
            for sid in &target_ids {
                broker.cancel_session_elicitations(sid).await;
            }
        }

        for (runtime_id, native_session) in active_handles {
            if let Some(adapter) = self.state.registry.adapter(&runtime_id) {
                let _ = adapter.cancel_turn(&native_session).await;
            }
        }
    }

    async fn handle_workspace_revoke_notification(&self, params: Value) {
        let Some(raw_path) = params
            .get("workspaceRoot")
            .or_else(|| params.get("path"))
            .and_then(Value::as_str)
        else {
            return;
        };
        let Ok(root) = canonicalize_cwd(Path::new(raw_path)) else {
            return;
        };
        if let Err(err) = self.revoke_workspace_hot(&root).await {
            tracing::warn!(
                "workspace hot revocation failed for '{}': {}",
                root.as_str(),
                self.state.redactor.redact(&err.to_string())
            );
        }
    }

    /// Hot-revokes workspace trust (in-memory session trust + persisted SQLite
    /// trust), revokes active MCP grants for `root`, and cancels any active
    /// runtime turn currently executing inside `root`.
    pub async fn revoke_workspace_hot(
        &self,
        root: &CanonicalWorkspaceRoot,
    ) -> Result<bool, CoreError> {
        let mut revoked = false;
        if let Some(perm_mgr) = self.state.permission_manager.read().await.clone() {
            revoked = perm_mgr.revoke_workspace_hot(root).await?;
        }
        if let Some(mcp_mgr) = self.state.mcp_manager.read().await.clone() {
            mcp_mgr.revoke_workspace_tokens(root).await;
            if let Err(err) = mcp_mgr.revoke_all(Some(root)).await {
                tracing::warn!(
                    "failed revoking MCP grants during hot workspace revoke for '{}': {}",
                    root.as_str(),
                    self.state.redactor.redact(&err.to_string())
                );
            }
        }

        // Cancel every active or starting turn and any pending elicitations bound
        // to the revoked workspace immediately.
        let (revoked_sessions, active_handles): (
            Vec<SessionId>,
            Vec<(RuntimeId, NativeSessionHandle)>,
        ) = {
            let mut sessions = self.state.sessions.lock().await;
            let mut sids = Vec::new();
            let mut handles = Vec::new();
            for (sid, s) in sessions.iter_mut() {
                if &s.cwd == root || s.additional_roots.contains(root) {
                    sids.push(sid.clone());
                    s.lifecycle.mark_cancelling();
                    if let Some(t) = s.active_turn.as_ref() {
                        handles.push((t.runtime_id.clone(), t.native_session.clone()));
                    }
                }
            }
            (sids, handles)
        };
        if let Some(broker) = self.state.elicitation_broker.read().await.clone() {
            for sid in &revoked_sessions {
                broker.cancel_session_elicitations(sid).await;
            }
        }
        for (runtime_id, native_session) in active_handles {
            if let Some(adapter) = self.state.registry.adapter(&runtime_id) {
                let _ = adapter.cancel_turn(&native_session).await;
            }
        }
        Ok(revoked)
    }
}

#[derive(Debug, Clone, Copy)]
enum ConfigMutationValue<'a> {
    Str(&'a str),
    Bool(bool),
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
    let traceparent = TraceParent::from_meta_params(&params);
    let req: PromptRequest = serde_json::from_value(params).map_err(|err| {
        JsonRpcError::new(ERR_INVALID_PARAMS, format!("invalid session/prompt: {err}"))
    })?;

    let session_id = SessionId::new(req.session_id.0.as_ref())
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    let session_cwd = {
        let sessions = state.sessions.lock().await;
        let Some(session) = sessions.get(&session_id) else {
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                format!("unknown sessionId '{session_id}'"),
            ));
        };
        session.cwd.clone()
    };

    let prompt_redactor = state.redactor.snapshot();
    let (prompt_text, prompt_images, prompt_resources) =
        extract_prompt_content(&req.prompt, &session_cwd, &prompt_redactor)?;
    if prompt_text.trim().is_empty() && prompt_images.is_empty() && prompt_resources.is_empty() {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "prompt must contain at least one non-empty text, image, or embedded resource block",
        ));
    }
    let total_prompt_bytes = prompt_images
        .iter()
        .fold(prompt_text.len(), |acc, img| {
            acc.saturating_add(img.base64_len())
        })
        .saturating_add(
            prompt_resources
                .iter()
                .fold(0usize, |acc, res| acc.saturating_add(res.byte_len())),
        );
    state
        .config
        .limits
        .check_message_bytes(total_prompt_bytes)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;

    // Intercept local `/nex0-*` slash commands in 0 LLM tokens without touching
    // `session_events`, checkpoints, or external runtime adapters.
    if prompt_images.is_empty()
        && prompt_resources.is_empty()
        && let Some(local_cmd) = parse_local_command(&prompt_text)
    {
        return execute_local_command(state, out_tx, &session_id, local_cmd).await;
    }

    let turn_seq = state.next_turn_seq.fetch_add(1, Ordering::Relaxed);
    let turn_id = TurnId::new(format!("turn-{turn_seq}"))
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;

    let reserved = reserve_turn_slot(state, &session_id, &turn_id).await?;

    let negotiated_caps = *state.client_capabilities.read().await;
    emit_state_update(negotiated_caps, out_tx, &session_id, "running").await;

    let result = execute_reserved_prompt(
        state,
        out_tx,
        session_id.clone(),
        turn_id,
        reserved,
        PromptPayload {
            text: prompt_text,
            images: prompt_images,
            resources: prompt_resources,
            traceparent,
        },
    )
    .await;

    // Always release the per-session turn lock, wake any bounded waiter
    // ("Send now" or FIFO queue), and emit `idle` state on every exit path.
    {
        let mut sessions = state.sessions.lock().await;
        if let Some(session) = sessions.get_mut(&session_id) {
            session.lifecycle = TurnLifecycle::Idle;
            session.active_turn = None;
            session.turn_released.notify_waiters();
        }
    }
    emit_state_update(negotiated_caps, out_tx, &session_id, "idle").await;

    result
}

struct ReservedTurnPlan {
    cwd: CanonicalWorkspaceRoot,
    model: kat0_nex0_core::runtime::ModelDescriptor,
    reasoning: Option<String>,
    mode: Option<String>,
    compression_enabled: bool,
    force_fresh_handoff: bool,
    existing_native: Option<NativeSessionHandle>,
}

struct PromptPayload {
    text: String,
    images: Vec<PromptImage>,
    resources: Vec<PromptResource>,
    traceparent: Option<TraceParent>,
}

/// Acquires the exclusive turn slot for `session_id` with bounded "Send now"
/// cancel-drain waiting (`CANCEL_DRAIN_TIMEOUT`) and optional bounded FIFO
/// prompt queuing (`session.max_queued_prompts`).
async fn reserve_turn_slot(
    state: &Arc<ServerState>,
    session_id: &SessionId,
    turn_id: &TurnId,
) -> Result<ReservedTurnPlan, JsonRpcError> {
    let max_queued = state.config.session.max_queued_prompts;
    let queue_timeout = Duration::from_secs(state.config.orchestrator.turn_max_timeout_secs);
    let mut queued_slot_held = false;
    let mut drain_deadline: Option<tokio::time::Instant> = None;

    loop {
        let (wait_notify, wait_deadline) = {
            let mut sessions = state.sessions.lock().await;
            let Some(session) = sessions.get_mut(session_id) else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    format!("unknown sessionId '{session_id}'"),
                ));
            };

            if !session.lifecycle.is_active() && session.active_turn.is_none() {
                if queued_slot_held {
                    session.queued_prompts = session.queued_prompts.saturating_sub(1);
                }
                let Some(model) = session.selection.model.clone() else {
                    return Err(JsonRpcError::new(
                        ERR_INTERNAL,
                        "no available runtime models discovered for this session",
                    ));
                };
                session.lifecycle = TurnLifecycle::Running {
                    turn_id: turn_id.clone(),
                };
                let existing = session.native_sessions.get(&model.runtime_id).cloned();
                let fresh = session.selection.force_fresh_handoff;
                session.selection.force_fresh_handoff = false;
                return Ok(ReservedTurnPlan {
                    cwd: session.cwd.clone(),
                    model,
                    reasoning: session.selection.reasoning.clone(),
                    mode: session.selection.mode.clone(),
                    compression_enabled: session.selection.compression_enabled,
                    force_fresh_handoff: fresh,
                    existing_native: existing,
                });
            }

            if session.lifecycle.is_cancelling() {
                let deadline = *drain_deadline
                    .get_or_insert_with(|| tokio::time::Instant::now() + CANCEL_DRAIN_TIMEOUT);
                (Arc::clone(&session.turn_released), deadline)
            } else if max_queued > 0 {
                if !queued_slot_held {
                    if session.queued_prompts >= max_queued {
                        return Err(JsonRpcError::new(
                            ERR_INVALID_PARAMS,
                            format!(
                                "session prompt queue is full (max_queued_prompts = {max_queued})"
                            ),
                        ));
                    }
                    session.queued_prompts = session.queued_prompts.saturating_add(1);
                    queued_slot_held = true;
                }
                let deadline = *drain_deadline
                    .get_or_insert_with(|| tokio::time::Instant::now() + queue_timeout);
                (Arc::clone(&session.turn_released), deadline)
            } else {
                return Err(JsonRpcError::new(
                    ERR_INVALID_PARAMS,
                    "a turn is already running for this session",
                ));
            }
        };

        let notified = wait_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        // Re-check immediately after registering the Notify waiter so a release
        // that raced between dropping the lock and `enable()` is never missed.
        let already_idle = {
            let sessions = state.sessions.lock().await;
            sessions
                .get(session_id)
                .is_some_and(|s| !s.lifecycle.is_active() && s.active_turn.is_none())
        };
        if already_idle {
            continue;
        }

        if tokio::time::timeout_at(wait_deadline, notified)
            .await
            .is_err()
        {
            if queued_slot_held {
                let mut sessions = state.sessions.lock().await;
                if let Some(session) = sessions.get_mut(session_id) {
                    session.queued_prompts = session.queued_prompts.saturating_sub(1);
                }
            }
            return Err(JsonRpcError::new(
                ERR_INVALID_PARAMS,
                "previous turn did not finish draining before timeout; please retry",
            ));
        }
    }
}

async fn execute_reserved_prompt(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    session_id: SessionId,
    turn_id: TurnId,
    plan: ReservedTurnPlan,
    payload: PromptPayload,
) -> Result<Value, JsonRpcError> {
    let ReservedTurnPlan {
        cwd,
        model,
        reasoning,
        mode,
        compression_enabled,
        force_fresh_handoff,
        existing_native,
    } = plan;
    let PromptPayload {
        text: prompt_text,
        images: prompt_images,
        resources: prompt_resources,
        traceparent,
    } = payload;
    let Some(adapter) = state.registry.adapter(&model.runtime_id) else {
        return Err(JsonRpcError::new(
            ERR_INTERNAL,
            format!("runtime adapter '{}' is not registered", model.runtime_id),
        ));
    };

    if let Some(ref tp) = traceparent {
        tracing::debug!(
            session_id = %session_id,
            turn_id = turn_id.as_str(),
            runtime = %model.runtime_id,
            traceparent = %tp,
            "starting ACP turn with propagated W3C traceparent"
        );
    }

    // 1. Capture workspace drift snapshot at turn boundary and record WorkspaceDiff on change.
    let active_workspace = capture_and_record_workspace_drift(
        state,
        &session_id,
        &turn_id,
        &model.runtime_id,
        Some(&model.model_id),
        &cwd,
    )
    .await?;

    // 2. Build incremental handoff from confirmed checkpoint BEFORE appending current prompt.
    //    When the target runtime has no open native session in memory (e.g. first turn or
    //    evicted stale handle), ignore any prior SQLite checkpoint so a fresh native session
    //    never skips earlier events.
    let mut active_handoff = build_handoff_if_needed(
        state,
        out_tx,
        HandoffBuildRequest {
            session_id: &session_id,
            runtime_id: &model.runtime_id,
            prompt_text: &prompt_text,
            active_workspace: active_workspace.as_ref(),
            force_reconstruct: force_fresh_handoff,
            ignore_checkpoint: existing_native.is_none() || force_fresh_handoff,
            compression_enabled,
            exclude_event_id: None,
        },
    )
    .await?;

    if let Some((pkg, _backend)) = &active_handoff {
        let redacted_handoff = state.redactor.redact(&pkg.rendered);
        state
            .store
            .append_event(NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: turn_id.clone(),
                runtime_id: model.runtime_id.clone(),
                model_id: Some(model.model_id.clone()),
                kind: EventKind::Handoff,
                criticality: Criticality::Critical,
                content: redacted_handoff,
                created_at_ms: now_epoch_ms(),
            })
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
    }

    // 3. Persist attached images and oversized embedded `@` resources in payload_blobs
    //    (`blake3`) so `session_events` and future handoffs stay compact while preserving
    //    exact lookup references.
    let mut attachment_refs = Vec::with_capacity(prompt_images.len() + prompt_resources.len());
    for img in &prompt_images {
        let blob = PayloadBlob::from_bytes(img.data().as_bytes().to_vec(), now_epoch_ms());
        let hash = blob.blob_hash.clone();
        state
            .store
            .put_payload_blob(blob)
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
        attachment_refs.push(format!(
            "[image: {}, ~{} bytes, payload_ref:{}]",
            img.mime_type(),
            img.approx_decoded_bytes(),
            hash.as_str()
        ));
    }
    for res in &prompt_resources {
        match res.text() {
            Some(body) if body.len() > RESOURCE_SPILL_THRESHOLD_BYTES => {
                let blob = PayloadBlob::from_bytes(body.as_bytes().to_vec(), now_epoch_ms());
                let hash = blob.blob_hash.clone();
                state
                    .store
                    .put_payload_blob(blob)
                    .await
                    .map_err(|err| core_to_rpc(&err, &state.redactor))?;
                attachment_refs.push(format!(
                    "[embedded_resource: {}, {} bytes, payload_ref:{}]",
                    res.uri(),
                    res.byte_len(),
                    hash.as_str()
                ));
            }
            Some(_) => {
                attachment_refs.push(format!(
                    "[embedded_resource: {}, {} bytes]",
                    res.uri(),
                    res.byte_len()
                ));
            }
            None => {
                attachment_refs.push(format!(
                    "[resource_link: {} ({})]",
                    res.name().unwrap_or(res.uri()),
                    res.uri()
                ));
            }
        }
    }
    let redacted_prompt = state.redactor.redact(&prompt_text);
    let stored_prompt_content = if attachment_refs.is_empty() {
        redacted_prompt
    } else if redacted_prompt.trim().is_empty() {
        attachment_refs.join("\n")
    } else {
        format!("{redacted_prompt}\n{}", attachment_refs.join("\n"))
    };
    let user_prompt_event = state
        .store
        .append_event(NewSessionEvent {
            session_id: session_id.clone(),
            turn_id: turn_id.clone(),
            runtime_id: model.runtime_id.clone(),
            model_id: Some(model.model_id.clone()),
            kind: EventKind::UserPrompt,
            criticality: Criticality::Critical,
            content: stored_prompt_content,
            created_at_ms: now_epoch_ms(),
        })
        .await
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;

    maybe_auto_title_session(state, out_tx, &session_id, &prompt_text).await;
    let stream_message_id = format!("msg-ev-{}", user_prompt_event.event_id.0);

    #[cfg(feature = "acp-unstable-v2")]
    {
        let caps = *state.client_capabilities.read().await;
        if let Some(cursor_id) = crate::unstable_v2::emit_fork_cursor_update(
            caps,
            out_tx,
            &session_id,
            user_prompt_event.event_id,
            &stream_message_id,
        )
        .await
        {
            let mut sessions = state.sessions.lock().await;
            if let Some(session) = sessions.get_mut(&session_id) {
                session
                    .fork_cursors
                    .insert(cursor_id, user_prompt_event.event_id);
            }
        }
    }

    // Bind local MCP manager to the active session workspace and turn attribution.
    if let Some(mcp_mgr) = state.mcp_manager.read().await.clone() {
        mcp_mgr
            .bind_context(Some(session_id.clone()), Some(cwd.clone()))
            .await;
    }
    let _attribution_guard = ActiveTurnAttributionGuard::enter(
        Arc::clone(&state.active_turn_attribution),
        ActiveTurnAttribution {
            session_id: session_id.clone(),
            turn_id: turn_id.clone(),
            runtime_id: model.runtime_id.clone(),
            model_id: Some(model.model_id.clone()),
        },
    );

    // 4. Obtain or start the native runtime session and confirm active model/reasoning/mode.
    let (mut native_session, verified_by_runtime, effective_reasoning, effective_mode) =
        match existing_native {
            Some(handle) => {
                match adapter
                    .configure_session(
                        &handle,
                        SessionConfigRequest {
                            model_id: &model.model_id,
                            reasoning_effort: reasoning.as_deref(),
                            mode_id: mode.as_deref(),
                        },
                    )
                    .await
                {
                    Ok(confirmed) => {
                        let eff_reasoning = if confirmed.verified_by_runtime {
                            confirmed.reasoning_effort
                        } else {
                            reasoning.clone()
                        };
                        let eff_mode = if confirmed.verified_by_runtime {
                            confirmed.confirmed_mode_id
                        } else {
                            mode.clone()
                        };
                        (
                            handle,
                            confirmed.verified_by_runtime,
                            eff_reasoning,
                            eff_mode,
                        )
                    }
                    Err(CoreError::NativeSessionLost(reason)) => {
                        let safe_reason = state.redactor.redact(&reason);
                        tracing::warn!(
                            "native session '{}' lost before turn for runtime '{}': {}; reconstructing conservatively",
                            handle.native_session_id,
                            model.runtime_id,
                            safe_reason
                        );
                        state
                            .store
                            .upsert_runtime_session(
                                session_id.clone(),
                                handle.clone(),
                                RuntimeSessionStatus::Lost,
                                now_epoch_ms(),
                            )
                            .await
                            .map_err(|err| core_to_rpc(&err, &state.redactor))?;

                        let started = start_and_register_native_session(
                            state,
                            adapter.as_ref(),
                            &session_id,
                            &cwd,
                            &model.model_id,
                            reasoning.as_deref(),
                        )
                        .await?;
                        let confirmed = adapter
                            .configure_session(
                                &started,
                                SessionConfigRequest {
                                    model_id: &model.model_id,
                                    reasoning_effort: reasoning.as_deref(),
                                    mode_id: mode.as_deref(),
                                },
                            )
                            .await
                            .ok();
                        let verified = confirmed.as_ref().is_some_and(|c| c.verified_by_runtime);
                        let eff_reasoning = confirmed
                            .as_ref()
                            .filter(|c| c.verified_by_runtime)
                            .map(|c| c.reasoning_effort.clone())
                            .unwrap_or_else(|| reasoning.clone());
                        let eff_mode = confirmed
                            .as_ref()
                            .filter(|c| c.verified_by_runtime)
                            .map(|c| c.confirmed_mode_id.clone())
                            .unwrap_or_else(|| mode.clone());

                        let reconstructed = build_handoff_if_needed(
                            state,
                            out_tx,
                            HandoffBuildRequest {
                                session_id: &session_id,
                                runtime_id: &model.runtime_id,
                                prompt_text: &prompt_text,
                                active_workspace: active_workspace.as_ref(),
                                force_reconstruct: true,
                                ignore_checkpoint: true,
                                compression_enabled,
                                exclude_event_id: Some(user_prompt_event.event_id),
                            },
                        )
                        .await?;
                        if let Some((pkg, _backend)) = &reconstructed {
                            let redacted_handoff = state.redactor.redact(&pkg.rendered);
                            state
                                .store
                                .append_event(NewSessionEvent {
                                    session_id: session_id.clone(),
                                    turn_id: turn_id.clone(),
                                    runtime_id: model.runtime_id.clone(),
                                    model_id: Some(model.model_id.clone()),
                                    kind: EventKind::Handoff,
                                    criticality: Criticality::Critical,
                                    content: redacted_handoff,
                                    created_at_ms: now_epoch_ms(),
                                })
                                .await
                                .map_err(|err| core_to_rpc(&err, &state.redactor))?;
                        }
                        active_handoff = reconstructed;
                        (started, verified, eff_reasoning, eff_mode)
                    }
                    Err(err) => {
                        return Err(JsonRpcError::new(
                            ERR_INTERNAL,
                            format!("failed to confirm active model/mode on runtime: {err}"),
                        ));
                    }
                }
            }
            None => {
                let started = start_and_register_native_session(
                    state,
                    adapter.as_ref(),
                    &session_id,
                    &cwd,
                    &model.model_id,
                    reasoning.as_deref(),
                )
                .await?;
                let confirmed = adapter
                    .configure_session(
                        &started,
                        SessionConfigRequest {
                            model_id: &model.model_id,
                            reasoning_effort: reasoning.as_deref(),
                            mode_id: mode.as_deref(),
                        },
                    )
                    .await
                    .ok();
                let verified = confirmed.as_ref().is_some_and(|c| c.verified_by_runtime);
                let eff_reasoning = confirmed
                    .as_ref()
                    .filter(|c| c.verified_by_runtime)
                    .map(|c| c.reasoning_effort.clone())
                    .unwrap_or_else(|| reasoning.clone());
                let eff_mode = confirmed
                    .as_ref()
                    .filter(|c| c.verified_by_runtime)
                    .map(|c| c.confirmed_mode_id.clone())
                    .unwrap_or_else(|| mode.clone());
                (started, verified, eff_reasoning, eff_mode)
            }
        };

    let cancelled_early =
        set_active_turn(state, &session_id, &model.runtime_id, &native_session).await;
    if cancelled_early {
        let _ = adapter.cancel_turn(&native_session).await;
        return serde_json::to_value(PromptResponse::new(StopReason::Cancelled))
            .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")));
    }

    let turn_redactor = state.redactor.snapshot();

    // Emit a concise, runtime-confirmed active-model banner directly to Zed
    // when starting or switching (runtime, model, reasoning, mode). Never
    // persisted to `session_events` so handoffs and FTS5 remain unpolluted.
    if state.config.session.announce_active_model {
        let next_key = AnnouncedSessionState {
            runtime_id: model.runtime_id.clone(),
            model_id: model.model_id.clone(),
            reasoning: effective_reasoning.clone(),
            mode: effective_mode.clone(),
        };
        let prev_announced = {
            let mut sessions = state.sessions.lock().await;
            sessions.get_mut(&session_id).and_then(|s| {
                if s.last_announced_model.as_ref() == Some(&next_key) {
                    None
                } else {
                    Some(s.last_announced_model.replace(next_key.clone()))
                }
            })
        };
        if let Some(prev_opt) = prev_announced {
            let banner = format_active_model_banner(
                prev_opt.as_ref(),
                &model.runtime_id,
                &model.model_id,
                effective_reasoning.as_deref(),
                effective_mode.as_deref(),
                active_handoff.as_ref().map(|(pkg, _)| pkg.reconstructed),
                verified_by_runtime,
            );
            let safe_banner = turn_redactor.redact(&banner);
            let notif = SessionNotification::new(
                AcpSessionId::new(session_id.as_str()),
                SessionUpdate::AgentThoughtChunk(ContentChunk::new(ContentBlock::Text(
                    TextContent::new(safe_banner),
                ))),
            );
            if let Ok(notif_val) = serde_json::to_value(&notif) {
                let _ = out_tx
                    .send(build_notification("session/update", notif_val))
                    .await;
            }
        }
    }
    let host_mediator: Option<Arc<dyn RuntimeHostMediator>> = state
        .permission_manager
        .read()
        .await
        .clone()
        .map(|mgr| mgr as Arc<dyn RuntimeHostMediator>);
    let input = PromptInput {
        session_id: session_id.clone(),
        workspace_root: cwd.clone(),
        turn_id: turn_id.clone(),
        native_session: native_session.clone(),
        model_id: model.model_id.clone(),
        reasoning_effort: reasoning.clone(),
        mode_id: effective_mode.clone(),
        handoff_context: active_handoff.as_ref().map(|(pkg, _)| pkg.rendered.clone()),
        prompt: prompt_text.clone(),
        images: prompt_images.clone(),
        embedded_resources: prompt_resources.clone(),
        host_mediator: host_mediator.clone(),
        traceparent: traceparent.clone(),
    };

    // 5. Execute turn; only NativeSessionLost triggers conservative single reconstruction.
    let negotiated_caps = *state.client_capabilities.read().await;
    let mut activity = TurnActivityTracker::default();
    let outcome = match adapter
        .run_turn(
            input,
            make_turn_sink(TurnSinkContext {
                caps: negotiated_caps,
                out_tx,
                session_id: &session_id,
                cwd: &cwd,
                limits: state.config.limits,
                redactor: &turn_redactor,
                tracker: &activity,
                message_id: stream_message_id.clone(),
            }),
        )
        .await
    {
        Ok(outcome) => outcome,
        Err(CoreError::NativeSessionLost(reason)) => {
            tracing::warn!(
                "native session '{}' lost for runtime '{}': {}; reconstructing conservatively",
                native_session.native_session_id,
                model.runtime_id,
                turn_redactor.redact(&reason)
            );
            emit_notice_if_supported(
                negotiated_caps,
                out_tx,
                &session_id,
                "info",
                "Native runtime session reconstructed",
                &format!(
                    "Native session on '{}' expired; conservatively rebuilding context on a fresh runtime session.",
                    model.runtime_id
                ),
                &turn_redactor,
            )
            .await;
            state
                .store
                .upsert_runtime_session(
                    session_id.clone(),
                    native_session.clone(),
                    RuntimeSessionStatus::Lost,
                    now_epoch_ms(),
                )
                .await
                .map_err(|err| core_to_rpc(&err, &state.redactor))?;

            native_session = start_and_register_native_session(
                state,
                adapter.as_ref(),
                &session_id,
                &cwd,
                &model.model_id,
                reasoning.as_deref(),
            )
            .await?;
            let cancelled_early =
                set_active_turn(state, &session_id, &model.runtime_id, &native_session).await;
            if cancelled_early {
                let _ = adapter.cancel_turn(&native_session).await;
                return serde_json::to_value(PromptResponse::new(StopReason::Cancelled)).map_err(
                    |err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")),
                );
            }

            let reconstructed = build_handoff_if_needed(
                state,
                out_tx,
                HandoffBuildRequest {
                    session_id: &session_id,
                    runtime_id: &model.runtime_id,
                    prompt_text: &prompt_text,
                    active_workspace: active_workspace.as_ref(),
                    force_reconstruct: true,
                    ignore_checkpoint: true,
                    compression_enabled,
                    exclude_event_id: Some(user_prompt_event.event_id),
                },
            )
            .await?;

            if let Some((pkg, _backend)) = &reconstructed {
                let redacted_handoff = turn_redactor.redact(&pkg.rendered);
                state
                    .store
                    .append_event(NewSessionEvent {
                        session_id: session_id.clone(),
                        turn_id: turn_id.clone(),
                        runtime_id: model.runtime_id.clone(),
                        model_id: Some(model.model_id.clone()),
                        kind: EventKind::Handoff,
                        criticality: Criticality::Critical,
                        content: redacted_handoff,
                        created_at_ms: now_epoch_ms(),
                    })
                    .await
                    .map_err(|err| core_to_rpc(&err, &state.redactor))?;
            }

            let retry_handoff_context = reconstructed.as_ref().map(|(pkg, _)| pkg.rendered.clone());
            active_handoff = reconstructed;

            let retry_input = PromptInput {
                session_id: session_id.clone(),
                workspace_root: cwd.clone(),
                turn_id: turn_id.clone(),
                native_session,
                model_id: model.model_id.clone(),
                reasoning_effort: reasoning,
                mode_id: effective_mode,
                handoff_context: retry_handoff_context,
                prompt: prompt_text,
                images: prompt_images,
                embedded_resources: prompt_resources,
                host_mediator,
                traceparent,
            };

            activity = TurnActivityTracker::default();
            adapter
                .run_turn(
                    retry_input,
                    make_turn_sink(TurnSinkContext {
                        caps: negotiated_caps,
                        out_tx,
                        session_id: &session_id,
                        cwd: &cwd,
                        limits: state.config.limits,
                        redactor: &turn_redactor,
                        tracker: &activity,
                        message_id: stream_message_id.clone(),
                    }),
                )
                .await
                .map_err(|err| core_to_rpc_with_config(&err, &state.config, &state.redactor))?
        }
        Err(err) => {
            if let CoreError::RuntimeAuthRequired { ref runtime, .. } = err {
                let login_cmd = runtime_login_command(&state.config, runtime);
                emit_notice_if_supported(
                    negotiated_caps,
                    out_tx,
                    &session_id,
                    "error",
                    &format!("Authentication required for '{runtime}'"),
                    &format!(
                        "Run '{login_cmd}' in your terminal or click Log in to re-authenticate '{runtime}'."
                    ),
                    &turn_redactor,
                )
                .await;
            } else if let CoreError::RuntimeQuotaExhausted { ref runtime, .. } = err {
                emit_notice_if_supported(
                    negotiated_caps,
                    out_tx,
                    &session_id,
                    "warning",
                    &format!("Quota exceeded for '{runtime}'"),
                    &format!(
                        "Runtime '{runtime}' reported quota exhaustion or rate limiting. Switch model/runtime in the selector to continue seamlessly."
                    ),
                    &turn_redactor,
                )
                .await;
            }
            return Err(core_to_rpc_with_config(
                &err,
                &state.config,
                &state.redactor,
            ));
        }
    };

    drop(_attribution_guard);

    let effective_model_id = outcome
        .confirmed_model_id
        .clone()
        .unwrap_or_else(|| model.model_id.clone());

    // 6. Persist redacted reply (spilling oversized outputs to payload_blobs)
    //    plus structured tool summary and task_state updates from the turn.
    let mut last_event_id = user_prompt_event.event_id;
    if !outcome.final_text.is_empty() {
        let redacted_reply = turn_redactor.redact(&outcome.final_text);
        let stored_content = maybe_spill_large_output(
            &state.store,
            redacted_reply,
            state.config.limits.max_tool_output_bytes,
        )
        .await?;
        let assistant_event = state
            .store
            .append_event(NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: turn_id.clone(),
                runtime_id: model.runtime_id.clone(),
                model_id: Some(effective_model_id.clone()),
                kind: EventKind::AssistantMessage,
                criticality: Criticality::Compressible,
                content: stored_content,
                created_at_ms: now_epoch_ms(),
            })
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
        last_event_id = assistant_event.event_id;
    }

    let snapshot = activity.snapshot();
    if let Some((summary_text, had_failure)) = snapshot.render_tool_summary() {
        let redacted_summary = turn_redactor.redact(&summary_text);
        let tool_summary_event = state
            .store
            .append_event(NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: turn_id.clone(),
                runtime_id: model.runtime_id.clone(),
                model_id: Some(effective_model_id.clone()),
                kind: EventKind::ToolResult,
                criticality: if had_failure {
                    Criticality::Critical
                } else {
                    Criticality::Compressible
                },
                content: redacted_summary,
                created_at_ms: now_epoch_ms(),
            })
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
        last_event_id = tool_summary_event.event_id;
    }

    let task_ts = now_epoch_ms();
    if let Some(plan_steps) = snapshot.latest_plan
        && !plan_steps.is_empty()
    {
        for (idx, step) in plan_steps.into_iter().take(24).enumerate() {
            let safe_title = truncate_utf8(&turn_redactor.redact(&step.content), 240).to_owned();
            if safe_title.trim().is_empty() {
                continue;
            }
            let _ = state
                .store
                .upsert_task(TaskItem {
                    task_id: format!("plan-{}", idx + 1),
                    session_id: session_id.clone(),
                    title: safe_title,
                    status: step.status,
                    updated_at_ms: task_ts,
                })
                .await;
        }
    } else if outcome.state != TurnState::Completed {
        let single_line = user_prompt_event.content.replace(['\r', '\n'], " ");
        let safe_title = truncate_utf8(single_line.trim(), MAX_COMPACT_PREVIEW_BYTES).to_owned();
        if !safe_title.is_empty() {
            let _ = state
                .store
                .upsert_task(TaskItem {
                    task_id: format!("open-{}", turn_id.as_str()),
                    session_id: session_id.clone(),
                    title: safe_title,
                    status: TaskStatus::Blocked,
                    updated_at_ms: task_ts,
                })
                .await;
        }
    }

    // 7. Conservative checkpoint advancement: ONLY confirmed Completed turns advance checkpoints.
    if state.config.session.checkpoint && outcome.state.may_advance_checkpoint() {
        state
            .store
            .set_checkpoint(Checkpoint {
                session_id: session_id.clone(),
                runtime_id: model.runtime_id.clone(),
                last_confirmed_event_id: last_event_id,
                updated_at_ms: now_epoch_ms(),
            })
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
    }

    // 8. Record disaggregated token telemetry strictly separating estimated handoff
    //    savings from real token usage reported by the runtime.
    if state.config.telemetry.tokens.enabled {
        let metric = match active_handoff {
            Some((pkg, backend)) => TokenMetricRecord {
                metric_id: None,
                session_id: session_id.clone(),
                runtime_id: model.runtime_id.clone(),
                model_id: Some(effective_model_id),
                turn_id,
                estimated_original_bytes: pkg.estimated_original_bytes,
                estimated_final_bytes: pkg.estimated_final_bytes,
                estimated_original_tokens: pkg.estimated_original_tokens,
                estimated_final_tokens: pkg.estimated_final_tokens,
                savings: pkg.savings,
                real_input_tokens: outcome.real_input_tokens,
                real_output_tokens: outcome.real_output_tokens,
                compression_ms: pkg.compression_ms,
                peak_rss_kb: read_peak_rss_kb(),
                used_fallback: pkg.used_fallback,
                compressor_backend: backend,
                recorded_at_ms: now_epoch_ms(),
            },
            None => TokenMetricRecord {
                metric_id: None,
                session_id: session_id.clone(),
                runtime_id: model.runtime_id.clone(),
                model_id: Some(effective_model_id),
                turn_id,
                estimated_original_bytes: 0,
                estimated_final_bytes: 0,
                estimated_original_tokens: 0,
                estimated_final_tokens: 0,
                savings: TokenSavingsBreakdown::default(),
                real_input_tokens: outcome.real_input_tokens,
                real_output_tokens: outcome.real_output_tokens,
                compression_ms: 0,
                peak_rss_kb: read_peak_rss_kb(),
                used_fallback: false,
                compressor_backend: selected_compressor_label(&state.config).to_owned(),
                recorded_at_ms: now_epoch_ms(),
            },
        };
        if let Err(err) = state.store.record_token_metric(metric).await {
            tracing::warn!("failed to persist token_metrics telemetry: {err}");
        }
    }

    // 9. Emit `usage_update` strictly when the runtime reported real input token
    //    usage AND the active model advertises a positive known context window.
    if let (Some(real_used), Some(window_size)) = (
        outcome.real_input_tokens,
        model.context_window_tokens.filter(|s| *s > 0),
    ) {
        emit_usage_update(out_tx, &session_id, real_used, window_size).await;
    }

    let stop_reason = match outcome.state {
        TurnState::Completed => StopReason::EndTurn,
        TurnState::Cancelled => StopReason::Cancelled,
        TurnState::Failed | TurnState::Uncertain | TurnState::Running => StopReason::Refusal,
    };

    serde_json::to_value(PromptResponse::new(stop_reason))
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("serialize error: {err}")))
}

fn runtime_login_command(config: &Nex0Config, runtime: &str) -> String {
    config
        .agents
        .get(runtime)
        .map(|cfg| format!("{} login", cfg.command))
        .unwrap_or_else(|| format!("{runtime} login"))
}

async fn start_and_register_native_session(
    state: &Arc<ServerState>,
    adapter: &dyn kat0_nex0_core::runtime::RuntimeAdapter,
    session_id: &SessionId,
    cwd: &CanonicalWorkspaceRoot,
    model_id: &str,
    reasoning: Option<&str>,
) -> Result<NativeSessionHandle, JsonRpcError> {
    let injections = match state.mcp_manager.read().await.clone() {
        Some(mgr) => match mgr
            .injections_for_session(session_id.clone(), cwd.clone())
            .await
        {
            Ok(scoped) => scoped,
            Err(err) => {
                tracing::warn!(
                    "failed issuing per-session MCP broker token for '{}'; using default broker injection: {err}",
                    session_id.as_str()
                );
                mgr.injections().to_vec()
            }
        },
        None => Vec::new(),
    };
    let sandbox = match state.permission_manager.read().await.clone() {
        Some(mgr) => mgr.native_sandbox_policy(session_id, cwd).await,
        None => NativeSandboxPolicy::from_config(&state.config.permissions, false),
    };
    let started = adapter
        .start_session(session_id, cwd, model_id, reasoning, &injections, &sandbox)
        .await
        .map_err(|err| core_to_rpc_with_config(&err, &state.config, &state.redactor))?;
    state
        .store
        .upsert_runtime_session(
            session_id.clone(),
            started.clone(),
            RuntimeSessionStatus::Active,
            now_epoch_ms(),
        )
        .await
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;
    let mut sessions = state.sessions.lock().await;
    if let Some(session) = sessions.get_mut(session_id) {
        session
            .native_sessions
            .insert(started.runtime_id.clone(), started.clone());
    }
    Ok(started)
}

async fn set_active_turn(
    state: &Arc<ServerState>,
    session_id: &SessionId,
    runtime_id: &RuntimeId,
    native_session: &NativeSessionHandle,
) -> bool {
    let mut sessions = state.sessions.lock().await;
    if let Some(session) = sessions.get_mut(session_id) {
        session.active_turn = Some(ActiveTurn {
            runtime_id: runtime_id.clone(),
            native_session: native_session.clone(),
        });
        return session.lifecycle.is_cancelling();
    }
    false
}

/// Maximum number of tool activity records retained per turn for structured summaries.
const MAX_TRACKED_TOOLS_PER_TURN: usize = 32;

#[derive(Debug, Clone)]
struct RecordedToolActivity {
    call_id: String,
    title: String,
    status: ToolCallEventStatus,
    output_preview: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct TurnActivitySnapshot {
    latest_plan: Option<Vec<PlanStep>>,
    tools: Vec<RecordedToolActivity>,
}

impl TurnActivitySnapshot {
    fn render_tool_summary(&self) -> Option<(String, bool)> {
        if self.tools.is_empty() {
            return None;
        }
        let mut had_failure = false;
        let mut lines = Vec::with_capacity(self.tools.len() + 1);
        lines.push("Turn tool activity summary:".to_owned());
        for tool in &self.tools {
            let status_tag = match tool.status {
                ToolCallEventStatus::Pending => "pending",
                ToolCallEventStatus::InProgress => "in_progress",
                ToolCallEventStatus::Completed => "completed",
                ToolCallEventStatus::Failed => {
                    had_failure = true;
                    "failed"
                }
            };
            match &tool.output_preview {
                Some(preview) if !preview.is_empty() => {
                    lines.push(format!("- [{status_tag}] {} :: {preview}", tool.title));
                }
                _ => {
                    lines.push(format!("- [{status_tag}] {}", tool.title));
                }
            }
        }
        let joined = lines.join("\n");
        Some((
            truncate_utf8(&joined, MAX_TOOL_SUMMARY_BYTES).to_owned(),
            had_failure,
        ))
    }
}

struct ActiveTurnAttributionGuard {
    slot: Arc<StdRwLock<Option<ActiveTurnAttribution>>>,
}

impl ActiveTurnAttributionGuard {
    fn enter(
        slot: Arc<StdRwLock<Option<ActiveTurnAttribution>>>,
        attribution: ActiveTurnAttribution,
    ) -> Self {
        *slot.write().unwrap_or_else(PoisonError::into_inner) = Some(attribution);
        Self { slot }
    }
}

impl Drop for ActiveTurnAttributionGuard {
    fn drop(&mut self) {
        *self.slot.write().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

#[derive(Debug, Default, Clone)]
struct TurnActivityTracker {
    inner: Arc<StdMutex<TurnActivitySnapshot>>,
}

impl TurnActivityTracker {
    fn record_tool_started(&self, call_id: String, title: String, status: ToolCallEventStatus) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = guard.tools.iter_mut().find(|t| t.call_id == call_id) {
            existing.title = title;
            existing.status = status;
            return;
        }
        if guard.tools.len() < MAX_TRACKED_TOOLS_PER_TURN {
            guard.tools.push(RecordedToolActivity {
                call_id,
                title,
                status,
                output_preview: None,
            });
        }
    }

    fn record_tool_updated(
        &self,
        call_id: &str,
        title: Option<&str>,
        status: Option<ToolCallEventStatus>,
        output: Option<&str>,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let preview = output.map(|o| {
            let single = o.replace(['\r', '\n'], " ");
            truncate_utf8(single.trim(), MAX_COMPACT_PREVIEW_BYTES).to_owned()
        });
        if let Some(existing) = guard.tools.iter_mut().find(|t| t.call_id == call_id) {
            if let Some(t) = title {
                existing.title = t.to_owned();
            }
            if let Some(s) = status {
                existing.status = s;
            }
            if let Some(p) = preview
                && !p.is_empty()
            {
                existing.output_preview = Some(p);
            }
        } else if guard.tools.len() < MAX_TRACKED_TOOLS_PER_TURN {
            guard.tools.push(RecordedToolActivity {
                call_id: call_id.to_owned(),
                title: title.unwrap_or("tool").to_owned(),
                status: status.unwrap_or(ToolCallEventStatus::InProgress),
                output_preview: preview.filter(|p| !p.is_empty()),
            });
        }
    }

    fn record_plan(&self, steps: Vec<PlanStep>) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.latest_plan = Some(steps);
    }

    fn snapshot(&self) -> TurnActivitySnapshot {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn map_tool_kind_to_acp(kind: ToolCallEventKind) -> ToolKind {
    match kind {
        ToolCallEventKind::Read => ToolKind::Read,
        ToolCallEventKind::Edit => ToolKind::Edit,
        ToolCallEventKind::Delete => ToolKind::Delete,
        ToolCallEventKind::Move => ToolKind::Move,
        ToolCallEventKind::Search => ToolKind::Search,
        ToolCallEventKind::Execute => ToolKind::Execute,
        ToolCallEventKind::Think => ToolKind::Think,
        ToolCallEventKind::Fetch => ToolKind::Fetch,
        ToolCallEventKind::Other => ToolKind::Other,
    }
}

fn map_tool_status_to_acp(status: ToolCallEventStatus) -> ToolCallStatus {
    match status {
        ToolCallEventStatus::Pending => ToolCallStatus::Pending,
        ToolCallEventStatus::InProgress => ToolCallStatus::InProgress,
        ToolCallEventStatus::Completed => ToolCallStatus::Completed,
        ToolCallEventStatus::Failed => ToolCallStatus::Failed,
    }
}

fn map_plan_priority_to_acp(priority: PlanStepPriority) -> PlanEntryPriority {
    match priority {
        PlanStepPriority::High => PlanEntryPriority::High,
        PlanStepPriority::Medium => PlanEntryPriority::Medium,
        PlanStepPriority::Low => PlanEntryPriority::Low,
    }
}

fn map_task_status_to_acp_plan(status: TaskStatus) -> PlanEntryStatus {
    match status {
        TaskStatus::Pending | TaskStatus::Blocked => PlanEntryStatus::Pending,
        TaskStatus::InProgress => PlanEntryStatus::InProgress,
        TaskStatus::Completed => PlanEntryStatus::Completed,
    }
}

fn sanitize_tool_locations(
    cwd: &CanonicalWorkspaceRoot,
    locations: Vec<ToolLocation>,
) -> Vec<ToolCallLocation> {
    let mut out = Vec::with_capacity(locations.len());
    for loc in locations {
        if let Ok(resolved) = resolve_contained_workspace_path(cwd, &loc.path) {
            let mut acp_loc = ToolCallLocation::new(resolved);
            if let Some(line) = loc.line {
                acp_loc = acp_loc.line(line);
            }
            out.push(acp_loc);
        }
    }
    out
}

fn sanitize_tool_diff(
    cwd: &CanonicalWorkspaceRoot,
    limits: PayloadLimits,
    redactor: &SecretRedactor,
    diff: ToolDiff,
) -> Option<ToolCallContent> {
    let resolved = resolve_contained_workspace_path(cwd, &diff.path).ok()?;
    let safe_old = diff.old_text.map(|old| redactor.redact(&old));
    let safe_new = redactor.redact(&diff.new_text);
    let total_bytes = safe_old
        .as_ref()
        .map_or(0, String::len)
        .saturating_add(safe_new.len());
    if total_bytes > limits.max_tool_output_bytes {
        let summary = format!(
            "[kat0-nex0] inline diff for '{resolved}' ({total_bytes} bytes) exceeded max_tool_output_bytes ({}); omitted inline diff payload.",
            limits.max_tool_output_bytes
        );
        return Some(ToolCallContent::from(ContentBlock::Text(TextContent::new(
            summary,
        ))));
    }
    let mut acp_diff = Diff::new(resolved, safe_new);
    if let Some(old) = safe_old {
        acp_diff = acp_diff.old_text(old);
    }
    Some(ToolCallContent::Diff(acp_diff))
}

struct TurnSinkContext<'a> {
    caps: NegotiatedClientCapabilities,
    out_tx: &'a mpsc::Sender<Value>,
    session_id: &'a SessionId,
    cwd: &'a CanonicalWorkspaceRoot,
    limits: PayloadLimits,
    redactor: &'a SecretRedactor,
    tracker: &'a TurnActivityTracker,
    message_id: String,
}

fn make_turn_sink(ctx: TurnSinkContext<'_>) -> TurnEventSink {
    let TurnSinkContext {
        caps,
        out_tx,
        session_id,
        cwd,
        limits,
        redactor,
        tracker,
        message_id,
    } = ctx;
    let chunk_tx = out_tx.clone();
    let acp_session_id = AcpSessionId::new(session_id.as_str());
    let sink_cwd = cwd.clone();
    let chunk_redactor = redactor.clone();
    let tracker = tracker.clone();
    let mut terminal_streamer = AgentTerminalStreamer::new(
        caps,
        session_id.clone(),
        cwd.clone(),
        limits.max_terminal_stream_bytes,
        redactor.clone(),
        out_tx.clone(),
    );
    Box::new(move |event: TurnEvent| {
        let mut attach_message_id = false;
        let update = match event {
            TurnEvent::TextDelta(text) => {
                attach_message_id = true;
                let safe_text = chunk_redactor.redact(&text);
                SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(
                    TextContent::new(safe_text),
                )))
            }
            TurnEvent::ThoughtDelta(thought) => {
                let safe_thought = chunk_redactor.redact(&thought);
                SessionUpdate::AgentThoughtChunk(ContentChunk::new(ContentBlock::Text(
                    TextContent::new(safe_thought),
                )))
            }
            TurnEvent::ToolCallStarted {
                call_id,
                title,
                kind,
                status,
                locations,
                diff,
            } => {
                let safe_title = chunk_redactor.redact(&title);
                tracker.record_tool_started(call_id.clone(), safe_title.clone(), status);
                let mut tc = ToolCall::new(call_id, safe_title)
                    .kind(map_tool_kind_to_acp(kind))
                    .status(map_tool_status_to_acp(status));
                let safe_locs = sanitize_tool_locations(&sink_cwd, locations);
                if !safe_locs.is_empty() {
                    tc = tc.locations(safe_locs);
                }
                if let Some(d) = diff
                    && let Some(content_item) =
                        sanitize_tool_diff(&sink_cwd, limits, &chunk_redactor, d)
                {
                    tc = tc.content(vec![content_item]);
                }
                SessionUpdate::ToolCall(tc)
            }
            TurnEvent::ToolCallUpdated {
                call_id,
                title,
                kind,
                status,
                output,
                locations,
                diff,
            } => {
                let safe_title = title.map(|t| chunk_redactor.redact(&t));
                let safe_output = output.map(|o| chunk_redactor.redact(&o));
                tracker.record_tool_updated(
                    &call_id,
                    safe_title.as_deref(),
                    status,
                    safe_output.as_deref(),
                );
                let mut fields = ToolCallUpdateFields::new();
                if let Some(t) = safe_title {
                    fields = fields.title(t);
                }
                if let Some(k) = kind {
                    fields = fields.kind(map_tool_kind_to_acp(k));
                }
                if let Some(s) = status {
                    fields = fields.status(map_tool_status_to_acp(s));
                }
                let safe_locs = sanitize_tool_locations(&sink_cwd, locations);
                if !safe_locs.is_empty() {
                    fields = fields.locations(safe_locs);
                }
                let mut content_items = Vec::new();
                if let Some(d) = diff
                    && let Some(content_item) =
                        sanitize_tool_diff(&sink_cwd, limits, &chunk_redactor, d)
                {
                    content_items.push(content_item);
                }
                if let Some(o) = safe_output
                    && !o.trim().is_empty()
                {
                    content_items.push(ToolCallContent::from(ContentBlock::Text(
                        TextContent::new(o),
                    )));
                }
                if !content_items.is_empty() {
                    fields = fields.content(content_items);
                }
                SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(call_id, fields))
            }
            TurnEvent::TerminalOutputDelta {
                call_id,
                terminal_id,
                chunk,
            } => {
                terminal_streamer.on_chunk(&call_id, &terminal_id, &chunk);
                return;
            }
            TurnEvent::TerminalExited {
                call_id,
                terminal_id,
                exit_code,
                truncated,
            } => {
                terminal_streamer.on_exit(&call_id, &terminal_id, exit_code, truncated);
                return;
            }
            TurnEvent::PlanUpdated(steps) => {
                let safe_steps: Vec<PlanStep> = steps
                    .into_iter()
                    .map(|mut s| {
                        s.content = chunk_redactor.redact(&s.content);
                        s
                    })
                    .collect();
                let entries: Vec<PlanEntry> = safe_steps
                    .iter()
                    .map(|s| {
                        PlanEntry::new(
                            s.content.clone(),
                            map_plan_priority_to_acp(s.priority),
                            map_task_status_to_acp_plan(s.status),
                        )
                    })
                    .collect();
                tracker.record_plan(safe_steps);
                SessionUpdate::Plan(Plan::new(entries))
            }
        };
        let notif = SessionNotification::new(acp_session_id.clone(), update);
        if let Ok(mut notif_val) = serde_json::to_value(&notif) {
            if attach_message_id
                && let Some(upd_obj) = notif_val.get_mut("update").and_then(Value::as_object_mut)
            {
                upd_obj.insert("messageId".to_owned(), Value::String(message_id.clone()));
            }
            let _ = chunk_tx.try_send(build_notification("session/update", notif_val));
        }
    })
}

fn format_active_model_banner(
    previous: Option<&AnnouncedSessionState>,
    runtime_id: &RuntimeId,
    model_id: &str,
    reasoning: Option<&str>,
    mode: Option<&str>,
    handoff_reconstructed: Option<bool>,
    verified_by_runtime: bool,
) -> String {
    let status = if verified_by_runtime {
        "confirmed by runtime"
    } else {
        "applied"
    };
    let reasoning_suffix = reasoning
        .filter(|r| !r.is_empty())
        .map(|r| format!(", reasoning: {r}"))
        .unwrap_or_default();
    let mode_suffix = mode
        .filter(|m| !m.is_empty())
        .map(|m| format!(", mode: {m}"))
        .unwrap_or_default();

    if let (Some(prev), Some(reconstructed)) = (previous, handoff_reconstructed)
        && &prev.runtime_id != runtime_id
    {
        let handoff_mode = if reconstructed {
            "reconstructed"
        } else {
            "incremental"
        };
        return format!(
            "[kat0-nex0] handoff: {}/{} → {runtime_id}/{model_id} ({handoff_mode}{reasoning_suffix}{mode_suffix}, {status})\n",
            prev.runtime_id, prev.model_id
        );
    }

    format!(
        "[kat0-nex0] active: {runtime_id} · {model_id} ({status}{reasoning_suffix}{mode_suffix})\n"
    )
}

async fn capture_and_record_workspace_drift(
    state: &Arc<ServerState>,
    session_id: &SessionId,
    turn_id: &TurnId,
    runtime_id: &RuntimeId,
    model_id: Option<&str>,
    cwd: &CanonicalWorkspaceRoot,
) -> Result<Option<WorkspaceSnapshot>, JsonRpcError> {
    // Never invoke `git` inside an untrusted repository (even hardened probes stay
    // disabled until the user explicitly authorizes the workspace root).
    let perm_mgr = state.permission_manager.read().await.clone();
    let is_trusted = match perm_mgr {
        Some(mgr) => matches!(
            mgr.effective_trust(session_id, cwd).await.ok().flatten(),
            Some(TrustScope::Session | TrustScope::Persistent)
        ),
        None => false,
    };
    if !is_trusted {
        return Ok(None);
    }

    let latest_snap =
        capture_workspace_snapshot(session_id.clone(), turn_id.clone(), cwd, now_epoch_ms()).await;
    let prev_snap = state
        .store
        .latest_workspace_snapshot(session_id.clone())
        .await
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;

    let drifted = prev_snap
        .as_ref()
        .is_some_and(|prev| prev.content_hash != latest_snap.content_hash);

    let effective_snap = if prev_snap.is_none() || drifted {
        state
            .store
            .record_workspace_snapshot(latest_snap)
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?
    } else {
        latest_snap
    };

    if drifted {
        let diff_summary = state.redactor.redact(&effective_snap.render_summary());
        state
            .store
            .append_event(NewSessionEvent {
                session_id: session_id.clone(),
                turn_id: turn_id.clone(),
                runtime_id: runtime_id.clone(),
                model_id: model_id.map(str::to_owned),
                kind: EventKind::WorkspaceDiff,
                criticality: Criticality::Critical,
                content: diff_summary,
                created_at_ms: now_epoch_ms(),
            })
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?;
    }

    let has_git_info = effective_snap.git_head.is_some()
        || !effective_snap.git_status_summary.trim().is_empty()
        || !effective_snap.diff_stat.trim().is_empty();
    Ok(has_git_info.then_some(effective_snap))
}

fn selected_compressor_label(config: &Nex0Config) -> &'static str {
    let comp = &config.context.compression;
    if !comp.enabled || comp.backend.eq_ignore_ascii_case("noop") {
        "noop"
    } else {
        "llmlingua-2-local"
    }
}

struct HandoffBuildRequest<'a> {
    session_id: &'a SessionId,
    runtime_id: &'a RuntimeId,
    prompt_text: &'a str,
    active_workspace: Option<&'a WorkspaceSnapshot>,
    force_reconstruct: bool,
    ignore_checkpoint: bool,
    compression_enabled: bool,
    exclude_event_id: Option<EventId>,
}

async fn build_handoff_if_needed(
    state: &Arc<ServerState>,
    out_tx: &mpsc::Sender<Value>,
    req: HandoffBuildRequest<'_>,
) -> Result<Option<(HandoffPackage, String)>, JsonRpcError> {
    let HandoffBuildRequest {
        session_id,
        runtime_id,
        prompt_text,
        active_workspace,
        force_reconstruct,
        ignore_checkpoint,
        compression_enabled,
        exclude_event_id,
    } = req;
    if !state.config.session.context_handoff && !force_reconstruct {
        return Ok(None);
    }

    let checkpoint = if force_reconstruct || ignore_checkpoint {
        None
    } else {
        state
            .store
            .get_checkpoint(session_id.clone(), runtime_id.clone())
            .await
            .map_err(|err| core_to_rpc(&err, &state.redactor))?
    };

    let min_confirmed = checkpoint
        .as_ref()
        .map(|c| c.last_confirmed_event_id.0)
        .unwrap_or(0);

    // Fetch full session event history so HandoffBuilder accurately attributes
    // checkpoint savings vs delta events without double counting.
    let mut all_events = state
        .store
        .list_events_after(session_id.clone(), None)
        .await
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;

    if let Some(excluded) = exclude_event_id {
        all_events.retain(|ev| ev.event_id != excluded);
    }

    let has_meaningful_delta = all_events.iter().any(|ev| {
        ev.event_id.0 > min_confirmed
            && !matches!(ev.kind, EventKind::Handoff | EventKind::PermissionDecision)
    });
    if !has_meaningful_delta {
        return Ok(None);
    }

    let negotiated_caps = *state.client_capabilities.read().await;
    let cmp_seq = state.next_compaction_seq.fetch_add(1, Ordering::Relaxed);
    let compaction_id = format!("cmp-{cmp_seq}");
    emit_compaction_in_progress(negotiated_caps, out_tx, session_id, &compaction_id).await;

    let tasks = state
        .store
        .list_tasks(session_id.clone())
        .await
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;

    let retrieved_events = if state.config.context.retrieval.enabled && min_confirmed > 0 {
        state
            .store
            .search_events(
                session_id.clone(),
                prompt_text.to_owned(),
                5,
                Some(EventId(min_confirmed)),
            )
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|ev| {
                ev.event_id.0 <= min_confirmed
                    && Some(ev.event_id) != exclude_event_id
                    && !matches!(ev.kind, EventKind::Handoff | EventKind::PermissionDecision)
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let delta_slice: Vec<SessionEvent> = all_events
        .iter()
        .filter(|ev| ev.event_id.0 > min_confirmed)
        .cloned()
        .collect();
    let protected_critical_count = delta_slice
        .iter()
        .filter(|ev| ev.criticality == Criticality::Critical)
        .count();
    let (tool_output_refs, spilled_payload_saved_tokens) =
        collect_payload_refs_from_events(&state.store, &delta_slice).await;
    let payload_ref_count = tool_output_refs.len();
    let delta_has_workspace_diff = delta_slice
        .iter()
        .any(|ev| ev.kind == EventKind::WorkspaceDiff);

    let mcp_progressive_saved_tokens = if state.config.mcp.enabled
        && state.config.mcp.tool_discovery == ToolDiscoveryMode::Progressive
    {
        match state.mcp_manager.read().await.as_ref() {
            Some(mgr) => mgr
                .discovered_tool_count()
                .saturating_sub(PROGRESSIVE_DISCOVERY_META_TOOL_COUNT)
                .saturating_mul(ESTIMATED_TOKENS_PER_MCP_SCHEMA),
            None => 0,
        }
    } else {
        0
    };

    let budget = TokenBudget::new(state.config.context.max_handoff_tokens)
        .map_err(|err| core_to_rpc(&err, &state.redactor))?;
    let deduplicate = state.config.context.deduplicate;
    let use_local_llmlingua = compression_enabled
        && !state
            .config
            .context
            .compression
            .backend
            .eq_ignore_ascii_case("noop");
    let backend_label = if use_local_llmlingua {
        "llmlingua-2-local".to_owned()
    } else {
        "noop".to_owned()
    };
    let injected_compressor = Arc::clone(&state.compressor);
    let session_id_owned = session_id.clone();
    let runtime_id_owned = runtime_id.clone();
    let workspace_owned = if delta_has_workspace_diff {
        None
    } else {
        active_workspace.cloned()
    };

    // Offload CPU-bound BPE token counting & local compression to Tokio's blocking pool.
    let pkg = tokio::task::spawn_blocking(move || {
        let builder = HandoffBuilder::new(budget, deduplicate);
        let input = HandoffInput {
            session_id: session_id_owned,
            target_runtime: runtime_id_owned,
            checkpoint: checkpoint.as_ref(),
            events: &all_events,
            tasks: &tasks,
            latest_workspace: workspace_owned.as_ref(),
            retrieved_events: &retrieved_events,
            tool_output_refs: &tool_output_refs,
            baseline_full_history_tokens: None,
            spilled_payload_saved_tokens,
            mcp_progressive_saved_tokens,
        };
        if use_local_llmlingua {
            builder.build(input, injected_compressor.as_ref())
        } else {
            builder.build(input, &NoopCompressor)
        }
    })
    .await
    .map_err(|err| JsonRpcError::new(ERR_INTERNAL, format!("handoff worker join error: {err}")))?;

    let redactor = state.redactor.snapshot();
    if pkg.used_fallback {
        emit_compaction_failed(
            negotiated_caps,
            out_tx,
            session_id,
            &compaction_id,
            "Local LLMLingua-2 compression degraded safely (fallback = uncompressed)",
            &redactor,
        )
        .await;
        emit_notice_if_supported(
            negotiated_caps,
            out_tx,
            session_id,
            "warning",
            "Context compression fallback",
            "Local LLMLingua-2 compression fell back to uncompressed handoff within token budget.",
            &redactor,
        )
        .await;
    } else {
        let summary = format!(
            "Handoff for '{}' ({}): estimated {} → {} tokens (protected critical events: {}, payload_ref: {})",
            runtime_id,
            if pkg.reconstructed {
                "reconstructed"
            } else {
                "incremental"
            },
            pkg.estimated_original_tokens,
            pkg.estimated_final_tokens,
            protected_critical_count,
            payload_ref_count,
        );
        emit_compaction_completed(
            negotiated_caps,
            out_tx,
            session_id,
            &compaction_id,
            &summary,
            &redactor,
        )
        .await;
    }

    Ok(Some((pkg, backend_label)))
}

async fn maybe_spill_large_output(
    store: &AsyncSqliteStore,
    redacted_text: String,
    max_bytes: usize,
) -> Result<String, JsonRpcError> {
    if redacted_text.len() <= max_bytes {
        return Ok(redacted_text);
    }
    let blob = PayloadBlob::from_bytes(redacted_text.as_bytes().to_vec(), now_epoch_ms());
    let hash = blob.blob_hash.clone();
    store
        .put_payload_blob(blob)
        .await
        .map_err(|err| JsonRpcError::new(ERR_INTERNAL, err.to_string()))?;
    let preview_cap = max_bytes.min(256);
    let preview = truncate_utf8(&redacted_text, preview_cap);
    Ok(format!("{preview}...\n[payload_ref:{}]", hash.as_str()))
}

async fn collect_payload_refs_from_events(
    store: &AsyncSqliteStore,
    events: &[SessionEvent],
) -> (Vec<ToolOutputRef>, usize) {
    const PREFIX: &str = "[payload_ref:";
    let mut refs = Vec::new();
    let mut saved_tokens = 0usize;
    for event in events {
        let mut rest = event.content.as_str();
        while let Some(pos) = rest.find(PREFIX) {
            let after = &rest[pos + PREFIX.len()..];
            let Some(end) = after.find(']') else {
                break;
            };
            let hex = &after[..end];
            if let Ok(hash) = ContentHash::from_hex(hex.to_owned())
                && let Ok(Some(blob)) = store.get_payload_blob(hash.clone()).await
            {
                let full_text = String::from_utf8_lossy(&blob.content_bytes);
                let preview = truncate_utf8(&full_text, MAX_PAYLOAD_REF_PREVIEW_BYTES).to_owned();
                let full_tokens = count_tokens(&full_text);
                let preview_tokens = count_tokens(&preview);
                saved_tokens =
                    saved_tokens.saturating_add(full_tokens.saturating_sub(preview_tokens));
                refs.push(ToolOutputRef {
                    blob_hash: hash,
                    byte_len: blob.content_bytes.len(),
                    preview,
                });
            }
            rest = &after[end + 1..];
        }
    }
    (refs, saved_tokens)
}

fn truncate_utf8(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    &input[..end]
}

fn extract_prompt_content(
    blocks: &[ContentBlock],
    cwd: &CanonicalWorkspaceRoot,
    redactor: &SecretRedactor,
) -> Result<(String, Vec<PromptImage>, Vec<PromptResource>), JsonRpcError> {
    let mut text_parts = Vec::new();
    let mut images = Vec::new();
    let mut resources = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text(text) => text_parts.push(text.text.as_str()),
            ContentBlock::Image(image) => {
                if images.len() >= MAX_PROMPT_IMAGES {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!("prompt exceeds maximum of {MAX_PROMPT_IMAGES} image blocks"),
                    ));
                }
                let validated = PromptImage::new(&image.data, &image.mime_type, image.uri.clone())
                    .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                images.push(validated);
            }
            ContentBlock::Resource(embedded) => {
                if resources.len() >= MAX_PROMPT_RESOURCES {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!(
                            "prompt exceeds maximum of {MAX_PROMPT_RESOURCES} embedded resource blocks"
                        ),
                    ));
                }
                match &embedded.resource {
                    EmbeddedResourceResource::TextResourceContents(text_res) => {
                        validate_resource_uri_inside_workspace(&text_res.uri, cwd)?;
                        let redacted_body = redactor.redact(&text_res.text);
                        let validated = PromptResource::embedded_text(
                            &text_res.uri,
                            text_res.mime_type.clone(),
                            redacted_body,
                        )
                        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                        resources.push(validated);
                    }
                    _ => {
                        return Err(JsonRpcError::new(
                            ERR_INVALID_PARAMS,
                            "binary blob embedded resources are not supported; attach text resources or validated raster images",
                        ));
                    }
                }
            }
            ContentBlock::ResourceLink(link) => {
                if resources.len() >= MAX_PROMPT_RESOURCES {
                    return Err(JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!(
                            "prompt exceeds maximum of {MAX_PROMPT_RESOURCES} embedded resource blocks"
                        ),
                    ));
                }
                validate_resource_uri_inside_workspace(&link.uri, cwd)?;
                let validated =
                    PromptResource::resource_link(&link.name, &link.uri, link.mime_type.clone())
                        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?;
                resources.push(validated);
            }
            _ => {}
        }
    }
    Ok((text_parts.join("\n"), images, resources))
}

fn validate_resource_uri_inside_workspace(
    uri: &str,
    cwd: &CanonicalWorkspaceRoot,
) -> Result<(), JsonRpcError> {
    let Some(path) = extract_file_uri_path(uri)
        .map_err(|err| JsonRpcError::new(ERR_INVALID_PARAMS, err.to_string()))?
    else {
        return Ok(());
    };

    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!("embedded resource URI '{uri}' contains forbidden '..' traversal"),
        ));
    }

    let resolved = if path.exists() {
        std::fs::canonicalize(&path).map_err(|err| {
            JsonRpcError::new(
                ERR_INVALID_PARAMS,
                format!("failed to canonicalize embedded resource '{uri}': {err}"),
            )
        })?
    } else if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) {
        if parent.exists() {
            std::fs::canonicalize(parent)
                .map_err(|err| {
                    JsonRpcError::new(
                        ERR_INVALID_PARAMS,
                        format!("failed to canonicalize parent for '{uri}': {err}"),
                    )
                })?
                .join(file_name)
        } else {
            path
        }
    } else {
        path
    };

    let resolved_str = resolved.to_str().ok_or_else(|| {
        JsonRpcError::new(
            ERR_INVALID_PARAMS,
            "embedded resource path is not valid UTF-8",
        )
    })?;
    if !cwd.strictly_contains_lexical(resolved_str) {
        return Err(JsonRpcError::new(
            ERR_INVALID_PARAMS,
            format!(
                "embedded resource '{uri}' resolves outside authorized workspace '{}'",
                cwd.as_str()
            ),
        ));
    }
    Ok(())
}

pub(crate) async fn process_client_forwarded_mcp_state(
    state: &Arc<ServerState>,
    session_id: &SessionId,
    forwarded_names: &[String],
) -> Option<Value> {
    if forwarded_names.is_empty() {
        return None;
    }

    let policy = state.config.mcp.client_forwarded;
    let caps = *state.client_capabilities.read().await;
    let redactor = state.redactor.snapshot();
    let safe_names = redactor.redact(&forwarded_names.join(", "));

    match policy {
        ClientForwardedMcpPolicy::Ignore => None,
        ClientForwardedMcpPolicy::Notify => {
            let title = "Client-forwarded MCP servers ignored";
            let description = format!(
                "Ignored client-forwarded MCP server(s): {safe_names}. Configure local MCP servers in ~/.config/kat0-nex0/kat0-nex0.toml under [mcp.servers.*] (or set mcp.client_forwarded = \"import-with-consent\")."
            );
            Some(build_ephemeral_notice(
                caps,
                session_id,
                "info",
                title,
                &description,
                &redactor,
            ))
        }
        ClientForwardedMcpPolicy::ImportWithConsent => {
            state
                .pending_forwarded_mcp_consent
                .lock()
                .await
                .insert(session_id.clone(), forwarded_names.to_vec());
            let title = "Client-forwarded MCP servers require explicit consent";
            let description = format!(
                "Staged client-forwarded MCP server(s) awaiting explicit consent before local import: {safe_names}. Client env/headers are never persisted or logged."
            );
            Some(build_ephemeral_notice(
                caps,
                session_id,
                "info",
                title,
                &description,
                &redactor,
            ))
        }
    }
}

pub(crate) fn canonicalize_cwd(path: &Path) -> Result<CanonicalWorkspaceRoot, JsonRpcError> {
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

pub(crate) fn random_session_nonce() -> Result<String, CoreError> {
    let mut bytes = [0_u8; 8];
    getrandom::fill(&mut bytes)
        .map_err(|err| CoreError::Runtime(format!("CSPRNG failed for session id: {err}")))?;
    let mut out = String::with_capacity(16);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    struct CountingCompressor {
        calls: Arc<AtomicUsize>,
    }

    impl PromptCompressor for CountingCompressor {
        fn compress(&self, text: &str, _budget: TokenBudget) -> Result<String, CoreError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(format!("[injected] {text}"))
        }
    }

    #[tokio::test]
    async fn acp_server_uses_injected_prompt_compressor_in_handoffs()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = AsyncSqliteStore::open_in_memory().await?;
        let registry = AgentRegistry::with_adapters(Vec::new(), 300, Some(Arc::new(store.clone())));
        let redactor = SharedRedactor::default();
        let tracer = WireTracer::new(false, 2048, redactor.clone())?;
        let calls = Arc::new(AtomicUsize::new(0));
        let server = AcpServer::new(
            Nex0Config::default(),
            store.clone(),
            registry,
            redactor,
            tracer,
        )
        .with_compressor(Arc::new(CountingCompressor {
            calls: Arc::clone(&calls),
        }));

        let sid = SessionId::new("sess-injected-comp")?;
        let rt = RuntimeId::new("codex")?;
        store.ensure_session(sid.clone(), None, 1_000).await?;
        store
            .append_event(NewSessionEvent {
                session_id: sid.clone(),
                turn_id: TurnId::new("t-1")?,
                runtime_id: rt.clone(),
                model_id: None,
                kind: EventKind::AssistantMessage,
                criticality: Criticality::Compressible,
                content: "Verbose narrative context ".repeat(40),
                created_at_ms: 1_001,
            })
            .await?;

        let (out_tx, _out_rx) = mpsc::channel::<Value>(16);
        let built = build_handoff_if_needed(
            &server.state,
            &out_tx,
            HandoffBuildRequest {
                session_id: &sid,
                runtime_id: &rt,
                prompt_text: "continue",
                active_workspace: None,
                force_reconstruct: true,
                ignore_checkpoint: true,
                compression_enabled: true,
                exclude_event_id: None,
            },
        )
        .await
        .map_err(|e| e.message)?
        .ok_or("expected handoff package")?;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(built.0.rendered.contains("[injected]"));
        Ok(())
    }
}
