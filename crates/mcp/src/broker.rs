// SPDX-License-Identifier: AGPL-3.0-only

//! Hardened local MCP broker (`McpBrokerService` + `LocalHttpBroker` on
//! `127.0.0.1:0` with constant-time per-session authentication + isolated
//! STDIO bridge).
//!
//! Enforces centralized policy evaluation, persisted `mcp_tool_grants`,
//! correlated `Ask` escalations to ACP `session/request_permission`, secret
//! redaction, output bounds, untrusted-data framing, and immediate central
//! revocation.

use std::borrow::Cow;
use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use constant_time_eq::constant_time_eq;
use kat0_nex0_core::config::{McpPermissions, PayloadLimits};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::mcp::{McpToolDescriptor, McpToolGrant, format_untrusted_mcp_output};
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, PermissionDecision};
use kat0_nex0_core::redaction::SecretRedactor;
use kat0_nex0_core::runtime::BoxFuture;
use kat0_nex0_store::AsyncSqliteStore;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    Implementation, JsonObject, ListToolsResult, PaginatedRequestParams, ServerCapabilities,
    ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer, ServiceExt};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use crate::client::ToolRegistry;
use crate::{
    BrokerBindTarget, McpPolicyEvaluator, PROGRESSIVE_CALL_TOOL, PROGRESSIVE_DESCRIBE_TOOL,
    PROGRESSIVE_SEARCH_TOOL,
};

/// Environment variable name used solely for passing the ephemeral per-session
/// local broker authentication token (NEVER an upstream MCPHub credential).
pub const BROKER_SESSION_TOKEN_ENV: &str = "KAT0_NEX0_MCP_SESSION_TOKEN";

/// Tool discovery exposure mode advertised by [`McpBrokerService`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpDiscoveryMode {
    /// Expose `nex0_search_tools`, `nex0_describe_tool`, and `nex0_call_tool`
    /// to keep model tool catalogs compact.
    Progressive,
    /// Expose all discovered local MCP tools directly while still enforcing
    /// policy, approvals, redaction, and auditing on every call.
    Direct,
}

impl McpDiscoveryMode {
    /// Parses a `kat0-nex0.toml` `mcp.tool_discovery` string.
    #[must_use]
    pub fn from_config_str(value: &str) -> Self {
        if value.eq_ignore_ascii_case("direct") {
            Self::Direct
        } else {
            Self::Progressive
        }
    }
}

/// Request sent to the frontend ACP client (`session/request_permission`) when
/// an MCP tool invocation evaluates to [`PermissionDecision::Ask`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpApprovalRequest {
    /// Logical server name owning the tool.
    pub server_name: String,
    /// Exposed tool name requested.
    pub tool_name: String,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Redacted preview of JSON arguments for user review.
    pub redacted_arguments: String,
    /// Canonical workspace root, if bound.
    pub workspace_root: Option<CanonicalWorkspaceRoot>,
}

/// User decision returned from an ACP `session/request_permission` prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpApprovalOutcome {
    /// Approve this single invocation only.
    AllowOnce,
    /// Approve and persist a workspace-scoped `Allow` grant in `mcp_tool_grants`.
    AllowPersistent,
    /// Reject this invocation (also returned when cancelled or timed out).
    Deny,
}

/// Callback boundary allowing [`McpBrokerService`] to escalate `Ask` decisions
/// to Zed via ACP `session/request_permission` without coupling `crates/mcp`
/// directly to `crates/acp`.
pub trait McpPermissionPrompter: Send + Sync {
    /// Suspends the MCP tool call and requests user approval.
    fn request_approval(
        &self,
        request: McpApprovalRequest,
    ) -> BoxFuture<'_, Result<McpApprovalOutcome, CoreError>>;
}

/// Safe fail-closed default prompter used when no interactive ACP client is attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct DenyOnAskPrompter;

impl McpPermissionPrompter for DenyOnAskPrompter {
    fn request_approval(
        &self,
        _request: McpApprovalRequest,
    ) -> BoxFuture<'_, Result<McpApprovalOutcome, CoreError>> {
        Box::pin(async { Ok(McpApprovalOutcome::Deny) })
    }
}

/// Audit/event sink recording authorized MCP tool calls and redacted results
/// into `Event Store` (strictly delimited as untrusted data).
pub trait ToolEventRecorder: Send + Sync {
    /// Records an authorized MCP tool invocation and its redacted result payload.
    fn record_tool_exchange(
        &self,
        server_name: String,
        tool_name: String,
        redacted_args: String,
        framed_output: String,
        is_error: bool,
    ) -> BoxFuture<'_, ()>;
}

/// No-op recorder used in standalone/headless contexts without an active session.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopToolEventRecorder;

impl ToolEventRecorder for NoopToolEventRecorder {
    fn record_tool_exchange(
        &self,
        _server_name: String,
        _tool_name: String,
        _redacted_args: String,
        _framed_output: String,
        _is_error: bool,
    ) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}

/// Shared configuration for [`McpBrokerService`].
#[derive(Debug, Clone)]
pub struct McpBrokerServiceConfig {
    /// Progressive vs direct tool advertisement.
    pub discovery_mode: McpDiscoveryMode,
    /// Workspace MCP permission defaults.
    pub permissions: McpPermissions,
    /// Bounded output payload limits.
    pub limits: PayloadLimits,
}

/// Generates a 256-bit cryptographically random hex token for per-session
/// authentication of the local loopback broker.
pub fn generate_ephemeral_session_token() -> Result<SecretString, CoreError> {
    let mut bytes = [0_u8; 32];
    getrandom::fill(&mut bytes).map_err(|err| {
        CoreError::Credential(format!(
            "failed to generate cryptographic session token: {err}"
        ))
    })?;
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(SecretString::from(hex))
}

/// `rmcp::ServerHandler` mediating all local MCP tool discovery and execution
/// through policy evaluation, persisted `mcp_tool_grants`, `Ask` approval
/// escalation, redaction, and central revocation.
#[derive(Clone)]
pub struct McpBrokerService {
    registry: ToolRegistry,
    config: McpBrokerServiceConfig,
    redactor: Arc<RwLock<SecretRedactor>>,
    store: Option<AsyncSqliteStore>,
    workspace_root: Arc<RwLock<Option<CanonicalWorkspaceRoot>>>,
    prompter: Arc<dyn McpPermissionPrompter>,
    recorder: Arc<dyn ToolEventRecorder>,
    revoked: Arc<AtomicBool>,
    revocation_epoch: Arc<AtomicU64>,
}

impl fmt::Debug for McpBrokerService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpBrokerService")
            .field("registry", &self.registry)
            .field("discovery_mode", &self.config.discovery_mode)
            .field("revoked", &self.revoked.load(Ordering::Acquire))
            .finish()
    }
}

impl McpBrokerService {
    /// Creates a new [`McpBrokerService`] over `registry`.
    #[must_use]
    pub fn new(
        registry: ToolRegistry,
        config: McpBrokerServiceConfig,
        redactor: SecretRedactor,
        store: Option<AsyncSqliteStore>,
        workspace_root: Option<CanonicalWorkspaceRoot>,
        prompter: Arc<dyn McpPermissionPrompter>,
        recorder: Arc<dyn ToolEventRecorder>,
    ) -> Self {
        Self {
            registry,
            config,
            redactor: Arc::new(RwLock::new(redactor)),
            store,
            workspace_root: Arc::new(RwLock::new(workspace_root)),
            prompter,
            recorder,
            revoked: Arc::new(AtomicBool::new(false)),
            revocation_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Updates the active canonical workspace root used for `mcp_tool_grants` lookups.
    pub async fn set_workspace_root(&self, root: Option<CanonicalWorkspaceRoot>) {
        let mut guard = self.workspace_root.write().await;
        *guard = root;
    }

    /// Immediately revokes this broker service instance so all subsequent tool
    /// calls are denied until explicitly re-enabled or restarted.
    pub fn revoke_all_active(&self) {
        self.revoked.store(true, Ordering::Release);
        self.revocation_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Returns the underlying [`ToolRegistry`].
    #[must_use]
    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    async fn evaluate_effective_decision(
        &self,
        descriptor: &McpToolDescriptor,
    ) -> Result<PermissionDecision, CoreError> {
        let mut evaluator = McpPolicyEvaluator::new(self.config.permissions.clone());

        if let Some(store) = &self.store
            && let Some(ws) = self.workspace_root.read().await.clone()
        {
            if let Some(grant) = store
                .get_mcp_tool_grant(ws.clone(), descriptor.name.clone())
                .await?
            {
                evaluator.set_tool_policy(descriptor.name.clone(), grant.decision);
            } else {
                let qualified = format!("{}/{}", descriptor.server_name, descriptor.upstream_name);
                if let Some(grant) = store.get_mcp_tool_grant(ws, qualified).await? {
                    evaluator.set_tool_policy(descriptor.name.clone(), grant.decision);
                }
            }
        }

        Ok(evaluator.evaluate_call(
            &descriptor.name,
            descriptor.sensitive,
            descriptor.external_resource,
            PermissionDecision::Allow,
        ))
    }

    async fn execute_target_tool(
        &self,
        target_name: &str,
        arguments: Option<Map<String, Value>>,
    ) -> Result<CallToolResponse, ErrorData> {
        if self.revoked.load(Ordering::Acquire) {
            return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                ContentBlock::text(
                    "MCP access has been centrally revoked for this session; tool call denied.",
                ),
            ])));
        }

        let Some(descriptor) = self.registry.describe(target_name).await else {
            return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                ContentBlock::text(format!(
                    "unknown local MCP tool '{target_name}'; call {PROGRESSIVE_SEARCH_TOOL} to inspect available tools"
                )),
            ])));
        };

        let decision = match self.evaluate_effective_decision(&descriptor).await {
            Ok(d) => d,
            Err(err) => {
                let msg = self
                    .redact_str(&format!("policy evaluation error: {err}"))
                    .await;
                return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                    ContentBlock::text(msg),
                ])));
            }
        };

        let raw_args_json = serde_json::to_string(&arguments.clone().unwrap_or_default())
            .unwrap_or_else(|_| "{}".to_owned());
        let redacted_args = self.redact_str(&raw_args_json).await;

        match decision {
            PermissionDecision::Deny => {
                return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                    ContentBlock::text(format!(
                        "policy denied MCP tool '{}' (server '{}')",
                        descriptor.name, descriptor.server_name
                    )),
                ])));
            }
            PermissionDecision::Ask => {
                let workspace_root = self.workspace_root.read().await.clone();
                let outcome = match self
                    .prompter
                    .request_approval(McpApprovalRequest {
                        server_name: descriptor.server_name.clone(),
                        tool_name: descriptor.name.clone(),
                        description: descriptor.description.clone(),
                        redacted_arguments: truncate_utf8(&redacted_args, 512).to_owned(),
                        workspace_root: workspace_root.clone(),
                    })
                    .await
                {
                    Ok(o) => o,
                    Err(err) => {
                        let msg = self
                            .redact_str(&format!("approval escalation failed: {err}"))
                            .await;
                        return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                            ContentBlock::text(msg),
                        ])));
                    }
                };

                match outcome {
                    McpApprovalOutcome::Deny => {
                        return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                            ContentBlock::text(format!(
                                "user denied MCP tool '{}' (server '{}')",
                                descriptor.name, descriptor.server_name
                            )),
                        ])));
                    }
                    McpApprovalOutcome::AllowOnce => {}
                    McpApprovalOutcome::AllowPersistent => {
                        if let (Some(store), Some(ws)) = (&self.store, workspace_root) {
                            let _ = store
                                .set_mcp_tool_grant(McpToolGrant {
                                    workspace_root: ws,
                                    tool_name: descriptor.name.clone(),
                                    decision: PermissionDecision::Allow,
                                    updated_at_ms: now_epoch_ms(),
                                })
                                .await;
                        }
                    }
                }
            }
            PermissionDecision::Allow => {}
        }

        // Re-check revocation after awaiting user approval.
        if self.revoked.load(Ordering::Acquire) {
            return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                ContentBlock::text("MCP access was revoked before execution; tool call cancelled."),
            ])));
        }

        let invocation = match self.registry.invoke(&descriptor, arguments).await {
            Ok(res) => res,
            Err(err) => {
                let redacted = self.redact_str(&err.to_string()).await;
                return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                    ContentBlock::text(redacted),
                ])));
            }
        };

        let raw_payload = if invocation.text.is_empty() {
            invocation
                .structured
                .as_ref()
                .and_then(|v| serde_json::to_string(v).ok())
                .unwrap_or_default()
        } else {
            invocation.text
        };

        let redacted_payload = self.redact_str(&raw_payload).await;
        let bounded_payload = if redacted_payload.len() > self.config.limits.max_tool_output_bytes {
            let truncated =
                truncate_utf8(&redacted_payload, self.config.limits.max_tool_output_bytes);
            format!(
                "{truncated}\n[truncated to {} bytes by kat0-nex0 payload limits]",
                self.config.limits.max_tool_output_bytes
            )
        } else {
            redacted_payload
        };

        let framed = format_untrusted_mcp_output(
            &descriptor.server_name,
            &descriptor.name,
            &bounded_payload,
        );

        self.recorder
            .record_tool_exchange(
                descriptor.server_name.clone(),
                descriptor.name.clone(),
                redacted_args,
                framed.clone(),
                invocation.is_error,
            )
            .await;

        let result = if invocation.is_error {
            CallToolResult::error(vec![ContentBlock::text(framed)])
        } else {
            CallToolResult::success(vec![ContentBlock::text(framed)])
        };
        Ok(CallToolResponse::Complete(result))
    }

    async fn redact_str(&self, text: &str) -> String {
        let guard = self.redactor.read().await;
        guard.redact(text)
    }

    async fn handle_progressive_search(
        &self,
        arguments: Option<Map<String, Value>>,
    ) -> Result<CallToolResponse, ErrorData> {
        let query = arguments
            .as_ref()
            .and_then(|m| m.get("query"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let limit = arguments
            .as_ref()
            .and_then(|m| m.get("limit"))
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(20)
            .clamp(1, 100);

        let matches = self.registry.search(query, limit).await;
        let summary: Vec<Value> = matches
            .into_iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "server": t.server_name,
                    "description": t.description.unwrap_or_default(),
                    "sensitive": t.sensitive,
                    "external_resource": t.external_resource,
                })
            })
            .collect();
        let body = serde_json::to_string_pretty(&json!({ "tools": summary }))
            .unwrap_or_else(|_| "{\"tools\":[]}".to_owned());
        Ok(CallToolResponse::Complete(CallToolResult::success(vec![
            ContentBlock::text(body),
        ])))
    }

    async fn handle_progressive_describe(
        &self,
        arguments: Option<Map<String, Value>>,
    ) -> Result<CallToolResponse, ErrorData> {
        let Some(name) = arguments
            .as_ref()
            .and_then(|m| m.get("name"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(ErrorData::invalid_params(
                "missing required string parameter 'name'",
                None,
            ));
        };

        let Some(tool) = self.registry.describe(name).await else {
            return Ok(CallToolResponse::Complete(CallToolResult::error(vec![
                ContentBlock::text(format!("unknown local MCP tool '{name}'")),
            ])));
        };
        let body = serde_json::to_string_pretty(&json!({
            "name": tool.name,
            "server": tool.server_name,
            "description": tool.description,
            "input_schema": tool.input_schema,
            "sensitive": tool.sensitive,
            "external_resource": tool.external_resource,
        }))
        .unwrap_or_else(|_| "{}".to_owned());
        Ok(CallToolResponse::Complete(CallToolResult::success(vec![
            ContentBlock::text(body),
        ])))
    }

    async fn handle_progressive_call(
        &self,
        arguments: Option<Map<String, Value>>,
    ) -> Result<CallToolResponse, ErrorData> {
        let Some(args_map) = arguments else {
            return Err(ErrorData::invalid_params(
                "missing arguments object with 'name'",
                None,
            ));
        };
        let Some(target_name) = args_map
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(ErrorData::invalid_params(
                "missing required string parameter 'name'",
                None,
            ));
        };
        let inner_args = match args_map.get("arguments") {
            Some(Value::Object(obj)) => Some(obj.clone()),
            Some(Value::Null) | None => None,
            Some(_) => {
                return Err(ErrorData::invalid_params(
                    "'arguments' must be a JSON object when provided",
                    None,
                ));
            }
        };
        self.execute_target_tool(target_name, inner_args).await
    }
}

impl ServerHandler for McpBrokerService {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "kat0-nex0-local-mcp-broker",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(
                "kat0-nex0 local MCP broker mediating strictly local MCP tools with centralized policy and auditing.",
            )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let tools = match self.config.discovery_mode {
            McpDiscoveryMode::Progressive => build_progressive_tools(),
            McpDiscoveryMode::Direct => self
                .registry
                .list_all()
                .await
                .into_iter()
                .map(descriptor_to_rmcp_tool)
                .collect(),
        };
        Ok(ListToolsResult::with_all_items(tools))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = request.name.as_ref();
        match self.config.discovery_mode {
            McpDiscoveryMode::Progressive => match name {
                PROGRESSIVE_SEARCH_TOOL => self.handle_progressive_search(request.arguments).await,
                PROGRESSIVE_DESCRIBE_TOOL => {
                    self.handle_progressive_describe(request.arguments).await
                }
                PROGRESSIVE_CALL_TOOL => self.handle_progressive_call(request.arguments).await,
                other => Err(ErrorData::invalid_params(
                    format!(
                        "progressive discovery mode only exposes {PROGRESSIVE_SEARCH_TOOL}, {PROGRESSIVE_DESCRIBE_TOOL}, and {PROGRESSIVE_CALL_TOOL} (got '{other}')"
                    ),
                    None,
                )),
            },
            McpDiscoveryMode::Direct => self.execute_target_tool(name, request.arguments).await,
        }
    }
}

#[derive(Clone)]
struct AuthState {
    expected_token: Option<SecretString>,
    revoked: Arc<AtomicBool>,
}

/// Hardened local Streamable HTTP MCP broker bound strictly to a loopback
/// ephemeral socket (`127.0.0.1:0` or `::1:0`) with constant-time per-session
/// Bearer authentication and graceful shutdown.
pub struct LocalHttpBroker {
    bound_addr: SocketAddr,
    endpoint_url: String,
    session_token: Option<SecretString>,
    revoked: Arc<AtomicBool>,
    cancellation: CancellationToken,
    server_task: Option<tokio::task::JoinHandle<()>>,
    service: McpBrokerService,
}

impl fmt::Debug for LocalHttpBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalHttpBroker")
            .field("bound_addr", &self.bound_addr)
            .field("endpoint_url", &self.endpoint_url)
            .field(
                "session_token",
                &self.session_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("revoked", &self.revoked.load(Ordering::Acquire))
            .finish()
    }
}

impl LocalHttpBroker {
    /// Spawns a hardened local Streamable HTTP broker bound to `bind_target`.
    ///
    /// Rejects non-loopback bindings and STDIO targets.
    pub async fn start(
        bind_target: BrokerBindTarget,
        require_session_auth: bool,
        service: McpBrokerService,
    ) -> Result<Self, CoreError> {
        let addr = match bind_target {
            BrokerBindTarget::LoopbackHttp(addr) => {
                if !addr.ip().is_loopback() {
                    return Err(CoreError::PermissionDenied(format!(
                        "MCP broker refuses non-loopback address {addr}"
                    )));
                }
                addr
            }
            BrokerBindTarget::StdioIsolated => {
                return Err(CoreError::InvalidConfig(
                    "LocalHttpBroker requires BrokerBindTarget::LoopbackHttp".to_owned(),
                ));
            }
        };

        let session_token = if require_session_auth {
            Some(generate_ephemeral_session_token()?)
        } else {
            None
        };

        let listener = TcpListener::bind(addr).await.map_err(|err| {
            CoreError::Runtime(format!("failed to bind local MCP broker on {addr}: {err}"))
        })?;
        let bound_addr = listener.local_addr().map_err(|err| {
            CoreError::Runtime(format!("failed to read local MCP broker address: {err}"))
        })?;
        if !bound_addr.ip().is_loopback() {
            return Err(CoreError::PermissionDenied(format!(
                "bound MCP broker address {bound_addr} is not loopback"
            )));
        }

        let cancellation = CancellationToken::new();
        let revoked = Arc::new(AtomicBool::new(false));
        let auth_state = AuthState {
            expected_token: session_token.clone(),
            revoked: Arc::clone(&revoked),
        };

        let svc_clone = service.clone();
        let http_cfg = StreamableHttpServerConfig::default()
            .with_cancellation_token(cancellation.child_token());
        let mcp_service = StreamableHttpService::new(
            move || Ok(svc_clone.clone()),
            Arc::new(LocalSessionManager::default()),
            http_cfg,
        );

        let router =
            Router::new()
                .nest_service("/mcp", mcp_service)
                .layer(middleware::from_fn_with_state(
                    auth_state,
                    require_local_auth,
                ));

        let shutdown_ct = cancellation.clone();
        let server_task = tokio::spawn(async move {
            let serve_res = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    shutdown_ct.cancelled().await;
                })
                .await;
            if let Err(err) = serve_res {
                tracing::warn!("local MCP HTTP broker stopped with error: {err}");
            }
        });

        let endpoint_url = match bound_addr {
            SocketAddr::V4(v4) => format!("http://{}/mcp", v4),
            SocketAddr::V6(v6) => format!("http://{}/mcp", v6),
        };

        Ok(Self {
            bound_addr,
            endpoint_url,
            session_token,
            revoked,
            cancellation,
            server_task: Some(server_task),
            service,
        })
    }

    /// Returns the strictly loopback endpoint URL (`http://127.0.0.1:<port>/mcp`).
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Returns the bound loopback socket address.
    #[must_use]
    pub const fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    /// Returns the ephemeral per-session bearer token (when `require_session_auth` is enabled).
    #[must_use]
    pub fn session_token(&self) -> Option<&SecretString> {
        self.session_token.as_ref()
    }

    /// Returns the underlying [`McpBrokerService`].
    #[must_use]
    pub fn service(&self) -> &McpBrokerService {
        &self.service
    }

    /// Immediately revokes both HTTP session authentication and active broker tool execution.
    pub fn revoke(&self) {
        self.revoked.store(true, Ordering::Release);
        self.service.revoke_all_active();
    }

    /// Gracefully shuts down the loopback HTTP listener.
    pub async fn shutdown(&mut self) {
        self.cancellation.cancel();
        if let Some(handle) = self.server_task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for LocalHttpBroker {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

async fn require_local_auth(
    State(auth): State<AuthState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if auth.revoked.load(Ordering::Acquire) {
        return (
            StatusCode::UNAUTHORIZED,
            "kat0-nex0 local MCP broker session revoked",
        )
            .into_response();
    }

    if let Some(expected) = &auth.expected_token {
        let Some(raw_header) = req.headers().get(header::AUTHORIZATION) else {
            return (StatusCode::UNAUTHORIZED, "missing Authorization header").into_response();
        };
        if !matches_bearer_constant_time(raw_header, expected) {
            return (StatusCode::UNAUTHORIZED, "invalid local session token").into_response();
        }
    }

    next.run(req).await
}

fn matches_bearer_constant_time(header_val: &HeaderValue, expected: &SecretString) -> bool {
    let Ok(text) = header_val.to_str() else {
        return false;
    };
    let Some(provided) = text.strip_prefix("Bearer ") else {
        return false;
    };
    constant_time_eq(provided.as_bytes(), expected.expose_secret().as_bytes())
}

/// Serves [`McpBrokerService`] over process STDIO for runtimes requiring an
/// isolated STDIO MCP bridge (invoked via `kat0-nex0 mcp-bridge`).
pub async fn serve_stdio_bridge(service: McpBrokerService) -> Result<(), CoreError> {
    let running = service
        .serve(rmcp::transport::io::stdio())
        .await
        .map_err(|err| CoreError::Runtime(format!("failed to start MCP STDIO bridge: {err}")))?;
    let _ = running
        .waiting()
        .await
        .map_err(|err| CoreError::Runtime(format!("MCP STDIO bridge ended with error: {err}")))?;
    Ok(())
}

fn build_progressive_tools() -> Vec<Tool> {
    vec![
        Tool::new(
            Cow::Borrowed(PROGRESSIVE_SEARCH_TOOL),
            Cow::Borrowed(
                "Search available local MCP tools by keyword across configured local servers.",
            ),
            Arc::new(json_object(json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Case-insensitive keyword filter (empty lists all)" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }))),
        ),
        Tool::new(
            Cow::Borrowed(PROGRESSIVE_DESCRIBE_TOOL),
            Cow::Borrowed(
                "Inspect the full JSON input schema and safety metadata of a discovered local MCP tool.",
            ),
            Arc::new(json_object(json!({
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Tool name returned by nex0_search_tools" }
                }
            }))),
        ),
        Tool::new(
            Cow::Borrowed(PROGRESSIVE_CALL_TOOL),
            Cow::Borrowed(
                "Invoke an authorized local MCP tool subject to kat0-nex0 centralized policy and approval rules.",
            ),
            Arc::new(json_object(json!({
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Tool name returned by nex0_search_tools" },
                    "arguments": { "type": "object", "description": "Tool input arguments matching its schema" }
                }
            }))),
        ),
    ]
}

fn descriptor_to_rmcp_tool(desc: McpToolDescriptor) -> Tool {
    let schema = match desc.input_schema {
        Value::Object(obj) => obj,
        _ => json_object(json!({ "type": "object" })),
    };
    Tool::new(
        Cow::Owned(desc.name),
        Cow::Owned(desc.description.unwrap_or_default()),
        Arc::new(schema),
    )
}

fn json_object(value: Value) -> JsonObject {
    match value {
        Value::Object(map) => map,
        _ => JsonObject::new(),
    }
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

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}
