// SPDX-License-Identifier: AGPL-3.0-only

//! Centralized Workspace Permission Manager (`proxy-approver`) for `kat0-nex0-acp`.
//!
//! Enforces explicit per-workspace trust (`Session` / `Persistent` / `Denied`)
//! with zero parent or sibling inheritance, lazy first-operation trust via ACP
//! `session/request_permission`, `cap-std` filesystem containment, hot
//! revocation, and isolated `permission_audit` logging that can never be
//! mutated by agent responses, MCP tool outputs, or compressed prompt text.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent_client_protocol::v1::schema::{
    PermissionOption, PermissionOptionId, PermissionOptionKind, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, SessionId as AcpSessionId, ToolCallId,
    ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use kat0_nex0_core::capabilities::NegotiatedClientCapabilities;
use kat0_nex0_core::config::{FsBackend, PayloadLimits, PermissionsConfig, WorkspaceConfig};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::{
    CanonicalWorkspaceRoot, NativeSandboxPolicy, OperationKind, PermissionAuditRecord,
    PermissionDecision, TrustScope, WorkspacePolicyEvaluator, targets_git_metadata,
};
use kat0_nex0_core::redaction::SecretRedactor;
use kat0_nex0_core::runtime::{BoxFuture, MediatedCommandOutput, RuntimeHostMediator};
use kat0_nex0_core::session::{RuntimeId, SessionId};
use kat0_nex0_core::traits::ClientFsDelegate;
use kat0_nex0_core::unicode::{
    UnicodeAuditReport, audit_segments_for_confusables, audit_text_for_confusables,
};
use kat0_nex0_runtimes::{DEFAULT_COMMAND_TIMEOUT, WorkspaceSandbox};
use kat0_nex0_store::AsyncSqliteStore;
use serde_json::Value;
use tokio::sync::{RwLock, mpsc};

use crate::elicitation::ElicitationBroker;
use crate::mcp_bridge::OutboundClientRpc;
use crate::terminal_stream::run_sandbox_command_with_live_terminal;

const PERMISSION_PROMPT_TIMEOUT: Duration = Duration::from_secs(120);

/// Centralized bidirectional Workspace Permission Manager mediating runtime
/// approval callbacks, `cap-std` filesystem containment, and sandboxed commands.
pub struct WorkspacePermissionManager {
    evaluator: WorkspacePolicyEvaluator,
    permissions_cfg: PermissionsConfig,
    workspace_cfg: WorkspaceConfig,
    limits: PayloadLimits,
    store: AsyncSqliteStore,
    redactor: Arc<RwLock<SecretRedactor>>,
    rpc: Arc<OutboundClientRpc>,
    out_tx: mpsc::Sender<Value>,
    client_capabilities: Arc<RwLock<NegotiatedClientCapabilities>>,
    client_fs: Option<Arc<dyn ClientFsDelegate>>,
    elicitation_broker: Arc<ElicitationBroker>,
    session_trusts: RwLock<HashMap<(SessionId, CanonicalWorkspaceRoot), TrustScope>>,
    prompt_seq: AtomicU64,
}

impl std::fmt::Debug for WorkspacePermissionManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkspacePermissionManager")
            .field("profile", &self.permissions_cfg.profile)
            .field("persist_trust", &self.workspace_cfg.persist_trust)
            .finish()
    }
}

impl WorkspacePermissionManager {
    /// Creates a new [`WorkspacePermissionManager`] backed by `store` and `rpc`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub(crate) fn new(
        permissions_cfg: PermissionsConfig,
        workspace_cfg: WorkspaceConfig,
        limits: PayloadLimits,
        store: AsyncSqliteStore,
        redactor: Arc<RwLock<SecretRedactor>>,
        rpc: Arc<OutboundClientRpc>,
        out_tx: mpsc::Sender<Value>,
        client_capabilities: Arc<RwLock<NegotiatedClientCapabilities>>,
        client_fs: Option<Arc<dyn ClientFsDelegate>>,
        elicitation_broker: Arc<ElicitationBroker>,
    ) -> Self {
        Self {
            evaluator: WorkspacePolicyEvaluator::new(permissions_cfg.clone()),
            permissions_cfg,
            workspace_cfg,
            limits,
            store,
            redactor,
            rpc,
            out_tx,
            client_capabilities,
            client_fs,
            elicitation_broker,
            session_trusts: RwLock::new(HashMap::new()),
            prompt_seq: AtomicU64::new(1),
        }
    }

    /// Resolves effective trust strictly for the exact `(session_id, root)` pair
    /// without ever inheriting trust from parent or sibling directories.
    pub async fn effective_trust(
        &self,
        session_id: &SessionId,
        root: &CanonicalWorkspaceRoot,
    ) -> Result<Option<TrustScope>, CoreError> {
        // Check exact session-scoped trust first (expires when the session closes).
        if let Some(scope) = self
            .session_trusts
            .read()
            .await
            .get(&(session_id.clone(), root.clone()))
            .copied()
        {
            return Ok(Some(scope));
        }

        // Check exact persisted project trust in SQLite (re-read live so CLI revocations apply immediately).
        if self.workspace_cfg.persist_trust
            && let Some(record) = self.store.get_workspace_trust(root.clone()).await?
        {
            return Ok(Some(record.scope));
        }

        Ok(None)
    }

    /// Translates the active workspace policy into a [`NativeSandboxPolicy`]
    /// delivered to external runtime adapters.
    pub async fn native_sandbox_policy(
        &self,
        session_id: &SessionId,
        root: &CanonicalWorkspaceRoot,
    ) -> NativeSandboxPolicy {
        let trusted = matches!(
            self.effective_trust(session_id, root).await.ok().flatten(),
            Some(TrustScope::Session | TrustScope::Persistent)
        );
        NativeSandboxPolicy::from_config(&self.permissions_cfg, trusted)
    }

    /// Clears ephemeral session-scoped trust entries for a closed session without
    /// altering persisted workspace trusts or other active sessions.
    pub(crate) async fn clear_session_trust(&self, session_id: &SessionId) {
        let mut guard = self.session_trusts.write().await;
        guard.retain(|(sid, _), _| sid != session_id);
    }

    /// Hot-revokes both in-memory session trust and persisted SQLite trust for `root`.
    pub async fn revoke_workspace_hot(
        &self,
        root: &CanonicalWorkspaceRoot,
    ) -> Result<bool, CoreError> {
        let mut removed_any = false;
        {
            let mut guard = self.session_trusts.write().await;
            let before = guard.len();
            guard.retain(|(_, ws), _| ws != root);
            if guard.len() < before {
                removed_any = true;
            }
        }
        let persisted_removed = self
            .store
            .revoke_workspace_trust(root.clone(), now_epoch_ms())
            .await?;
        if persisted_removed {
            removed_any = true;
        }
        let _ = self
            .store
            .record_permission_audit(PermissionAuditRecord {
                audit_id: None,
                workspace_root: root.clone(),
                action: "workspace_hot_revoke".to_owned(),
                scope: "revoked".to_owned(),
                recorded_at_ms: now_epoch_ms(),
            })
            .await;
        Ok(removed_any)
    }

    /// Performs lazy initial workspace trust prompting via ACP
    /// `session/request_permission` when no trust decision exists for `root`.
    async fn prompt_lazy_workspace_trust(
        &self,
        session_id: &SessionId,
        root: &CanonicalWorkspaceRoot,
        runtime_id: &RuntimeId,
    ) -> Result<Option<TrustScope>, CoreError> {
        if let Some(existing) = self.effective_trust(session_id, root).await? {
            return Ok(Some(existing));
        }

        let root_unicode = audit_text_for_confusables(root.as_str());
        if root_unicode.is_denied() {
            let _ = self
                .store
                .record_permission_audit(PermissionAuditRecord {
                    audit_id: None,
                    workspace_root: root.clone(),
                    action: format!(
                        "{}:unicode_confusable_denied:workspace_root",
                        runtime_id.as_str()
                    ),
                    scope: PermissionDecision::Deny.as_str().to_owned(),
                    recorded_at_ms: now_epoch_ms(),
                })
                .await;
            return Ok(Some(TrustScope::Denied));
        }

        let seq = self.prompt_seq.fetch_add(1, Ordering::Relaxed);
        let trust_title = match root_unicode.format_banner() {
            Some(banner) => format!("Trust workspace '{}' [WARNING: {banner}]", root.as_str()),
            None => format!("Trust workspace '{}'", root.as_str()),
        };
        let fields = ToolCallUpdateFields::new()
            .title(trust_title)
            .kind(ToolKind::Other)
            .status(ToolCallStatus::Pending)
            .raw_input(serde_json::json!({
                "workspaceRoot": root.as_str(),
                "requestedBy": runtime_id.as_str(),
                "unicodeWarning": root_unicode.format_banner(),
            }));
        let tool_call = ToolCallUpdate::new(ToolCallId::new(format!("ws-trust-{seq}")), fields);

        let mut options = vec![PermissionOption::new(
            PermissionOptionId::new("trust_session"),
            "Trust for this session",
            PermissionOptionKind::AllowOnce,
        )];
        if self.workspace_cfg.persist_trust {
            options.push(PermissionOption::new(
                PermissionOptionId::new("trust_persistent"),
                "Trust this project persistently",
                PermissionOptionKind::AllowAlways,
            ));
        }
        options.push(PermissionOption::new(
            PermissionOptionId::new("deny_workspace"),
            "Deny workspace access",
            PermissionOptionKind::RejectOnce,
        ));

        let req = RequestPermissionRequest::new(
            AcpSessionId::new(session_id.as_str()),
            tool_call,
            options,
        );
        let params = serde_json::to_value(&req).map_err(|err| {
            CoreError::Runtime(format!("failed to serialize workspace trust prompt: {err}"))
        })?;

        let raw_resp = match self
            .rpc
            .send_request(
                "session/request_permission",
                params,
                PERMISSION_PROMPT_TIMEOUT,
            )
            .await
        {
            Ok(val) => val,
            Err(_) => return Ok(None),
        };

        let Ok(parsed) = serde_json::from_value::<RequestPermissionResponse>(raw_resp) else {
            return Ok(None);
        };

        let chosen = match parsed.outcome {
            RequestPermissionOutcome::Selected(sel) => match sel.option_id.0.as_ref() {
                "trust_session" | "allow_once" => Some(TrustScope::Session),
                "trust_persistent" | "allow_always" if self.workspace_cfg.persist_trust => {
                    Some(TrustScope::Persistent)
                }
                "deny_workspace" | "reject_once" | "reject_always" => Some(TrustScope::Denied),
                _ => None,
            },
            RequestPermissionOutcome::Cancelled | _ => None,
        };

        if let Some(scope) = chosen {
            match scope {
                TrustScope::Session | TrustScope::Denied => {
                    self.session_trusts
                        .write()
                        .await
                        .insert((session_id.clone(), root.clone()), scope);
                    let _ = self
                        .store
                        .record_permission_audit(PermissionAuditRecord {
                            audit_id: None,
                            workspace_root: root.clone(),
                            action: format!("workspace_trust:{}", runtime_id.as_str()),
                            scope: scope.as_str().to_owned(),
                            recorded_at_ms: now_epoch_ms(),
                        })
                        .await;
                }
                TrustScope::Persistent => {
                    self.store
                        .set_workspace_trust(root.clone(), TrustScope::Persistent, now_epoch_ms())
                        .await?;
                }
            }
        }

        Ok(chosen)
    }

    /// Prompts Zed for an explicit single-operation escalation (`git commit`,
    /// `git push`, destructive command, outside-workspace access, etc.) without
    /// expanding the underlying workspace trust scope.
    async fn prompt_operation_escalation(
        &self,
        session_id: &SessionId,
        root: &CanonicalWorkspaceRoot,
        runtime_id: &RuntimeId,
        operation: &OperationKind,
        reason: &str,
        unicode_warning: Option<&str>,
    ) -> PermissionDecision {
        let seq = self.prompt_seq.fetch_add(1, Ordering::Relaxed);
        let (title, kind, raw_input) =
            describe_operation(operation, runtime_id, reason, unicode_warning);
        let fields = ToolCallUpdateFields::new()
            .title(title)
            .kind(kind)
            .status(ToolCallStatus::Pending)
            .raw_input(raw_input);
        let tool_call = ToolCallUpdate::new(ToolCallId::new(format!("ws-escalate-{seq}")), fields);

        let options = vec![
            PermissionOption::new(
                PermissionOptionId::new("allow_once"),
                "Allow this operation once",
                PermissionOptionKind::AllowOnce,
            ),
            PermissionOption::new(
                PermissionOptionId::new("reject_once"),
                "Deny",
                PermissionOptionKind::RejectOnce,
            ),
        ];

        let req = RequestPermissionRequest::new(
            AcpSessionId::new(session_id.as_str()),
            tool_call,
            options,
        );
        let Ok(params) = serde_json::to_value(&req) else {
            return PermissionDecision::Deny;
        };

        let raw_resp = match self
            .rpc
            .send_request(
                "session/request_permission",
                params,
                PERMISSION_PROMPT_TIMEOUT,
            )
            .await
        {
            Ok(val) => val,
            Err(_) => return PermissionDecision::Deny,
        };

        let Ok(parsed) = serde_json::from_value::<RequestPermissionResponse>(raw_resp) else {
            return PermissionDecision::Deny;
        };

        let decision = match parsed.outcome {
            RequestPermissionOutcome::Selected(sel) => match sel.option_id.0.as_ref() {
                "allow_once" | "allow_always" => PermissionDecision::Allow,
                _ => PermissionDecision::Deny,
            },
            RequestPermissionOutcome::Cancelled | _ => PermissionDecision::Deny,
        };

        let _ = self
            .store
            .record_permission_audit(PermissionAuditRecord {
                audit_id: None,
                workspace_root: root.clone(),
                action: format!(
                    "escalation:{}:{}",
                    runtime_id.as_str(),
                    short_op_label(operation)
                ),
                scope: decision.as_str().to_owned(),
                recorded_at_ms: now_epoch_ms(),
            })
            .await;

        decision
    }
}

impl RuntimeHostMediator for WorkspacePermissionManager {
    fn authorize_operation(
        &self,
        session_id: SessionId,
        workspace_root: CanonicalWorkspaceRoot,
        runtime_id: RuntimeId,
        operation: OperationKind,
        runtime_decision: PermissionDecision,
    ) -> BoxFuture<'_, Result<PermissionDecision, CoreError>> {
        Box::pin(async move {
            // 0. Deterministic Unicode confusable / Trojan Source guard runs before any prompt.
            let unicode_audit = audit_operation_for_confusables(&operation);
            if unicode_audit.is_denied() {
                tracing::warn!(
                    runtime = %runtime_id,
                    op = %short_op_label(&operation),
                    banner = ?unicode_audit.format_banner(),
                    "hard-denied operation containing Trojan Source bidi or invisible Unicode characters"
                );
                let _ = self
                    .store
                    .record_permission_audit(PermissionAuditRecord {
                        audit_id: None,
                        workspace_root,
                        action: format!(
                            "{}:unicode_confusable_denied:{}",
                            runtime_id.as_str(),
                            short_op_label(&operation)
                        ),
                        scope: PermissionDecision::Deny.as_str().to_owned(),
                        recorded_at_ms: now_epoch_ms(),
                    })
                    .await;
                return Ok(PermissionDecision::Deny);
            }
            let unicode_warning = unicode_audit.format_banner();

            let mut trust = self.effective_trust(&session_id, &workspace_root).await?;
            let mut eval =
                self.evaluator
                    .evaluate(&workspace_root, trust, &operation, runtime_decision);
            if unicode_audit.has_warnings() {
                eval.decision = eval.decision.intersect(PermissionDecision::Ask);
                if let Some(ref banner) = unicode_warning {
                    eval.reason = format!("{}; {banner}", eval.reason);
                }
            }

            // Hard denials (sudo, personal credentials, `.git` writes, AF_UNIX, deny rules, denied workspace) are never escalated.
            if eval.decision == PermissionDecision::Deny {
                let audit_action = match &eval.matched_rule {
                    Some(rule) => format!(
                        "{}:{}:rule={}",
                        runtime_id.as_str(),
                        eval.category.as_str(),
                        rule.rule_id
                    ),
                    None => format!("{}:{}", runtime_id.as_str(), eval.category.as_str()),
                };
                let _ = self
                    .store
                    .record_permission_audit(PermissionAuditRecord {
                        audit_id: None,
                        workspace_root,
                        action: audit_action,
                        scope: PermissionDecision::Deny.as_str().to_owned(),
                        recorded_at_ms: now_epoch_ms(),
                    })
                    .await;
                return Ok(PermissionDecision::Deny);
            }

            // Lazy initial workspace trust dialog on first mediated operation when untrusted.
            if trust.is_none() && eval.decision == PermissionDecision::Ask {
                trust = self
                    .prompt_lazy_workspace_trust(&session_id, &workspace_root, &runtime_id)
                    .await?;
                eval =
                    self.evaluator
                        .evaluate(&workspace_root, trust, &operation, runtime_decision);
                if unicode_audit.has_warnings() {
                    eval.decision = eval.decision.intersect(PermissionDecision::Ask);
                    if let Some(ref banner) = unicode_warning {
                        eval.reason = format!("{}; {banner}", eval.reason);
                    }
                }
            }

            let final_decision = match eval.decision {
                PermissionDecision::Allow => PermissionDecision::Allow,
                PermissionDecision::Deny => PermissionDecision::Deny,
                PermissionDecision::Ask => {
                    if trust.is_none() {
                        // User cancelled or failed to grant workspace trust.
                        PermissionDecision::Deny
                    } else {
                        self.prompt_operation_escalation(
                            &session_id,
                            &workspace_root,
                            &runtime_id,
                            &operation,
                            &eval.reason,
                            unicode_warning.as_deref(),
                        )
                        .await
                    }
                }
            };

            let audit_action = match &eval.matched_rule {
                Some(rule) => format!(
                    "{}:{}:rule={}",
                    runtime_id.as_str(),
                    eval.category.as_str(),
                    rule.rule_id
                ),
                None => format!("{}:{}", runtime_id.as_str(), eval.category.as_str()),
            };
            let _ = self
                .store
                .record_permission_audit(PermissionAuditRecord {
                    audit_id: None,
                    workspace_root,
                    action: audit_action,
                    scope: final_decision.as_str().to_owned(),
                    recorded_at_ms: now_epoch_ms(),
                })
                .await;

            Ok(final_decision)
        })
    }

    fn read_file(
        &self,
        session_id: SessionId,
        workspace_root: CanonicalWorkspaceRoot,
        runtime_id: RuntimeId,
        path: String,
    ) -> BoxFuture<'_, Result<String, CoreError>> {
        Box::pin(async move {
            let decision = self
                .authorize_operation(
                    session_id.clone(),
                    workspace_root.clone(),
                    runtime_id,
                    OperationKind::FilesystemRead { path: path.clone() },
                    PermissionDecision::Allow,
                )
                .await?;
            if decision != PermissionDecision::Allow {
                return Err(CoreError::PermissionDenied(format!(
                    "read denied for '{path}'"
                )));
            }

            if self.permissions_cfg.fs_backend == FsBackend::Client
                && let Some(delegate) = &self.client_fs
                && let Some(content) = delegate
                    .try_read_text_file(session_id, workspace_root.clone(), path.clone())
                    .await?
            {
                return Ok(content);
            }

            let max_bytes = self.limits.max_tool_output_bytes;
            let raw = tokio::task::spawn_blocking(move || {
                let sandbox = WorkspaceSandbox::open(workspace_root)?;
                sandbox.read_text_file(&path, max_bytes)
            })
            .await
            .map_err(|err| CoreError::Runtime(format!("sandbox read task failed: {err}")))??;

            Ok(self.redactor.read().await.redact(&raw))
        })
    }

    fn write_file(
        &self,
        session_id: SessionId,
        workspace_root: CanonicalWorkspaceRoot,
        runtime_id: RuntimeId,
        path: String,
        content: String,
    ) -> BoxFuture<'_, Result<(), CoreError>> {
        Box::pin(async move {
            if targets_git_metadata(&path) {
                let _ = self
                    .store
                    .record_permission_audit(PermissionAuditRecord {
                        audit_id: None,
                        workspace_root,
                        action: format!("{}:git_metadata_write_blocked", runtime_id.as_str()),
                        scope: PermissionDecision::Deny.as_str().to_owned(),
                        recorded_at_ms: now_epoch_ms(),
                    })
                    .await;
                return Err(CoreError::PermissionDenied(format!(
                    "write denied for protected Git metadata path '{path}'"
                )));
            }

            let decision = self
                .authorize_operation(
                    session_id.clone(),
                    workspace_root.clone(),
                    runtime_id,
                    OperationKind::FilesystemWrite { path: path.clone() },
                    PermissionDecision::Allow,
                )
                .await?;
            if decision != PermissionDecision::Allow {
                return Err(CoreError::PermissionDenied(format!(
                    "write denied for '{path}'"
                )));
            }

            if self.permissions_cfg.fs_backend == FsBackend::Client
                && let Some(delegate) = &self.client_fs
                && delegate
                    .try_write_text_file(
                        session_id,
                        workspace_root.clone(),
                        path.clone(),
                        content.clone(),
                    )
                    .await?
                    .is_some()
            {
                return Ok(());
            }

            let max_bytes = self.limits.max_message_bytes;
            tokio::task::spawn_blocking(move || {
                let sandbox = WorkspaceSandbox::open(workspace_root)?;
                sandbox.write_text_file(&path, &content, max_bytes)
            })
            .await
            .map_err(|err| CoreError::Runtime(format!("sandbox write task failed: {err}")))?
        })
    }

    fn run_command(
        &self,
        session_id: SessionId,
        workspace_root: CanonicalWorkspaceRoot,
        runtime_id: RuntimeId,
        command: String,
        args: Vec<String>,
    ) -> BoxFuture<'_, Result<MediatedCommandOutput, CoreError>> {
        Box::pin(async move {
            let decision = self
                .authorize_operation(
                    session_id.clone(),
                    workspace_root.clone(),
                    runtime_id,
                    OperationKind::TerminalCommand {
                        command: command.clone(),
                        args: args.clone(),
                    },
                    PermissionDecision::Allow,
                )
                .await?;
            if decision != PermissionDecision::Allow {
                return Err(CoreError::PermissionDenied(format!(
                    "command denied: '{command}'"
                )));
            }

            let seq = self.prompt_seq.fetch_add(1, Ordering::Relaxed);
            let call_id = format!("sandbox-cmd-{seq}");
            let terminal_id = format!("nex0-term-{seq}");
            let caps = *self.client_capabilities.read().await;
            let redactor = self.redactor.read().await.clone();

            let mut out = run_sandbox_command_with_live_terminal(
                caps,
                &self.out_tx,
                &session_id,
                &workspace_root,
                &call_id,
                &terminal_id,
                &command,
                &args,
                DEFAULT_COMMAND_TIMEOUT,
                self.limits.max_tool_output_bytes,
                self.limits.max_terminal_stream_bytes,
                &redactor,
            )
            .await?;
            out.output = redactor.redact(&out.output);
            Ok(out)
        })
    }

    fn request_elicitation(
        &self,
        session_id: SessionId,
        _runtime_id: RuntimeId,
        params: Value,
    ) -> BoxFuture<'_, Result<Value, CoreError>> {
        Box::pin(async move {
            self.elicitation_broker
                .create_elicitation(&session_id, params)
                .await
        })
    }
}

fn audit_operation_for_confusables(operation: &OperationKind) -> UnicodeAuditReport {
    match operation {
        OperationKind::FilesystemRead { path } | OperationKind::FilesystemWrite { path } => {
            audit_text_for_confusables(path)
        }
        OperationKind::TerminalCommand { command, args } => audit_segments_for_confusables(
            std::iter::once(command.as_str()).chain(args.iter().map(String::as_str)),
        ),
        OperationKind::McpTool {
            server_name,
            tool_name,
            ..
        } => audit_segments_for_confusables([server_name.as_str(), tool_name.as_str()]),
    }
}

fn describe_operation(
    operation: &OperationKind,
    runtime_id: &RuntimeId,
    reason: &str,
    unicode_warning: Option<&str>,
) -> (String, ToolKind, Value) {
    let (base_title, kind, mut raw_input) = match operation {
        OperationKind::FilesystemRead { path } => (
            format!("Read outside workspace: {path}"),
            ToolKind::Read,
            serde_json::json!({ "path": path, "runtime": runtime_id.as_str(), "reason": reason }),
        ),
        OperationKind::FilesystemWrite { path } => (
            format!("Write outside workspace: {path}"),
            ToolKind::Edit,
            serde_json::json!({ "path": path, "runtime": runtime_id.as_str(), "reason": reason }),
        ),
        OperationKind::TerminalCommand { command, args } => (
            format!("Execute command: {command} {}", args.join(" ")),
            ToolKind::Execute,
            serde_json::json!({ "command": command, "args": args, "runtime": runtime_id.as_str(), "reason": reason }),
        ),
        OperationKind::McpTool {
            server_name,
            tool_name,
            ..
        } => (
            format!("MCP tool '{tool_name}' ({server_name})"),
            ToolKind::Other,
            serde_json::json!({ "server": server_name, "tool": tool_name, "runtime": runtime_id.as_str(), "reason": reason }),
        ),
    };

    if let Some(warning) = unicode_warning {
        if let Some(obj) = raw_input.as_object_mut() {
            obj.insert(
                "unicodeWarning".to_owned(),
                Value::String(warning.to_owned()),
            );
        }
        return (
            format!("[WARNING: {warning}] {base_title}"),
            kind,
            raw_input,
        );
    }

    (base_title, kind, raw_input)
}

fn short_op_label(operation: &OperationKind) -> String {
    match operation {
        OperationKind::FilesystemRead { .. } => "fs_read".to_owned(),
        OperationKind::FilesystemWrite { .. } => "fs_write".to_owned(),
        OperationKind::TerminalCommand { command, .. } => format!("cmd:{command}"),
        OperationKind::McpTool { tool_name, .. } => format!("mcp:{tool_name}"),
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}
