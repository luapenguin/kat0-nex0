// SPDX-License-Identifier: Apache-2.0

//! OpenAI Codex CLI App Server adapter (`codex app-server` over STDIO JSON-RPC).
//!
//! Invokes the official `codex` binary directly without shell interpolation,
//! preserving official OpenAI authentication and never reading OAuth tokens or
//! modifying `~/.codex/config.toml`.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kat0_nex0_core::config::{AgentConfig, PayloadLimits};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
use kat0_nex0_core::redaction::WireTracer;
use kat0_nex0_core::runtime::{
    BoxFuture, ModelDescriptor, NativeSessionHandle, PromptInput, ReasoningOption, RuntimeAdapter,
    RuntimeCapabilities, RuntimeCatalog, TurnEvent, TurnEventSink, TurnOutcome,
};
use kat0_nex0_core::session::{RuntimeId, SessionId, TurnState};
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::jsonrpc::{ChildJsonRpcClient, ChildStdinHandle};
use crate::probe_runtime_with_timeout;
use crate::supervisor::DEFAULT_SHUTDOWN_GRACE;

const CODEX_RPC_TIMEOUT: Duration = Duration::from_secs(15);
const CODEX_TURN_TIMEOUT: Duration = Duration::from_secs(300);

/// Adapter for `codex app-server` implementing [`RuntimeAdapter`].
#[derive(Debug)]
pub(crate) struct CodexAppServerAdapter {
    runtime_id: RuntimeId,
    config: AgentConfig,
    limits: PayloadLimits,
    tracer: WireTracer,
    client: Arc<Mutex<Option<ChildJsonRpcClient>>>,
    cancel_stdin: Arc<Mutex<Option<ChildStdinHandle>>>,
    active_turn_id: Arc<Mutex<Option<String>>>,
}

impl CodexAppServerAdapter {
    /// Creates a new Codex App Server adapter bound to `config`.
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
            client: Arc::new(Mutex::new(None)),
            cancel_stdin: Arc::new(Mutex::new(None)),
            active_turn_id: Arc::new(Mutex::new(None)),
        }
    }

    async fn ensure_initialized<'a>(
        &'a self,
        guard: &'a mut Option<ChildJsonRpcClient>,
    ) -> Result<&'a mut ChildJsonRpcClient, CoreError> {
        if guard.is_none() {
            let mut spawned = ChildJsonRpcClient::spawn(
                "codex",
                &self.config.command,
                &self.config.args,
                self.limits,
                self.tracer.clone(),
            )?;
            let init_params = json!({
                "clientInfo": {
                    "name": "kat0-nex0",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            });
            let _ = spawned
                .send_request("initialize", init_params, CODEX_RPC_TIMEOUT, |_, _| {})
                .await?;
            let _ = spawned.send_notification("initialized", json!({})).await;
            let cancel_handle = spawned.stdin_handle();
            {
                let mut writer_slot = self.cancel_stdin.lock().await;
                *writer_slot = Some(cancel_handle);
            }
            *guard = Some(spawned);
        }
        guard
            .as_mut()
            .ok_or_else(|| CoreError::Runtime("codex client failed to initialize".to_owned()))
    }
}

impl RuntimeAdapter for CodexAppServerAdapter {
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
            let mut guard = self.client.lock().await;
            let client = self.ensure_initialized(&mut guard).await?;
            let result = client
                .send_request("model/list", json!({}), CODEX_RPC_TIMEOUT, |_, _| {})
                .await?;

            let models = parse_codex_models(&self.runtime_id, &result);
            let has_reasoning = models.iter().any(|m| !m.reasoning_options.is_empty());

            Ok(RuntimeCatalog {
                runtime_id: self.runtime_id.clone(),
                binary_version: version,
                capabilities: RuntimeCapabilities {
                    load_session: true,
                    resume_session: true,
                    reasoning_options: has_reasoning,
                    mcp_injection: false,
                },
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
    ) -> BoxFuture<'_, Result<NativeSessionHandle, CoreError>> {
        let cwd_str = cwd.as_str().to_owned();
        let model = model_id.to_owned();
        let effort = reasoning_effort.map(str::to_owned);
        Box::pin(async move {
            let mut guard = self.client.lock().await;
            let client = self.ensure_initialized(&mut guard).await?;

            let mut params = json!({
                "cwd": cwd_str,
                "model": model,
            });
            if let Some(eff) = effort
                && let Some(obj) = params.as_object_mut()
            {
                obj.insert("reasoningEffort".to_owned(), Value::String(eff));
            }

            let result = client
                .send_request("thread/start", params, CODEX_RPC_TIMEOUT, |_, _| {})
                .await?;

            let native_id = extract_string_field(&result, &["threadId", "id"])
                .or_else(|| {
                    result
                        .get("thread")
                        .and_then(|t| extract_string_field(t, &["id", "threadId"]))
                })
                .ok_or_else(|| {
                    CoreError::Runtime("codex thread/start response missing thread id".to_owned())
                })?;

            Ok(NativeSessionHandle {
                runtime_id: self.runtime_id.clone(),
                native_session_id: native_id,
            })
        })
    }

    fn run_turn(
        &self,
        input: PromptInput,
        mut sink: TurnEventSink,
    ) -> BoxFuture<'_, Result<TurnOutcome, CoreError>> {
        Box::pin(async move {
            let mut guard = self.client.lock().await;
            let client = self.ensure_initialized(&mut guard).await?;

            let effective_prompt = input.effective_prompt();
            let mut params = json!({
                "threadId": input.native_session.native_session_id,
                "model": input.model_id,
                "input": [
                    {
                        "type": "text",
                        "text": effective_prompt,
                    }
                ],
            });
            if let Some(effort) = input.reasoning_effort
                && let Some(obj) = params.as_object_mut()
            {
                obj.insert("effort".to_owned(), Value::String(effort));
            }

            let mut accumulated = String::new();
            let mut streamed_completion: Option<(TurnState, Option<u64>, Option<u64>)> = None;

            let start_result = client
                .send_request("turn/start", params, CODEX_RPC_TIMEOUT, |method, notif| {
                    handle_codex_notification(
                        method,
                        notif,
                        &mut accumulated,
                        &mut streamed_completion,
                        sink.as_mut(),
                    );
                })
                .await
                .map_err(classify_codex_session_error)?;

            let turn_id = extract_string_field(&start_result, &["turnId", "id"]).or_else(|| {
                start_result
                    .get("turn")
                    .and_then(|t| extract_string_field(t, &["id", "turnId"]))
            });
            {
                let mut active = self.active_turn_id.lock().await;
                *active = turn_id;
            }

            // If turn/start returned final text synchronously, avoid waiting for a second completion event.
            if let Some(direct_text) = extract_string_field(&start_result, &["text", "output"])
                && !direct_text.is_empty()
            {
                if accumulated.is_empty() {
                    sink(TurnEvent::TextDelta(direct_text.clone()));
                    accumulated.push_str(&direct_text);
                }
                let (real_in, real_out) = extract_usage(&start_result);
                let mut active = self.active_turn_id.lock().await;
                *active = None;
                return Ok(TurnOutcome {
                    state: TurnState::Completed,
                    final_text: accumulated,
                    real_input_tokens: real_in,
                    real_output_tokens: real_out,
                });
            }

            let (state, real_in, real_out) = if let Some(done) = streamed_completion {
                done
            } else {
                client
                    .read_notifications_until(CODEX_TURN_TIMEOUT, |method, notif| {
                        let mut done = None;
                        handle_codex_notification(
                            method,
                            notif,
                            &mut accumulated,
                            &mut done,
                            sink.as_mut(),
                        );
                        done
                    })
                    .await?
            };

            {
                let mut active = self.active_turn_id.lock().await;
                *active = None;
            }

            Ok(TurnOutcome {
                state,
                final_text: accumulated,
                real_input_tokens: real_in,
                real_output_tokens: real_out,
            })
        })
    }

    fn cancel_turn(
        &self,
        native_session: &NativeSessionHandle,
    ) -> BoxFuture<'_, Result<(), CoreError>> {
        let thread_id = native_session.native_session_id.clone();
        Box::pin(async move {
            let turn_id = self.active_turn_id.lock().await.clone();
            let writer = self.cancel_stdin.lock().await.clone();
            if let Some(stdin) = writer {
                let mut params = json!({ "threadId": thread_id });
                if let Some(tid) = turn_id
                    && let Some(obj) = params.as_object_mut()
                {
                    obj.insert("turnId".to_owned(), Value::String(tid));
                }
                let _ = stdin.send_notification("turn/cancel", params).await;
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
            let mut guard = self.client.lock().await;
            if let Some(mut client) = guard.take() {
                let _ = client.shutdown(DEFAULT_SHUTDOWN_GRACE).await;
            }
            Ok(())
        })
    }
}

fn handle_codex_notification(
    method: &str,
    params: &Value,
    accumulated: &mut String,
    completion: &mut Option<(TurnState, Option<u64>, Option<u64>)>,
    sink: &mut dyn FnMut(TurnEvent),
) {
    match method {
        "item/agentMessage/delta" | "turn/delta" | "agent_message_delta" => {
            if let Some(delta) = extract_string_field(params, &["delta", "text", "content"])
                && !delta.is_empty()
            {
                accumulated.push_str(&delta);
                sink(TurnEvent::TextDelta(delta));
            }
        }
        "turn/completed" => {
            let status = extract_string_field(params, &["status"])
                .or_else(|| {
                    params
                        .get("turn")
                        .and_then(|t| extract_string_field(t, &["status"]))
                })
                .unwrap_or_else(|| "completed".to_owned());
            let state = match status.to_ascii_lowercase().as_str() {
                "completed" | "success" | "ok" => TurnState::Completed,
                "cancelled" | "canceled" | "interrupted" => TurnState::Cancelled,
                "failed" | "error" => TurnState::Failed,
                _ => TurnState::Uncertain,
            };
            let (real_in, real_out) = extract_usage(params);
            *completion = Some((state, real_in, real_out));
        }
        "turn/cancelled" => {
            *completion = Some((TurnState::Cancelled, None, None));
        }
        "turn/failed" => {
            *completion = Some((TurnState::Failed, None, None));
        }
        _ => {}
    }
}

fn parse_codex_models(runtime_id: &RuntimeId, result: &Value) -> Vec<ModelDescriptor> {
    let entries = result
        .get("data")
        .and_then(Value::as_array)
        .or_else(|| result.get("models").and_then(Value::as_array))
        .or_else(|| result.as_array());

    let Some(entries) = entries else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(entries.len());
    for item in entries {
        let Some(model_id) = extract_string_field(item, &["id", "model"]) else {
            continue;
        };
        let display_name = extract_string_field(item, &["displayName", "name"])
            .unwrap_or_else(|| model_id.clone());
        let reasoning_options = parse_reasoning_options(item);
        let default_reasoning =
            extract_string_field(item, &["defaultReasoningEffort", "defaultEffort"])
                .or_else(|| reasoning_options.first().map(|opt| opt.id.clone()));

        out.push(ModelDescriptor {
            runtime_id: runtime_id.clone(),
            provider: "OpenAI".to_owned(),
            model_id,
            display_name,
            reasoning_options,
            default_reasoning,
        });
    }
    out
}

fn parse_reasoning_options(item: &Value) -> Vec<ReasoningOption> {
    let list = item
        .get("supportedReasoningEfforts")
        .and_then(Value::as_array)
        .or_else(|| item.get("reasoningEfforts").and_then(Value::as_array));

    let Some(list) = list else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        if let Some(raw) = entry.as_str() {
            out.push(ReasoningOption {
                id: raw.to_owned(),
                label: capitalize_label(raw),
                description: None,
            });
        } else if let Some(id) = extract_string_field(entry, &["reasoningEffort", "effort", "id"]) {
            let label = extract_string_field(entry, &["label", "name"])
                .unwrap_or_else(|| capitalize_label(&id));
            let description = extract_string_field(entry, &["description"]);
            out.push(ReasoningOption {
                id,
                label,
                description,
            });
        }
    }
    out
}

fn capitalize_label(raw: &str) -> String {
    let mut chars = raw.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
    }
}

fn extract_string_field(value: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(found) = value.get(*key).and_then(Value::as_str) {
            return Some(found.to_owned());
        }
    }
    None
}

fn extract_usage(value: &Value) -> (Option<u64>, Option<u64>) {
    let usage = value.get("usage").unwrap_or(value);
    let input = usage
        .get("inputTokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(Value::as_u64);
    let output = usage
        .get("outputTokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(Value::as_u64);
    (input, output)
}

fn classify_codex_session_error(err: CoreError) -> CoreError {
    if let CoreError::Runtime(ref msg) = err {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("thread not found")
            || lower.contains("unknown thread")
            || lower.contains("session not found")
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
