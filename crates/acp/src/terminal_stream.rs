// SPDX-License-Identifier: AGPL-3.0-only

//! Agent-owned live terminal streaming (`_meta.terminal_info`,
//! `_meta.terminal_output`, `_meta.terminal_exit`) for ACP clients that
//! advertise `clientCapabilities._meta.terminal_output = true`.
//!
//! Execution ALWAYS stays inside `WorkspaceSandbox` or the native runtime —
//! commands are never delegated to client `terminal/create`. Every streamed
//! chunk passes through [`StreamingRedactor`] with an overlap window so secrets
//! split across chunk boundaries can never leak, and total streamed bytes are
//! strictly bounded by `PayloadLimits::max_terminal_stream_bytes`.

use std::collections::HashMap;
use std::time::Duration;

use kat0_nex0_core::capabilities::NegotiatedClientCapabilities;
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
use kat0_nex0_core::redaction::{SecretRedactor, StreamingRedactor};
use kat0_nex0_core::runtime::MediatedCommandOutput;
use kat0_nex0_core::session::SessionId;
use kat0_nex0_runtimes::WorkspaceSandbox;
use kat0_nex0_runtimes::jsonrpc::build_notification;
use serde_json::{Value, json};
use tokio::sync::mpsc;

/// Bounded backpressure capacity for sandbox -> ACP live terminal chunks.
const TERMINAL_STREAM_CHANNEL_CAPACITY: usize = 64;

struct TerminalStreamState {
    redactor: StreamingRedactor,
    emitted_bytes: usize,
    truncated: bool,
    info_emitted: bool,
}

/// Per-turn stateful emitter for agent-owned live terminal streams.
pub(crate) struct AgentTerminalStreamer {
    session_id: SessionId,
    cwd: CanonicalWorkspaceRoot,
    max_stream_bytes: usize,
    base_redactor: SecretRedactor,
    enabled: bool,
    out_tx: mpsc::Sender<Value>,
    streams: HashMap<String, TerminalStreamState>,
}

impl AgentTerminalStreamer {
    /// Creates a new [`AgentTerminalStreamer`] gated on `caps.terminal_output_meta`.
    #[must_use]
    pub(crate) fn new(
        caps: NegotiatedClientCapabilities,
        session_id: SessionId,
        cwd: CanonicalWorkspaceRoot,
        max_stream_bytes: usize,
        base_redactor: SecretRedactor,
        out_tx: mpsc::Sender<Value>,
    ) -> Self {
        Self {
            session_id,
            cwd,
            max_stream_bytes: max_stream_bytes.max(1),
            base_redactor,
            enabled: caps.terminal_output_meta,
            out_tx,
            streams: HashMap::new(),
        }
    }

    /// Emits `_meta.terminal_info` once for `(call_id, terminal_id)` when enabled.
    pub(crate) fn ensure_terminal_info(&mut self, call_id: &str, terminal_id: &str) {
        if !self.enabled {
            return;
        }
        let entry = self
            .streams
            .entry(terminal_id.to_owned())
            .or_insert_with(|| TerminalStreamState {
                redactor: StreamingRedactor::new(self.base_redactor.clone()),
                emitted_bytes: 0,
                truncated: false,
                info_emitted: false,
            });
        if entry.info_emitted {
            return;
        }
        entry.info_emitted = true;
        let notif = build_notification(
            "session/update",
            json!({
                "sessionId": self.session_id.as_str(),
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "content": [
                        {
                            "type": "terminal",
                            "terminalId": terminal_id,
                        }
                    ],
                    "_meta": {
                        "terminal_info": {
                            "terminal_id": terminal_id,
                            "cwd": self.cwd.as_str(),
                        }
                    }
                }
            }),
        );
        let _ = self.out_tx.try_send(notif);
    }

    /// Processes a raw output chunk through [`StreamingRedactor`], enforces
    /// `max_stream_bytes`, and emits `_meta.terminal_output` when bytes are ready.
    pub(crate) fn on_chunk(&mut self, call_id: &str, terminal_id: &str, raw_chunk: &str) {
        if !self.enabled || raw_chunk.is_empty() {
            return;
        }
        self.ensure_terminal_info(call_id, terminal_id);

        let Some(entry) = self.streams.get_mut(terminal_id) else {
            return;
        };
        if entry.truncated {
            return;
        }
        let redacted = entry.redactor.push_chunk(raw_chunk);
        if redacted.is_empty() {
            return;
        }
        if let Some(bounded) = take_within_budget(
            &mut entry.emitted_bytes,
            &mut entry.truncated,
            &redacted,
            self.max_stream_bytes,
        ) {
            emit_terminal_output_frame(
                &self.out_tx,
                &self.session_id,
                call_id,
                terminal_id,
                &bounded,
            );
        }
    }

    /// Flushes any buffered [`StreamingRedactor`] overlap suffix and emits
    /// `_meta.terminal_exit`.
    pub(crate) fn on_exit(
        &mut self,
        call_id: &str,
        terminal_id: &str,
        exit_code: Option<i32>,
        upstream_truncated: bool,
    ) {
        if !self.enabled {
            return;
        }
        let mut truncated = upstream_truncated;
        if let Some(TerminalStreamState {
            redactor,
            mut emitted_bytes,
            truncated: mut stream_truncated,
            ..
        }) = self.streams.remove(terminal_id)
        {
            let tail = redactor.finish();
            if !tail.is_empty()
                && !stream_truncated
                && let Some(bounded) = take_within_budget(
                    &mut emitted_bytes,
                    &mut stream_truncated,
                    &tail,
                    self.max_stream_bytes,
                )
            {
                emit_terminal_output_frame(
                    &self.out_tx,
                    &self.session_id,
                    call_id,
                    terminal_id,
                    &bounded,
                );
            }
            truncated |= stream_truncated;
        }
        let notif = build_notification(
            "session/update",
            json!({
                "sessionId": self.session_id.as_str(),
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "_meta": {
                        "terminal_exit": {
                            "terminal_id": terminal_id,
                            "exit_code": exit_code,
                            "truncated": truncated,
                        }
                    }
                }
            }),
        );
        let _ = self.out_tx.try_send(notif);
    }
}

fn take_within_budget(
    emitted_bytes: &mut usize,
    truncated: &mut bool,
    text: &str,
    max_stream_bytes: usize,
) -> Option<String> {
    let remaining = max_stream_bytes.saturating_sub(*emitted_bytes);
    if remaining == 0 {
        *truncated = true;
        return None;
    }
    if text.len() <= remaining {
        *emitted_bytes = emitted_bytes.saturating_add(text.len());
        return Some(text.to_owned());
    }

    let mut cut = remaining;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    *emitted_bytes = max_stream_bytes;
    *truncated = true;
    if cut == 0 {
        None
    } else {
        Some(text[..cut].to_owned())
    }
}

fn emit_terminal_output_frame(
    out_tx: &mpsc::Sender<Value>,
    session_id: &SessionId,
    call_id: &str,
    terminal_id: &str,
    data: &str,
) {
    let notif = build_notification(
        "session/update",
        json!({
            "sessionId": session_id.as_str(),
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": call_id,
                "_meta": {
                    "terminal_output": {
                        "terminal_id": terminal_id,
                        "data": data,
                    }
                }
            }
        }),
    );
    let _ = out_tx.try_send(notif);
}

/// Executes an authorized command strictly inside [`WorkspaceSandbox`] while
/// streaming live redacted output via `_meta.terminal_*` when the connected ACP
/// client advertised `clientCapabilities._meta.terminal_output = true`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_sandbox_command_with_live_terminal(
    caps: NegotiatedClientCapabilities,
    out_tx: &mpsc::Sender<Value>,
    session_id: &SessionId,
    workspace_root: &CanonicalWorkspaceRoot,
    call_id: &str,
    terminal_id: &str,
    command: &str,
    args: &[String],
    timeout: Duration,
    max_output_bytes: usize,
    max_stream_bytes: usize,
    redactor: &SecretRedactor,
) -> Result<MediatedCommandOutput, CoreError> {
    if !caps.terminal_output_meta {
        return WorkspaceSandbox::run_command(
            workspace_root,
            command,
            args,
            timeout,
            max_output_bytes,
        )
        .await;
    }

    let safe_title = redactor.redact(&format!("Execute: {command}"));
    let started_frame = build_notification(
        "session/update",
        json!({
            "sessionId": session_id.as_str(),
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": call_id,
                "title": safe_title,
                "kind": "execute",
                "status": "in_progress",
                "content": [
                    {
                        "type": "terminal",
                        "terminalId": terminal_id,
                    }
                ],
                "_meta": {
                    "terminal_info": {
                        "terminal_id": terminal_id,
                        "cwd": workspace_root.as_str(),
                    }
                }
            }
        }),
    );
    let _ = out_tx.send(started_frame).await;

    let (chunk_tx, mut chunk_rx) = mpsc::channel::<String>(TERMINAL_STREAM_CHANNEL_CAPACITY);
    let mut streamer = AgentTerminalStreamer::new(
        caps,
        session_id.clone(),
        workspace_root.clone(),
        max_stream_bytes,
        redactor.clone(),
        out_tx.clone(),
    );
    streamer.ensure_terminal_info(call_id, terminal_id);

    let owned_call_id = call_id.to_owned();
    let owned_term_id = terminal_id.to_owned();
    let consumer = tokio::spawn(async move {
        while let Some(chunk) = chunk_rx.recv().await {
            streamer.on_chunk(&owned_call_id, &owned_term_id, &chunk);
        }
        streamer
    });

    let run_result = WorkspaceSandbox::run_command_streaming(
        workspace_root,
        command,
        args,
        timeout,
        max_output_bytes,
        Some(chunk_tx),
    )
    .await;

    let mut streamer = match consumer.await {
        Ok(s) => s,
        Err(_) => AgentTerminalStreamer::new(
            caps,
            session_id.clone(),
            workspace_root.clone(),
            max_stream_bytes,
            redactor.clone(),
            out_tx.clone(),
        ),
    };

    match &run_result {
        Ok(out) => {
            streamer.on_exit(call_id, terminal_id, out.exit_code, out.truncated);
            let status = if out.exit_code.unwrap_or(0) == 0 {
                "completed"
            } else {
                "failed"
            };
            let done_frame = build_notification(
                "session/update",
                json!({
                    "sessionId": session_id.as_str(),
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": call_id,
                        "status": status,
                    }
                }),
            );
            let _ = out_tx.send(done_frame).await;
        }
        Err(_) => {
            streamer.on_exit(call_id, terminal_id, None, false);
            let fail_frame = build_notification(
                "session/update",
                json!({
                    "sessionId": session_id.as_str(),
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": call_id,
                        "status": "failed",
                    }
                }),
            );
            let _ = out_tx.send(fail_frame).await;
        }
    }

    run_result
}
