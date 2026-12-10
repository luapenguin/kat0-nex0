// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the frontend ACP v1 server (`kat0-nex0-acp`):
//! unified multi-runtime catalog, `session/set_config_option`, streaming
//! `session/prompt`, concurrent `session/cancel`, `session/load` replay,
//! bounded frame rejection, and clean `EOF` child shutdown.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use kat0_nex0_acp::AcpServer;
use kat0_nex0_core::config::{Nex0Config, PayloadLimits};
use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::permissions::CanonicalWorkspaceRoot;
use kat0_nex0_core::redaction::{SecretRedactor, WireTracer};
use kat0_nex0_core::runtime::{
    BoxFuture, ModelDescriptor, NativeSessionHandle, PromptInput, ReasoningOption, RuntimeAdapter,
    RuntimeCapabilities, RuntimeCatalog, TurnEvent, TurnEventSink, TurnOutcome,
};
use kat0_nex0_core::session::{RuntimeId, SessionId, TurnState};
use kat0_nex0_runtimes::AgentRegistry;
use kat0_nex0_store::AsyncSqliteStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Notify;

struct MockRuntimeAdapter {
    runtime_id: RuntimeId,
    provider: &'static str,
    model_id: &'static str,
    display_name: &'static str,
    reasoning: Vec<ReasoningOption>,
    reply_prefix: &'static str,
    wait_for_cancel: bool,
    cancel_notify: Arc<Notify>,
    cancel_calls: AtomicUsize,
    shutdown_calls: AtomicUsize,
}

impl MockRuntimeAdapter {
    fn new(
        runtime_id: &str,
        provider: &'static str,
        model_id: &'static str,
        display_name: &'static str,
        reasoning: Vec<ReasoningOption>,
        reply_prefix: &'static str,
    ) -> Result<Self, CoreError> {
        Ok(Self {
            runtime_id: RuntimeId::new(runtime_id)?,
            provider,
            model_id,
            display_name,
            reasoning,
            reply_prefix,
            wait_for_cancel: false,
            cancel_notify: Arc::new(Notify::new()),
            cancel_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        })
    }
}

impl RuntimeAdapter for MockRuntimeAdapter {
    fn runtime_id(&self) -> &RuntimeId {
        &self.runtime_id
    }

    fn binary_version(&self) -> BoxFuture<'_, Result<String, CoreError>> {
        Box::pin(async move { Ok("mock-1.0".to_owned()) })
    }

    fn discover_models(&self) -> BoxFuture<'_, Result<RuntimeCatalog, CoreError>> {
        Box::pin(async move {
            Ok(RuntimeCatalog {
                runtime_id: self.runtime_id.clone(),
                binary_version: "mock-1.0".to_owned(),
                capabilities: RuntimeCapabilities {
                    load_session: true,
                    resume_session: true,
                    reasoning_options: !self.reasoning.is_empty(),
                    mcp_injection: false,
                },
                models: vec![ModelDescriptor {
                    runtime_id: self.runtime_id.clone(),
                    provider: self.provider.to_owned(),
                    model_id: self.model_id.to_owned(),
                    display_name: self.display_name.to_owned(),
                    reasoning_options: self.reasoning.clone(),
                    default_reasoning: self.reasoning.first().map(|r| r.id.clone()),
                }],
                discovered_at_ms: 1_700_000_000_000,
            })
        })
    }

    fn start_session(
        &self,
        _logical_session_id: &SessionId,
        _cwd: &CanonicalWorkspaceRoot,
        _model_id: &str,
        _reasoning_effort: Option<&str>,
    ) -> BoxFuture<'_, Result<NativeSessionHandle, CoreError>> {
        Box::pin(async move {
            Ok(NativeSessionHandle {
                runtime_id: self.runtime_id.clone(),
                native_session_id: format!("native-{}", self.runtime_id.as_str()),
            })
        })
    }

    fn run_turn(
        &self,
        input: PromptInput,
        mut sink: TurnEventSink,
    ) -> BoxFuture<'_, Result<TurnOutcome, CoreError>> {
        let prefix = self.reply_prefix;
        let wait_cancel = self.wait_for_cancel;
        let notify = Arc::clone(&self.cancel_notify);
        Box::pin(async move {
            if wait_cancel {
                notify.notified().await;
                return Ok(TurnOutcome {
                    state: TurnState::Cancelled,
                    final_text: String::new(),
                    real_input_tokens: None,
                    real_output_tokens: None,
                });
            }
            let text = format!(
                "{prefix}[{}|{}]: {}",
                input.model_id,
                input.reasoning_effort.as_deref().unwrap_or("none"),
                input.prompt
            );
            sink(TurnEvent::TextDelta(text.clone()));
            Ok(TurnOutcome {
                state: TurnState::Completed,
                final_text: text,
                real_input_tokens: Some(10),
                real_output_tokens: Some(5),
            })
        })
    }

    fn cancel_turn(
        &self,
        _native_session: &NativeSessionHandle,
    ) -> BoxFuture<'_, Result<(), CoreError>> {
        let notify = Arc::clone(&self.cancel_notify);
        Box::pin(async move {
            self.cancel_calls.fetch_add(1, Ordering::SeqCst);
            notify.notify_waiters();
            Ok(())
        })
    }

    fn shutdown(&self) -> BoxFuture<'_, Result<(), CoreError>> {
        Box::pin(async move {
            self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }
}

async fn send_json(
    writer: &mut tokio::io::DuplexStream,
    frame: &Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut line = serde_json::to_string(frame)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

async fn read_json(
    reader: &mut BufReader<tokio::io::DuplexStream>,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line)).await??;
    assert!(n > 0, "unexpected EOF while waiting for ACP response");
    Ok(serde_json::from_str(&line)?)
}

#[tokio::test]
async fn full_acp_lifecycle_unified_catalog_switch_replay_and_eof_shutdown()
-> Result<(), Box<dyn std::error::Error>> {
    let codex = Arc::new(MockRuntimeAdapter::new(
        "codex",
        "OpenAI",
        "gpt-5.3-codex",
        "GPT-5.3 Codex",
        vec![
            ReasoningOption {
                id: "low".to_owned(),
                label: "Low".to_owned(),
                description: None,
            },
            ReasoningOption {
                id: "high".to_owned(),
                label: "High".to_owned(),
                description: None,
            },
        ],
        "CODEX",
    )?);
    let agy = Arc::new(MockRuntimeAdapter::new(
        "antigravity",
        "Google",
        "gemini-3-pro",
        "Gemini 3 Pro",
        vec![ReasoningOption {
            id: "deep".to_owned(),
            label: "Deep".to_owned(),
            description: None,
        }],
        "AGY",
    )?);

    let store = AsyncSqliteStore::open_in_memory().await?;
    let registry = AgentRegistry::with_adapters(
        vec![
            Arc::clone(&codex) as Arc<dyn RuntimeAdapter>,
            Arc::clone(&agy) as Arc<dyn RuntimeAdapter>,
        ],
        300,
        Some(store.clone()),
    );

    let mut redactor = SecretRedactor::new();
    redactor.register(secrecy::SecretString::from("tok_secret_never_leak"));
    let tracer = WireTracer::new(false, 4096, redactor.clone())?;
    let server = AcpServer::new(Nex0Config::default(), store, registry, redactor, tracer);

    let (mut client_to_srv, srv_from_client) = tokio::io::duplex(64 * 1024);
    let (srv_to_client, client_from_srv) = tokio::io::duplex(64 * 1024);
    let mut client_reader = BufReader::new(client_from_srv);

    let server_task = tokio::spawn(async move {
        server
            .serve_io(BufReader::new(srv_from_client), srv_to_client)
            .await
    });

    // 1. initialize
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": 1 }
        }),
    )
    .await?;
    let init_resp = read_json(&mut client_reader).await?;
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["agentInfo"]["name"], "kat0-nex0");
    assert_eq!(
        init_resp["result"]["agentCapabilities"]["loadSession"],
        true
    );

    // 2. session/new with unified multi-runtime configOptions
    let workspace_dir = TempDir::new()?;
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {
                "cwd": workspace_dir.path().to_str().ok_or("utf8")?,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let new_resp = read_json(&mut client_reader).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();
    let config_options = new_resp["result"]["configOptions"]
        .as_array()
        .ok_or("missing configOptions")?;
    assert_eq!(config_options.len(), 2);
    assert_eq!(config_options[0]["id"], "model");
    assert_eq!(config_options[0]["currentValue"], "codex:gpt-5.3-codex");
    assert_eq!(config_options[1]["id"], "reasoning");
    assert_eq!(config_options[1]["currentValue"], "low");

    // 3. session/prompt on Codex (with secret redaction)
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "hello tok_secret_never_leak"}]
            }
        }),
    )
    .await?;
    let chunk1 = read_json(&mut client_reader).await?;
    assert_eq!(chunk1["method"], "session/update");
    let text1 = chunk1["params"]["update"]["content"]["text"]
        .as_str()
        .ok_or("missing chunk text")?;
    assert!(text1.contains("CODEX[gpt-5.3-codex|low]"));
    assert!(!text1.contains("tok_secret_never_leak"));
    assert!(text1.contains("[REDACTED]"));
    let prompt_resp1 = read_json(&mut client_reader).await?;
    assert_eq!(prompt_resp1["id"], 3);
    assert_eq!(prompt_resp1["result"]["stopReason"], "end_turn");

    // 4. Reject invalid config option (-32602)
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/set_config_option",
            "params": {
                "sessionId": session_id,
                "configId": "model",
                "value": "nonexistent:model"
            }
        }),
    )
    .await?;
    let err_resp = read_json(&mut client_reader).await?;
    assert_eq!(err_resp["id"], 4);
    assert_eq!(err_resp["error"]["code"], -32602);

    // 5. Switch to Antigravity in the same logical session
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/set_config_option",
            "params": {
                "sessionId": session_id,
                "configId": "model",
                "value": "antigravity:gemini-3-pro"
            }
        }),
    )
    .await?;
    let cfg_update = read_json(&mut client_reader).await?;
    assert_eq!(cfg_update["method"], "session/update");
    assert_eq!(
        cfg_update["params"]["update"]["sessionUpdate"],
        "config_option_update"
    );
    let set_resp = read_json(&mut client_reader).await?;
    assert_eq!(set_resp["id"], 5);
    assert_eq!(
        set_resp["result"]["configOptions"][0]["currentValue"],
        "antigravity:gemini-3-pro"
    );
    assert_eq!(
        set_resp["result"]["configOptions"][1]["currentValue"],
        "deep"
    );

    // 6. session/prompt on Antigravity
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "continue task"}]
            }
        }),
    )
    .await?;
    let chunk2 = read_json(&mut client_reader).await?;
    let text2 = chunk2["params"]["update"]["content"]["text"]
        .as_str()
        .ok_or("missing agy chunk")?;
    assert!(text2.contains("AGY[gemini-3-pro|deep]: continue task"));
    let prompt_resp2 = read_json(&mut client_reader).await?;
    assert_eq!(prompt_resp2["id"], 6);
    assert_eq!(prompt_resp2["result"]["stopReason"], "end_turn");

    // 7. session/load replays observable history before responding
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/load",
            "params": {
                "sessionId": session_id,
                "cwd": workspace_dir.path().to_str().ok_or("utf8")?,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let mut replayed = 0usize;
    loop {
        let frame = read_json(&mut client_reader).await?;
        if frame.get("method").and_then(Value::as_str) == Some("session/update") {
            replayed += 1;
            continue;
        }
        assert_eq!(frame["id"], 7);
        assert!(frame["result"]["configOptions"].is_array());
        break;
    }
    assert_eq!(replayed, 4);

    // 8. EOF triggers clean shutdown of all supervised runtimes
    drop(client_to_srv);
    server_task.await??;
    assert_eq!(codex.shutdown_calls.load(Ordering::SeqCst), 1);
    assert_eq!(agy.shutdown_calls.load(Ordering::SeqCst), 1);
    Ok(())
}

#[tokio::test]
async fn session_cancel_propagates_concurrently_to_active_turn()
-> Result<(), Box<dyn std::error::Error>> {
    let mut slow = MockRuntimeAdapter::new(
        "codex",
        "OpenAI",
        "gpt-5.3-codex",
        "GPT-5.3 Codex",
        vec![],
        "SLOW",
    )?;
    slow.wait_for_cancel = true;
    let slow = Arc::new(slow);

    let store = AsyncSqliteStore::open_in_memory().await?;
    let registry = AgentRegistry::with_adapters(
        vec![Arc::clone(&slow) as Arc<dyn RuntimeAdapter>],
        300,
        Some(store.clone()),
    );
    let redactor = SecretRedactor::new();
    let tracer = WireTracer::new(false, 4096, redactor.clone())?;
    let server = AcpServer::new(Nex0Config::default(), store, registry, redactor, tracer);

    let (mut client_to_srv, srv_from_client) = tokio::io::duplex(64 * 1024);
    let (srv_to_client, client_from_srv) = tokio::io::duplex(64 * 1024);
    let mut client_reader = BufReader::new(client_from_srv);

    let server_task = tokio::spawn(async move {
        server
            .serve_io(BufReader::new(srv_from_client), srv_to_client)
            .await
    });

    let workspace_dir = TempDir::new()?;
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": {
                "cwd": workspace_dir.path().to_str().ok_or("utf8")?,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let new_resp = read_json(&mut client_reader).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "long running task"}]
            }
        }),
    )
    .await?;

    // Give the spawned turn task a brief slice to register as active, then cancel.
    tokio::time::sleep(Duration::from_millis(40)).await;
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": session_id }
        }),
    )
    .await?;

    let prompt_resp = read_json(&mut client_reader).await?;
    assert_eq!(prompt_resp["id"], 2);
    assert_eq!(prompt_resp["result"]["stopReason"], "cancelled");
    assert_eq!(slow.cancel_calls.load(Ordering::SeqCst), 1);

    drop(client_to_srv);
    server_task.await??;
    assert_eq!(slow.shutdown_calls.load(Ordering::SeqCst), 1);
    Ok(())
}

#[tokio::test]
async fn oversized_frame_is_rejected_without_breaking_connection()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = Nex0Config {
        limits: PayloadLimits {
            max_message_bytes: 512,
            max_tool_output_bytes: 1024,
            max_trace_line_bytes: 512,
        },
        ..Nex0Config::default()
    };
    let store = AsyncSqliteStore::open_in_memory().await?;
    let registry = AgentRegistry::with_adapters(vec![], 300, Some(store.clone()));
    let redactor = SecretRedactor::new();
    let tracer = WireTracer::new(false, 512, redactor.clone())?;
    let server = AcpServer::new(cfg, store, registry, redactor, tracer);

    let (mut client_to_srv, srv_from_client) = tokio::io::duplex(64 * 1024);
    let (srv_to_client, client_from_srv) = tokio::io::duplex(64 * 1024);
    let mut client_reader = BufReader::new(client_from_srv);

    let server_task = tokio::spawn(async move {
        server
            .serve_io(BufReader::new(srv_from_client), srv_to_client)
            .await
    });

    // Send an oversized 700-byte frame (> 512 limit).
    let huge = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"{}\"}}\n",
        "x".repeat(660)
    );
    client_to_srv.write_all(huge.as_bytes()).await?;
    client_to_srv.flush().await?;

    let err_resp = read_json(&mut client_reader).await?;
    assert_eq!(err_resp["error"]["code"], -32602);

    // Subsequent valid request still succeeds on the same stream.
    send_json(
        &mut client_to_srv,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": { "protocolVersion": 1 }
        }),
    )
    .await?;
    let ok_resp = read_json(&mut client_reader).await?;
    assert_eq!(ok_resp["id"], 2);
    assert_eq!(ok_resp["result"]["agentInfo"]["name"], "kat0-nex0");

    drop(client_to_srv);
    server_task.await??;
    Ok(())
}
