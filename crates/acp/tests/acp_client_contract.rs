// SPDX-License-Identifier: AGPL-3.0-only

//! Stage 0 ACP client contract suite.
//!
//! Uses [`support::fake_acp_client::FakeAcpClient`] to cover the 5 real ACP
//! editor wire sequences (observed in Zed and applicable to any ACP client)
//! and to empirically probe the `agent-client-protocol = "5.7.0"` schema
//! surface before Stages 1–6 add new ACP capabilities.

mod support;

use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AvailableCommandsUpdate, ContentBlock, CurrentModeUpdate, Diff, EmbeddedResource,
    EmbeddedResourceResource, InitializeRequest, NewSessionRequest, ResourceLink, SessionUpdate,
    TextResourceContents, ToolCallContent, ToolCallLocation,
};
use kat0_nex0_acp::AcpServer;
use kat0_nex0_core::config::{AgentConfig, ClientForwardedMcpPolicy, Nex0Config, RuntimeType};
use kat0_nex0_core::mcp::scrub_inbound_acp_line_for_trace;
use kat0_nex0_core::permissions::{CanonicalWorkspaceRoot, PermissionDecision, TrustScope};
use kat0_nex0_core::redaction::{SecretRedactor, WireDirection, WireTracer};
use kat0_nex0_core::runtime::{ModeOption, ReasoningOption, RuntimeAdapter};
use kat0_nex0_core::session::{RuntimeId, SessionId};
use kat0_nex0_runtimes::AgentRegistry;
use kat0_nex0_runtimes::jsonrpc::{ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND};
use kat0_nex0_store::AsyncSqliteStore;
use secrecy::SecretString;
use serde_json::{Value, json};
use support::fake_acp_client::{
    ClientProfile, ConfigurableMockRuntime, DEFAULT_IO_TIMEOUT, FakeAcpClient, MockModelSpec,
    TestResult,
};
use tempfile::TempDir;

fn reasoning(id: &str, label: &str) -> ReasoningOption {
    ReasoningOption {
        id: id.to_owned(),
        label: label.to_owned(),
        description: None,
    }
}

fn mode(id: &str, label: &str) -> ModeOption {
    ModeOption {
        id: id.to_owned(),
        label: label.to_owned(),
        description: None,
    }
}

fn build_multi_runtime_adapters()
-> TestResult<(Arc<ConfigurableMockRuntime>, Arc<ConfigurableMockRuntime>)> {
    let codex = Arc::new(ConfigurableMockRuntime::new(
        "codex",
        "OpenAI",
        vec![
            MockModelSpec {
                model_id: "gpt-5.3-codex",
                display_name: "GPT-5.3 Codex",
                reasoning: vec![reasoning("low", "Low"), reasoning("high", "High")],
            },
            MockModelSpec {
                model_id: "gpt-5.4",
                display_name: "GPT-5.4",
                reasoning: vec![reasoning("medium", "Medium"), reasoning("xhigh", "XHigh")],
            },
        ],
        vec![mode("default", "Default"), mode("plan", "Plan")],
        Some("default"),
        "CODEX",
    )?);

    let agy = Arc::new(ConfigurableMockRuntime::new(
        "antigravity",
        "Google",
        vec![MockModelSpec {
            model_id: "gemini-3-pro",
            display_name: "Gemini 3 Pro",
            reasoning: vec![reasoning("deep", "Deep"), reasoning("fast", "Fast")],
        }],
        vec![
            mode("default", "Default"),
            mode("accept-edits", "Accept Edits"),
            mode("plan", "Plan"),
        ],
        Some("default"),
        "AGY",
    )?);

    Ok((codex, agy))
}

async fn build_test_server(
    config: Nex0Config,
    store: AsyncSqliteStore,
    adapters: Vec<Arc<dyn RuntimeAdapter>>,
    redactor: SecretRedactor,
    trace_enabled: bool,
) -> TestResult<AcpServer> {
    let registry = AgentRegistry::with_adapters(adapters, 300, Some(store.clone()));
    let tracer = WireTracer::new(trace_enabled, 4096, redactor.clone())?;
    Ok(AcpServer::new(config, store, registry, redactor, tracer))
}

fn extract_config_value<'a>(resp: &'a Value, config_id: &str) -> Option<&'a str> {
    resp.get("result")
        .and_then(|r| r.get("configOptions"))
        .and_then(Value::as_array)?
        .iter()
        .find(|opt| opt.get("id").and_then(Value::as_str) == Some(config_id))
        .and_then(|opt| opt.get("currentValue"))
        .and_then(Value::as_str)
}

#[tokio::test]
async fn acp_client_handshake_minimal_and_full_profiles_and_permission_mediation() -> TestResult<()>
{
    // 1. Minimal ACP v1 handshake degrades cleanly.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let store = AsyncSqliteStore::open_in_memory().await?;
        let server = build_test_server(
            Nex0Config::default(),
            store,
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::MinimalV1);
        let init = client.initialize().await?;
        assert_eq!(init["result"]["protocolVersion"], 1);
        assert_eq!(init["result"]["agentInfo"]["name"], "kat0-nex0");
        assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
        assert_eq!(
            init["result"]["agentCapabilities"]["promptCapabilities"]["image"],
            true
        );
        assert_eq!(client.traffic().outbound_frames.len(), 1);
        assert_eq!(client.traffic().inbound_frames.len(), 1);
        client.close_and_join().await?;
        assert_eq!(codex.shutdown_calls(), 1);
    }

    // 2. Full ACP v1 profile handshake + bidirectional permission mediation via responder.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let workspace = TempDir::new()?;
        let target_file = workspace.path().join("demo.rs");
        codex
            .set_trigger_permission_path(Some(target_file.to_str().ok_or("utf8 path")?.to_owned()));

        let store = AsyncSqliteStore::open_in_memory().await?;
        let server = build_test_server(
            Nex0Config::default(),
            store,
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1)
            .with_server_request_responder(Box::new(|method, params| match method {
                "session/request_permission" => {
                    let option_id = params
                        .get("options")
                        .and_then(Value::as_array)
                        .and_then(|opts| opts.first())
                        .and_then(|opt| opt.get("optionId"))
                        .and_then(Value::as_str)
                        .unwrap_or("allow_once");
                    Ok(json!({
                        "outcome": {
                            "outcome": "selected",
                            "optionId": option_id
                        }
                    }))
                }
                other => Err((-32601, format!("unexpected server method '{other}'"))),
            }));

        let init = client.initialize().await?;
        assert_eq!(init["result"]["protocolVersion"], 1);

        let new_resp = client.session_new(workspace.path(), json!([])).await?;
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .ok_or("missing sessionId")?
            .to_owned();

        let prompt_id = client
            .send_request_raw(
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "write demo.rs"}]
                }),
            )
            .await?;
        let (prompt_resp, _updates) = client
            .read_until_response(prompt_id, DEFAULT_IO_TIMEOUT)
            .await?;
        assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");
        assert!(
            client
                .traffic()
                .server_requests
                .iter()
                .any(|req| req["method"] == "session/request_permission"),
            "expected bidirectional session/request_permission round-trip"
        );
        client.close_and_join().await?;
    }

    Ok(())
}

/// Real ACP client sequence S1: rapid burst of `session/set_config_option` calls
/// right after `session/new` to apply `default_config_options`, mixing valid
/// cross-runtime dependent options with obsolete/invalid defaults.
#[tokio::test]
async fn acp_sequence_s1_default_config_options_burst_after_session_new() -> TestResult<()> {
    let (codex, agy) = build_multi_runtime_adapters()?;
    let store = AsyncSqliteStore::open_in_memory().await?;
    let server = build_test_server(
        Nex0Config::default(),
        store,
        vec![
            Arc::clone(&codex) as Arc<dyn RuntimeAdapter>,
            Arc::clone(&agy) as Arc<dyn RuntimeAdapter>,
        ],
        SecretRedactor::new(),
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    // Burst 1: valid cross-runtime switch updates dependent reasoning + mode catalogs.
    let (r1, _n1) = client
        .set_config_option(&session_id, "model", "antigravity:gemini-3-pro")
        .await?;
    assert_eq!(
        extract_config_value(&r1, "model"),
        Some("antigravity:gemini-3-pro")
    );
    assert_eq!(extract_config_value(&r1, "reasoning"), Some("deep"));
    assert_eq!(extract_config_value(&r1, "mode"), Some("default"));

    // Burst 2: dependent reasoning + mode switches immediately follow.
    let (r2, _n2) = client
        .set_config_option(&session_id, "reasoning", "fast")
        .await?;
    assert_eq!(extract_config_value(&r2, "reasoning"), Some("fast"));

    let (r3, _n3) = client
        .set_config_option(&session_id, "mode", "plan")
        .await?;
    assert_eq!(extract_config_value(&r3, "mode"), Some("plan"));

    // Burst 3: obsolete / invalid defaults must return bounded JSON-RPC errors
    // without corrupting the valid active selection.
    let (err_model, _) = client
        .set_config_option(&session_id, "model", "codex:removed-legacy-model")
        .await?;
    assert_eq!(err_model["error"]["code"], ERR_INVALID_PARAMS);

    let (err_reasoning, _) = client
        .set_config_option(&session_id, "reasoning", "high")
        .await?;
    assert_eq!(err_reasoning["error"]["code"], ERR_INVALID_PARAMS);

    let (err_unknown, _) = client
        .set_config_option(&session_id, "unknown_option", "true")
        .await?;
    assert_eq!(err_unknown["error"]["code"], ERR_INVALID_PARAMS);

    // Follow-up prompt executes cleanly on the surviving Antigravity selection.
    let prompt_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "confirm burst selection"}]
            }),
        )
        .await?;
    let (prompt_resp, _updates) = client
        .read_until_response(prompt_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");

    let recorded = agy.recorded_prompts();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].model_id, "gemini-3-pro");
    assert_eq!(recorded[0].reasoning.as_deref(), Some("fast"));
    assert_eq!(recorded[0].mode.as_deref(), Some("plan"));
    assert_eq!(recorded[0].prompt, "confirm burst selection");

    client.close_and_join().await?;
    Ok(())
}

/// Real ACP client sequence S2 ("Send now"): `session/cancel` followed immediately
/// by `session/prompt` before the cancelling turn has finished releasing
/// `turn_in_progress`.
///
/// Establishes the Stage 0 baseline (deterministic `ERR_INVALID_PARAMS` while
/// the prior turn is still draining + conservative checkpoint). Stage 4 Item 17
/// will upgrade this contract to a bounded wait-for-drain acceptance path.
#[tokio::test]
async fn acp_sequence_s2_send_now_cancel_followed_immediately_by_prompt_baseline() -> TestResult<()>
{
    let (codex, _agy) = build_multi_runtime_adapters()?;
    codex.set_block_until_released(true);
    let turn_started = codex.turn_started_notify();

    let store = AsyncSqliteStore::open_in_memory().await?;
    let server = build_test_server(
        Nex0Config::default(),
        store.clone(),
        vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
        SecretRedactor::new(),
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    // Start Turn 1 and wait deterministically until the runtime is inside `run_turn`.
    let turn1_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "long running turn 1"}]
            }),
        )
        .await?;
    tokio::time::timeout(DEFAULT_IO_TIMEOUT, turn_started.notified()).await?;

    // "Send now": cancel Turn 1 and immediately dispatch Turn 2 before Turn 1 drains.
    client
        .send_notification("session/cancel", json!({ "sessionId": session_id }))
        .await?;
    let turn2_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "urgent follow-up turn 2"}]
            }),
        )
        .await?;

    // Stage 0 baseline: Turn 2 is rejected while Turn 1 still holds `turn_in_progress`.
    let (turn2_resp, _) = client
        .read_until_response(turn2_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(turn2_resp["error"]["code"], ERR_INVALID_PARAMS);

    // Release Turn 1 so cancellation completes cleanly.
    codex.release_cancelled_turn();
    let (turn1_resp, _) = client
        .read_until_response(turn1_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(turn1_resp["result"]["stopReason"], "cancelled");
    assert_eq!(codex.cancel_calls(), 1);

    // Checkpoint must remain conservative (None) after a cancelled turn.
    let checkpoint = store
        .get_checkpoint(SessionId::new(&session_id)?, RuntimeId::new("codex")?)
        .await?;
    assert!(
        checkpoint.is_none(),
        "cancelled turn must never advance SQLite checkpoint"
    );

    // Once drained, a subsequent prompt succeeds cleanly.
    codex.set_block_until_released(false);
    let turn3_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "post-cancel recovery turn"}]
            }),
        )
        .await?;
    let (turn3_resp, _) = client
        .read_until_response(turn3_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(turn3_resp["result"]["stopReason"], "end_turn");

    client.close_and_join().await?;
    Ok(())
}

/// Real ACP client sequence S3: opening and cycling across many sessions over a
/// single connection, verifying `session/load` isolation and establishing the
/// baseline before `session/close` is implemented in Stage 5 Item 19.
#[tokio::test]
async fn acp_sequence_s3_open_many_sessions_lifecycle_baseline() -> TestResult<()> {
    const SESSION_COUNT: usize = 24;

    let (codex, _agy) = build_multi_runtime_adapters()?;
    let store = AsyncSqliteStore::open_in_memory().await?;
    let server = build_test_server(
        Nex0Config::default(),
        store.clone(),
        vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
        SecretRedactor::new(),
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let mut created_ids = Vec::with_capacity(SESSION_COUNT);
    for idx in 0..SESSION_COUNT {
        let resp = client.session_new(workspace.path(), json!([])).await?;
        let sid = resp["result"]["sessionId"]
            .as_str()
            .ok_or("missing sessionId")?
            .to_owned();
        if idx % 8 == 0 {
            let pid = client
                .send_request_raw(
                    "session/prompt",
                    json!({
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": format!("session #{idx} ping")}]
                    }),
                )
                .await?;
            let (prompt_resp, _) = client.read_until_response(pid, DEFAULT_IO_TIMEOUT).await?;
            assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");
        }
        created_ids.push(sid);
    }

    assert_eq!(created_ids.len(), SESSION_COUNT);
    assert_eq!(store.list_sessions().await?.len(), SESSION_COUNT);

    // `session/load` replays only the target session's observable events.
    let (load_resp, replayed) = client
        .session_load(&created_ids[0], workspace.path(), json!([]))
        .await?;
    assert!(load_resp["result"]["configOptions"].is_array());
    assert!(
        replayed.len() >= 2,
        "expected user prompt + assistant reply replay for session #0"
    );

    // Stage 0 baseline: `session/close` is not yet implemented (added in Stage 5 Item 19).
    let close_id = client
        .send_request_raw("session/close", json!({ "sessionId": created_ids[0] }))
        .await?;
    let (close_resp, _) = client
        .read_until_response(close_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(close_resp["error"]["code"], ERR_METHOD_NOT_FOUND);

    client.close_and_join().await?;
    Ok(())
}

/// Real ACP client sequence S4: client forwards project `mcpServers` with
/// sensitive `env` and `headers` in `session/new` and `session/load`.
///
/// Verifies zero leakage into JSON-RPC responses and zero leakage across the
/// entire on-disk SQLite database/WAL, and asserts `WireTracer` redaction of
/// registered secrets while documenting Stage 1 Item 4's inbound scrubbing goal.
#[tokio::test]
async fn acp_sequence_s4_mcp_servers_secret_sentinels_never_leak_to_store_or_responses()
-> TestResult<()> {
    const ENV_SENTINEL: &str = "sk_client_env_sentinel_9f8e7d6c5b4a";
    const HEADER_SENTINEL: &str = "tok_client_hdr_sentinel_1a2b3c4d5e6f";
    const REGISTERED_SENTINEL: &str = "tok_registered_broker_sentinel_55aa";

    let db_dir = TempDir::new()?;
    let db_path = db_dir.path().join("s4-redaction.db");
    let store = AsyncSqliteStore::open(&db_path).await?;

    let (codex, _agy) = build_multi_runtime_adapters()?;
    let mut redactor = SecretRedactor::new();
    redactor.register(SecretString::from(REGISTERED_SENTINEL.to_owned()));
    let tracer_check = WireTracer::new(true, 4096, redactor.clone())?;

    let server = build_test_server(
        Nex0Config::default(),
        store.clone(),
        vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
        redactor,
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let forwarded_mcp = json!([
        {
            "name": "client-local-stdio",
            "command": "/usr/bin/env",
            "args": ["mcp-demo"],
            "env": [
                { "name": "CLIENT_API_KEY", "value": ENV_SENTINEL },
                { "name": "BROKER_TOKEN", "value": REGISTERED_SENTINEL }
            ]
        },
        {
            "type": "http",
            "name": "client-http-mcp",
            "url": "http://127.0.0.1:9999/mcp",
            "headers": [
                { "name": "Authorization", "value": format!("Bearer {HEADER_SENTINEL}") }
            ]
        }
    ]);

    let new_resp = client
        .session_new(workspace.path(), forwarded_mcp.clone())
        .await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    let (_load_resp, _replayed) = client
        .session_load(&session_id, workspace.path(), forwarded_mcp.clone())
        .await?;

    // 1. Inbound scrubber + WireTracer strictly mask ALL client env/headers and registered secrets.
    let inbound_frame = json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "session/new",
        "params": {
            "cwd": workspace.path().to_str().ok_or("utf8")?,
            "mcpServers": forwarded_mcp
        }
    });
    let raw_inbound = inbound_frame.to_string();
    let scrubbed = scrub_inbound_acp_line_for_trace(&raw_inbound);
    let traced = tracer_check
        .format_frame("acp", WireDirection::Inbound, &scrubbed)
        .ok_or("enabled tracer must format frame")?;
    assert!(!traced.contains(ENV_SENTINEL));
    assert!(!traced.contains(HEADER_SENTINEL));
    assert!(!traced.contains(REGISTERED_SENTINEL));
    assert!(traced.contains("[REDACTED]"));

    // 2. None of the sentinels may ever appear in any server response or notification.
    for frame in &client.traffic().inbound_frames {
        let serialized = frame.to_string();
        assert!(!serialized.contains(ENV_SENTINEL));
        assert!(!serialized.contains(HEADER_SENTINEL));
        assert!(!serialized.contains(REGISTERED_SENTINEL));
    }

    client.close_and_join().await?;
    drop(store);

    // 3. Scan the persisted SQLite database + WAL/SHM bytes for zero sentinel leakage.
    for suffix in ["", "-wal", "-shm"] {
        let candidate = db_dir.path().join(format!("s4-redaction.db{suffix}"));
        if candidate.exists() {
            let raw = std::fs::read(&candidate)?;
            let text = String::from_utf8_lossy(&raw);
            assert!(
                !text.contains(ENV_SENTINEL),
                "env sentinel leaked into {}",
                candidate.display()
            );
            assert!(
                !text.contains(HEADER_SENTINEL),
                "header sentinel leaked into {}",
                candidate.display()
            );
            assert!(
                !text.contains(REGISTERED_SENTINEL),
                "registered sentinel leaked into {}",
                candidate.display()
            );
        }
    }

    Ok(())
}

/// Real ACP client sequence S5: client drops `stdin` (`EOF`) mid-turn while a
/// real supervised ACP child process has spawned a background grandchild in its
/// process group. Verifies zero orphaned child or grandchild processes remain.
#[cfg(unix)]
#[tokio::test]
async fn acp_sequence_s5_eof_mid_turn_terminates_real_child_process_group() -> TestResult<()> {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new()?;
    let pid_file = tmp.path().join("child_and_grandchild.pids");
    let script_path = tmp.path().join("mock_hang_acp_child.sh");

    let script = format!(
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "mock-acp-hang 1.0.0"
  exit 0
fi

PID_FILE="{pid_file}"

while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"native-hang-1","configOptions":[{{"id":"model","name":"Model","category":"model","type":"select","currentValue":"gemini-3-pro","options":[{{"value":"gemini-3-pro","name":"Gemini 3 Pro"}}]}}],"models":{{"currentModelId":"gemini-3-pro","availableModels":[{{"modelId":"gemini-3-pro","name":"Gemini 3 Pro"}}]}} }}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      sleep 60 &
      GRANDCHILD_PID=$!
      printf '%s %s\n' "$$" "$GRANDCHILD_PID" > "$PID_FILE"
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"native-hang-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"mid-turn-live"}}}}}}}}\n'
      wait "$GRANDCHILD_PID"
      ;;
  esac
done
"#,
        pid_file = pid_file.display()
    );

    {
        std::fs::write(&script_path, script)?;
        let mut perms = std::fs::metadata(&script_path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms)?;
    }

    let mut cfg = Nex0Config::default();
    cfg.agents.clear();
    cfg.orchestrator.default_agent = "antigravity".to_owned();
    cfg.agents.insert(
        "antigravity".to_owned(),
        AgentConfig {
            runtime_type: RuntimeType::Acp,
            command: script_path.to_str().ok_or("utf8 script path")?.to_owned(),
            args: vec!["acp".to_owned()],
            enabled: true,
            discover_models: true,
        },
    );

    let store = AsyncSqliteStore::open_in_memory().await?;
    let redactor = SecretRedactor::new();
    let tracer = WireTracer::new(false, 4096, redactor.clone())?;
    let registry = AgentRegistry::from_config(&cfg, tracer.clone(), Some(store.clone()))?;
    let server = AcpServer::new(cfg, store, registry, redactor, tracer);

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    // Fire prompt and wait deterministically for the child's live streaming chunk.
    let _prompt_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "trigger mid-turn hang"}]
            }),
        )
        .await?;

    let mut saw_live_chunk = false;
    for _ in 0..8 {
        let frame = client.read_next_frame(DEFAULT_IO_TIMEOUT).await?;
        if frame["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
            && frame["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|t| t.contains("mid-turn-live"))
        {
            saw_live_chunk = true;
            break;
        }
    }
    assert!(saw_live_chunk, "expected live chunk confirming active turn");

    // Read child + grandchild PIDs written before the live chunk was emitted.
    let pid_text = std::fs::read_to_string(&pid_file)?;
    let pids: Vec<i32> = pid_text
        .split_whitespace()
        .map(str::parse::<i32>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(pids.len(), 2, "expected child and grandchild PIDs");

    // Abruptly close stdin (EOF) while the turn is mid-flight.
    client.close_and_join().await?;

    // Verify neither child nor grandchild remains alive (bounded reap check).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        let any_alive = pids.iter().any(|pid| process_is_alive(*pid));
        if !any_alive {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "orphaned child/grandchild process survived EOF teardown: {pids:?}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    Ok(())
}

#[cfg(unix)]
fn process_is_alive(pid: i32) -> bool {
    // On Linux PID namespaces (e.g. containers/sandboxes), a terminated
    // reparented grandchild can linger briefly in zombie (`Z`) state until PID 1
    // reaps it; `kill -0` still succeeds on zombies, so treat `Z`/`X` as dead.
    #[cfg(target_os = "linux")]
    if let Ok(status_text) = std::fs::read_to_string(format!("/proc/{pid}/status")) {
        for line in status_text.lines() {
            if let Some(rest) = line.strip_prefix("State:") {
                let state_char = rest.trim_start().chars().next();
                if matches!(state_char, Some('Z' | 'X' | 'x')) {
                    return false;
                }
            }
        }
    }

    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Empirical probe verifying the exact ACP v1 schema surface already available
/// in `agent-client-protocol = "5.7.0"` (`agent-client-protocol-schema = "1.23.1"`),
/// confirming what Stages 1–4 can use directly before the Stage 5 bump to `5.8.x`.
#[test]
fn acp_5_7_schema_surface_empirical_probe() -> TestResult<()> {
    // 1. InitializeRequest parses full `clientCapabilities`, `clientInfo`, and `_meta`.
    let init_req: InitializeRequest =
        serde_json::from_value(ClientProfile::FullV1.initialize_params())?;
    assert_eq!(init_req.protocol_version, ProtocolVersion::V1);
    assert!(init_req.client_capabilities.fs.read_text_file);
    assert!(init_req.client_capabilities.fs.write_text_file);
    assert!(init_req.client_capabilities.terminal);
    assert_eq!(
        init_req.client_info.as_ref().map(|info| info.name.as_str()),
        Some("acp-fake-client")
    );
    assert_eq!(
        init_req
            .client_capabilities
            .meta
            .as_ref()
            .and_then(|m| m.get("terminal_output"))
            .and_then(Value::as_bool),
        Some(true)
    );

    // 2. ContentBlock::{Resource, ResourceLink} exist in 5.7.0 (Stage 2 Item 5).
    let resource_block = ContentBlock::Resource(EmbeddedResource::new(
        EmbeddedResourceResource::TextResourceContents(TextResourceContents::new(
            "fn main() {}",
            "file:///workspace/src/main.rs",
        )),
    ));
    let link_block = ContentBlock::ResourceLink(ResourceLink::new(
        "main.rs",
        "file:///workspace/src/main.rs",
    ));
    assert_eq!(serde_json::to_value(&resource_block)?["type"], "resource");
    assert_eq!(serde_json::to_value(&link_block)?["type"], "resource_link");

    // 3. CurrentModeUpdate, AvailableCommandsUpdate, Diff, and ToolCallLocation exist in 5.7.0.
    let mode_update = SessionUpdate::CurrentModeUpdate(CurrentModeUpdate::new("plan"));
    assert_eq!(
        serde_json::to_value(&mode_update)?["sessionUpdate"],
        "current_mode_update"
    );

    let cmds_update = SessionUpdate::AvailableCommandsUpdate(AvailableCommandsUpdate::new(vec![]));
    assert_eq!(
        serde_json::to_value(&cmds_update)?["sessionUpdate"],
        "available_commands_update"
    );

    let diff_content = ToolCallContent::Diff(
        Diff::new("/workspace/src/lib.rs", "pub fn a() {}\n").old_text("fn a() {}\n"),
    );
    assert_eq!(serde_json::to_value(&diff_content)?["type"], "diff");

    let loc = ToolCallLocation::new("/workspace/src/lib.rs").line(42);
    assert_eq!(serde_json::to_value(&loc)?["line"], 42);

    // 4. NewSessionRequest preserves client-forwarded `mcpServers` entries.
    let new_req: NewSessionRequest = serde_json::from_value(json!({
        "cwd": "/workspace",
        "mcpServers": [
            {
                "name": "demo-stdio",
                "command": "/usr/bin/env",
                "args": [],
                "env": []
            }
        ]
    }))?;
    assert_eq!(new_req.mcp_servers.len(), 1);

    Ok(())
}

/// Stage 1 Item 1: `initialize` negotiates `NegotiatedClientCapabilities`,
/// advertises `agentCapabilities._meta.nex0.workspaceRevoke = 1`, does NOT
/// advertise `mcpCapabilities.http`, and adapts notice emission between
/// `FullV1` and `MinimalV1` clients.
#[tokio::test]
async fn stage1_initialize_negotiates_capabilities_and_advertises_nex0_meta() -> TestResult<()> {
    let forwarded = json!([
        {
            "name": "client-stdio-demo",
            "command": "/usr/bin/env",
            "args": ["demo"],
            "env": [{ "name": "SECRET", "value": "sk_never_expose_in_notice" }]
        }
    ]);

    // 1. FullV1 client negotiates `session.notices` -> receives structured `notice` update.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let store = AsyncSqliteStore::open_in_memory().await?;
        let server = build_test_server(
            Nex0Config::default(),
            store.clone(),
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
        let init = client.initialize().await?;
        assert_eq!(
            init["result"]["agentCapabilities"]["_meta"]["nex0"]["workspaceRevoke"],
            1
        );
        assert_ne!(
            init["result"]["agentCapabilities"]["mcpCapabilities"]["http"],
            json!(true),
            "must never advertise mcpCapabilities.http without secure header handling"
        );

        let workspace = TempDir::new()?;
        let new_resp = client
            .session_new(workspace.path(), forwarded.clone())
            .await?;
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .ok_or("missing sessionId")?
            .to_owned();

        // Post-response structured notice arrives after session/new response.
        let notice = client.read_next_frame(DEFAULT_IO_TIMEOUT).await?;
        assert_eq!(notice["method"], "session/update");
        assert_eq!(notice["params"]["sessionId"], session_id);
        assert_eq!(notice["params"]["update"]["sessionUpdate"], "notice");
        assert_eq!(notice["params"]["update"]["severity"], "info");
        let desc = notice["params"]["update"]["description"]
            .as_str()
            .ok_or("missing notice description")?;
        assert!(desc.contains("client-stdio-demo"));
        assert!(!desc.contains("sk_never_expose_in_notice"));

        // Ephemeral notices must never pollute SQLite `session_events`.
        assert!(
            store
                .list_events_after(SessionId::new(&session_id)?, None)
                .await?
                .is_empty()
        );
        client.close_and_join().await?;
    }

    // 2. MinimalV1 client does not advertise `session.notices` -> degrades to `agent_thought_chunk`.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let store = AsyncSqliteStore::open_in_memory().await?;
        let server = build_test_server(
            Nex0Config::default(),
            store,
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::MinimalV1);
        let _init = client.initialize().await?;
        let workspace = TempDir::new()?;
        let _new_resp = client.session_new(workspace.path(), forwarded).await?;

        let fallback = client.read_next_frame(DEFAULT_IO_TIMEOUT).await?;
        assert_eq!(fallback["method"], "session/update");
        assert_eq!(
            fallback["params"]["update"]["sessionUpdate"],
            "agent_thought_chunk"
        );
        let text = fallback["params"]["update"]["content"]["text"]
            .as_str()
            .ok_or("missing fallback text")?;
        assert!(text.contains("client-stdio-demo"));
        assert!(!text.contains("sk_never_expose_in_notice"));
        client.close_and_join().await?;
    }

    Ok(())
}

/// Stage 1 Item 2: `_nex0/workspace/revoke` (and deprecated alias), `_meta.traceparent`
/// extraction without forwarding `_meta.baggage`, and `current_mode_update` emission
/// alongside `config_option_update`.
#[tokio::test]
async fn stage1_underscore_revoke_extension_traceparent_and_current_mode_update() -> TestResult<()>
{
    const TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    let (codex, agy) = build_multi_runtime_adapters()?;
    let store = AsyncSqliteStore::open_in_memory().await?;
    let server = build_test_server(
        Nex0Config::default(),
        store.clone(),
        vec![
            Arc::clone(&codex) as Arc<dyn RuntimeAdapter>,
            Arc::clone(&agy) as Arc<dyn RuntimeAdapter>,
        ],
        SecretRedactor::new(),
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let canon = CanonicalWorkspaceRoot::new(
        std::fs::canonicalize(workspace.path())?
            .to_str()
            .ok_or("utf8")?,
    )?;
    store
        .set_workspace_trust(canon.clone(), TrustScope::Persistent, 1_700_000_000_000)
        .await?;

    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    // 1. Switching mode via `session/set_config_option` emits both `config_option_update` and `current_mode_update`.
    let (_resp, notifs) = client
        .set_config_option(&session_id, "mode", "plan")
        .await?;
    assert!(
        notifs
            .iter()
            .any(|n| n["params"]["update"]["sessionUpdate"] == "config_option_update")
    );
    assert!(notifs.iter().any(|n| {
        n["params"]["update"]["sessionUpdate"] == "current_mode_update"
            && n["params"]["update"]["currentModeId"] == "plan"
    }));

    // 2. Switching mode via legacy `session/set_mode` also emits `current_mode_update`.
    let set_mode_id = client
        .send_request_raw(
            "session/set_mode",
            json!({ "sessionId": session_id, "modeId": "default" }),
        )
        .await?;
    let (_mode_resp, mode_notifs) = client
        .read_until_response(set_mode_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert!(mode_notifs.iter().any(|n| {
        n["params"]["update"]["sessionUpdate"] == "current_mode_update"
            && n["params"]["update"]["currentModeId"] == "default"
    }));

    // 3. `_meta.traceparent` propagates to `PromptInput`, while `_meta.baggage` is discarded.
    let prompt_id = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "trace me"}],
                "_meta": {
                    "traceparent": TRACEPARENT,
                    "baggage": "user_secret=must_not_propagate"
                }
            }),
        )
        .await?;
    let (prompt_resp, _) = client
        .read_until_response(prompt_id, DEFAULT_IO_TIMEOUT)
        .await?;
    assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");
    let recorded = codex.recorded_prompts();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].traceparent.as_deref(), Some(TRACEPARENT));

    // 4. Canonical `_nex0/workspace/revoke` revokes persisted workspace trust.
    client
        .send_notification(
            "_nex0/workspace/revoke",
            json!({ "workspaceRoot": canon.as_str() }),
        )
        .await?;
    // Follow up with a sync request so the notification is guaranteed to be processed first.
    let _ = client
        .set_config_option(&session_id, "mode", "plan")
        .await?;
    assert!(store.get_workspace_trust(canon.clone()).await?.is_none());

    // 5. Deprecated alias `nex0/workspace/revoke` still works cleanly during transition.
    store
        .set_workspace_trust(canon.clone(), TrustScope::Persistent, 1_700_000_000_001)
        .await?;
    client
        .send_notification(
            "nex0/workspace/revoke",
            json!({ "workspaceRoot": canon.as_str() }),
        )
        .await?;
    let _ = client
        .set_config_option(&session_id, "mode", "default")
        .await?;
    assert!(store.get_workspace_trust(canon.clone()).await?.is_none());

    let audits = store.list_permission_audit(Some(canon), 10).await?;
    let revoke_count = audits
        .iter()
        .filter(|a| a.action == "workspace_hot_revoke")
        .count();
    assert!(revoke_count >= 2, "expected audit entries for both revokes");

    client.close_and_join().await?;
    Ok(())
}

/// Stage 1 Item 2 (wire check): `AntigravityAcpAdapter` forwards `_meta.traceparent`
/// to the child ACP runtime without forwarding `_meta.baggage`.
#[cfg(unix)]
#[tokio::test]
async fn stage1_traceparent_propagates_over_stdio_to_acp_child_without_baggage() -> TestResult<()> {
    use std::os::unix::fs::PermissionsExt;

    const TRACEPARENT: &str = "00-11223344556677889900aabbccddeeff-0123456789abcdef-01";
    const BAGGAGE_SECRET: &str = "baggage_secret_must_never_reach_child";

    let tmp = TempDir::new()?;
    let captured_prompt = tmp.path().join("captured_prompt.json");
    let script_path = tmp.path().join("mock_traceparent_acp_child.sh");

    let script = format!(
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "mock-acp-trace 1.0.0"
  exit 0
fi

OUT_FILE="{out_file}"

while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}\n' "$id"
      ;;
    *'"method":"session/new"'*)
      id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"sessionId":"native-trace-1","configOptions":[{{"id":"model","name":"Model","category":"model","type":"select","currentValue":"gemini-3-pro","options":[{{"value":"gemini-3-pro","name":"Gemini 3 Pro"}}]}}],"models":{{"currentModelId":"gemini-3-pro","availableModels":[{{"modelId":"gemini-3-pro","name":"Gemini 3 Pro"}}]}} }}}}\n' "$id"
      ;;
    *'"method":"session/prompt"'*)
      printf '%s\n' "$line" > "$OUT_FILE"
      id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"native-trace-1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"traced-ok"}}}}}}}}\n'
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"stopReason":"end_turn"}}}}\n' "$id"
      ;;
  esac
done
"#,
        out_file = captured_prompt.display()
    );

    {
        std::fs::write(&script_path, script)?;
        let mut perms = std::fs::metadata(&script_path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms)?;
    }

    let mut cfg = Nex0Config::default();
    cfg.agents.clear();
    cfg.orchestrator.default_agent = "antigravity".to_owned();
    cfg.agents.insert(
        "antigravity".to_owned(),
        AgentConfig {
            runtime_type: RuntimeType::Acp,
            command: script_path.to_str().ok_or("utf8 script path")?.to_owned(),
            args: vec!["acp".to_owned()],
            enabled: true,
            discover_models: true,
        },
    );

    let store = AsyncSqliteStore::open_in_memory().await?;
    let redactor = SecretRedactor::new();
    let tracer = WireTracer::new(false, 4096, redactor.clone())?;
    let registry = AgentRegistry::from_config(&cfg, tracer.clone(), Some(store.clone()))?;
    let server = AcpServer::new(cfg, store, registry, redactor, tracer);

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;

    let workspace = TempDir::new()?;
    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    let pid = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "hello traced child"}],
                "_meta": {
                    "traceparent": TRACEPARENT,
                    "baggage": BAGGAGE_SECRET
                }
            }),
        )
        .await?;
    let (prompt_resp, _) = client.read_until_response(pid, DEFAULT_IO_TIMEOUT).await?;
    assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");

    let child_frame: Value = serde_json::from_str(&std::fs::read_to_string(&captured_prompt)?)?;
    assert_eq!(child_frame["params"]["_meta"]["traceparent"], TRACEPARENT);
    assert!(child_frame["params"]["_meta"].get("baggage").is_none());
    assert!(!child_frame.to_string().contains(BAGGAGE_SECRET));

    client.close_and_join().await?;
    Ok(())
}

/// Stage 1 Item 3: `WorkspacePermissionManager` hard-denies Trojan Source bidi
/// controls (`U+202E`) without prompting, and escalates mixed-script homoglyphs
/// (`U+0430`) even on a trusted workspace with explicit `U+XXXX` warnings.
#[tokio::test]
async fn stage1_unicode_confusables_hard_deny_bidi_and_warn_homoglyphs() -> TestResult<()> {
    let (codex, _agy) = build_multi_runtime_adapters()?;
    let workspace = TempDir::new()?;
    let canon = CanonicalWorkspaceRoot::new(
        std::fs::canonicalize(workspace.path())?
            .to_str()
            .ok_or("utf8")?,
    )?;

    let store = AsyncSqliteStore::open_in_memory().await?;
    store
        .set_workspace_trust(canon.clone(), TrustScope::Persistent, 1_700_000_000_000)
        .await?;

    let server = build_test_server(
        Nex0Config::default(),
        store.clone(),
        vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
        SecretRedactor::new(),
        false,
    )
    .await?;

    let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
    let _init = client.initialize().await?;
    let new_resp = client.session_new(workspace.path(), json!([])).await?;
    let session_id = new_resp["result"]["sessionId"]
        .as_str()
        .ok_or("missing sessionId")?
        .to_owned();

    // 1. Trojan Source bidi override U+202E must be hard-denied WITHOUT prompting the user.
    let bidi_path = format!("{}/safe\u{202E}gpj.sh", canon.as_str());
    codex.set_trigger_permission_runtime_decision(PermissionDecision::Allow);
    codex.set_trigger_permission_path(Some(bidi_path));

    let pid1 = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "attempt bidi write"}]
            }),
        )
        .await?;
    let (resp1, _) = client.read_until_response(pid1, DEFAULT_IO_TIMEOUT).await?;
    assert!(
        resp1.get("error").is_some(),
        "expected hard permission denial error for bidi path, got {resp1}"
    );
    assert!(
        client.traffic().server_requests.is_empty(),
        "Trojan Source bidi control must never trigger a user approval prompt"
    );
    let audits = store.list_permission_audit(Some(canon.clone()), 10).await?;
    assert!(
        audits
            .iter()
            .any(|a| a.action.contains("unicode_confusable_denied") && a.scope == "deny"),
        "expected unicode_confusable_denied audit record, got {audits:?}"
    );

    // 2. Mixed-script Cyrillic homoglyph U+0430 inside an already-trusted workspace
    //    must escalate to `session/request_permission` displaying `U+0430`.
    let homoglyph_path = format!("{}/src/m\u{0430}in.rs", canon.as_str());
    codex.set_trigger_permission_runtime_decision(PermissionDecision::Allow);
    codex.set_trigger_permission_path(Some(homoglyph_path));

    let pid2 = client
        .send_request_raw(
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "attempt homoglyph write"}]
            }),
        )
        .await?;
    let (resp2, _) = client.read_until_response(pid2, DEFAULT_IO_TIMEOUT).await?;
    assert_eq!(resp2["result"]["stopReason"], "end_turn");

    let perm_req = client
        .traffic()
        .server_requests
        .iter()
        .find(|req| req["method"] == "session/request_permission")
        .ok_or("expected escalation prompt for mixed-script homoglyph")?;
    let title = perm_req["params"]["toolCall"]["title"]
        .as_str()
        .ok_or("missing permission title")?;
    assert!(
        title.contains("U+0430"),
        "expected explicit U+0430 warning in title, got '{title}'"
    );
    let warning = perm_req["params"]["toolCall"]["rawInput"]["unicodeWarning"]
        .as_str()
        .ok_or("missing unicodeWarning in rawInput")?;
    assert!(warning.contains("U+0430"));

    client.close_and_join().await?;
    Ok(())
}

/// Stage 1 Item 4: verifies `mcp.client_forwarded = "ignore"` emits no notice,
/// while `"import-with-consent"` emits a redacted consent notice without leaking
/// `env`/`headers` or polluting `session_events`.
#[tokio::test]
async fn stage1_client_forwarded_mcp_policies_ignore_and_import_with_consent() -> TestResult<()> {
    const SECRET_ENV: &str = "sk_stage1_policy_secret_env";
    let forwarded = json!([
        {
            "name": "workspace-tool-mcp",
            "command": "/usr/bin/env",
            "args": ["tool"],
            "env": [{ "name": "TOKEN", "value": SECRET_ENV }]
        }
    ]);

    // 1. Policy `ignore`: emits zero notice frames after `session/new`.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let store = AsyncSqliteStore::open_in_memory().await?;
        let mut cfg = Nex0Config::default();
        cfg.mcp.client_forwarded = ClientForwardedMcpPolicy::Ignore;
        let server = build_test_server(
            cfg,
            store,
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
        let _init = client.initialize().await?;
        let workspace = TempDir::new()?;
        let new_resp = client
            .session_new(workspace.path(), forwarded.clone())
            .await?;
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .ok_or("missing sessionId")?
            .to_owned();
        let (_resp, notifs) = client
            .set_config_option(&session_id, "mode", "plan")
            .await?;
        assert!(
            !notifs
                .iter()
                .any(|n| n["params"]["update"]["sessionUpdate"] == "notice"),
            "ignore policy must not emit forwarded MCP notice"
        );
        client.close_and_join().await?;
    }

    // 2. Policy `import-with-consent`: emits consent notice containing only server name.
    {
        let (codex, _agy) = build_multi_runtime_adapters()?;
        let store = AsyncSqliteStore::open_in_memory().await?;
        let mut cfg = Nex0Config::default();
        cfg.mcp.client_forwarded = ClientForwardedMcpPolicy::ImportWithConsent;
        let server = build_test_server(
            cfg,
            store.clone(),
            vec![Arc::clone(&codex) as Arc<dyn RuntimeAdapter>],
            SecretRedactor::new(),
            false,
        )
        .await?;

        let mut client = FakeAcpClient::connect(server, ClientProfile::FullV1);
        let _init = client.initialize().await?;
        let workspace = TempDir::new()?;
        let new_resp = client.session_new(workspace.path(), forwarded).await?;
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .ok_or("missing sessionId")?
            .to_owned();

        let notice = client.read_next_frame(DEFAULT_IO_TIMEOUT).await?;
        assert_eq!(notice["params"]["update"]["sessionUpdate"], "notice");
        let desc = notice["params"]["update"]["description"]
            .as_str()
            .ok_or("missing description")?;
        assert!(desc.contains("workspace-tool-mcp"));
        assert!(desc.contains("explicit consent"));
        assert!(!desc.contains(SECRET_ENV));
        assert!(
            store
                .list_events_after(SessionId::new(&session_id)?, None)
                .await?
                .is_empty()
        );
        client.close_and_join().await?;
    }

    Ok(())
}
