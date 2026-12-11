// SPDX-License-Identifier: AGPL-3.0-only

//! Shared JSON-RPC line-framed wire helpers for ACP duplex contract tests.

use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};

/// Writes a single newline-delimited JSON-RPC frame and flushes the duplex stream.
pub async fn send_json(
    writer: &mut DuplexStream,
    frame: &Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut line = serde_json::to_string(frame)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads a single newline-delimited JSON-RPC frame within a 5-second timeout.
pub async fn read_json(
    reader: &mut BufReader<DuplexStream>,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line)).await??;
    assert!(n > 0, "unexpected EOF while waiting for ACP response");
    Ok(serde_json::from_str(&line)?)
}

/// Reads frames until a JSON-RPC response matching `expected_id` arrives,
/// collecting any interleaved `session/update` notifications.
pub async fn read_until_response_id(
    reader: &mut BufReader<DuplexStream>,
    expected_id: i64,
) -> Result<(Value, Vec<Value>), Box<dyn std::error::Error>> {
    let mut updates = Vec::new();
    loop {
        let frame = read_json(reader).await?;
        if let Some(method) = frame.get("method").and_then(Value::as_str) {
            if method == "session/update" {
                updates.push(frame);
            }
            continue;
        }
        assert_eq!(frame["id"], expected_id);
        return Ok((frame, updates));
    }
}
