// SPDX-License-Identifier: AGPL-3.0-only

//! Opt-in two-hop traffic inspector (`kat0-nex0 acp --debug-log`).
//!
//! Disabled by default. When enabled, captures both ACP frontend traffic
//! (`Client ↔ kat0-nex0`) and backend child runtime traffic (`kat0-nex0 ↔ codex/agy`
//! plus child `stderr`) correlated by `session_id` and `traceparent` into:
//! - a strictly bounded in-memory ring buffer (`MAX_RING_BUFFER_ENTRIES`), and
//! - bounded rotating JSONL files in `~/.local/share/kat0-nex0/traces/` created
//!   with restrictive owner-only Unix permissions (`0700` dir / `0600` file).
//!
//! Security guarantees (see ADR-0008):
//! - Applies inbound MCP credential scrubbing and longest-first `SecretRedactor`
//!   masking at source before writing to memory or disk.
//! - Strips raw base64 / image / binary / oversized (`> 4 KiB`) payloads,
//!   recording only `{ "omitted_payload": true, "blake3": "<hex>", "bytes": N }`.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::mcp::scrub_inbound_acp_line_for_trace;
use kat0_nex0_core::redaction::{SecretRedactor, SharedRedactor, WireDirection, WireTraceSink};
use kat0_nex0_core::session::ContentHash;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Maximum number of entries retained in the in-memory ring buffer.
pub const MAX_RING_BUFFER_ENTRIES: usize = 512;

/// Maximum number of rotated JSONL trace files kept on disk.
pub const MAX_TRACE_FILES: usize = 5;

/// Default maximum byte size per rotated trace file (`2 MiB`).
pub const DEFAULT_MAX_TRACE_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum string payload byte length retained inline in debug traces (`4 KiB`).
const MAX_INLINE_FIELD_BYTES: usize = 4096;

/// Single correlated two-hop traffic record stored in the ring buffer and
/// rotating JSONL files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugTraceRecord {
    /// Timestamp in Unix epoch milliseconds.
    pub timestamp_ms: i64,
    /// Traffic channel (`acp`, `codex`, `acp-child`, `codex-stderr`, etc.).
    pub channel: String,
    /// Direction (`inbound` or `outbound`).
    pub direction: String,
    /// Correlated logical or native session identifier, if present on the frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Correlated W3C `traceparent`, if present on the frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traceparent: Option<String>,
    /// JSON-RPC method name, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Sanitized, secret-redacted, blob-stripped JSON payload (or plain text).
    pub payload: Value,
}

struct DebugLogInner {
    ring: VecDeque<DebugTraceRecord>,
    active_file_bytes: u64,
}

/// Bounded in-memory + rotating on-disk two-hop traffic inspector implementing
/// [`WireTraceSink`].
pub struct TwoHopDebugLog {
    traces_dir: PathBuf,
    max_file_bytes: u64,
    max_ring_entries: usize,
    redactor: SharedRedactor,
    inner: Mutex<DebugLogInner>,
}

impl std::fmt::Debug for TwoHopDebugLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoHopDebugLog")
            .field("traces_dir", &self.traces_dir)
            .field("max_file_bytes", &self.max_file_bytes)
            .field("max_ring_entries", &self.max_ring_entries)
            .finish()
    }
}

impl TwoHopDebugLog {
    /// Opens or creates the restrictive `0700` traces directory and initializes
    /// a bounded rotating `0600` JSONL inspector.
    pub fn open(
        traces_dir: PathBuf,
        redactor: impl Into<SharedRedactor>,
    ) -> Result<Self, CoreError> {
        Self::open_with_limits(
            traces_dir,
            DEFAULT_MAX_TRACE_FILE_BYTES,
            MAX_RING_BUFFER_ENTRIES,
            redactor,
        )
    }

    /// Opens a [`TwoHopDebugLog`] with explicit rotation and ring-buffer limits
    /// (useful for deterministic unit and contract testing).
    pub fn open_with_limits(
        traces_dir: PathBuf,
        max_file_bytes: u64,
        max_ring_entries: usize,
        redactor: impl Into<SharedRedactor>,
    ) -> Result<Self, CoreError> {
        if max_file_bytes == 0 || max_ring_entries == 0 {
            return Err(CoreError::InvalidConfig(
                "debug log rotation and ring limits must be > 0".to_owned(),
            ));
        }
        ensure_restrictive_dir(&traces_dir)?;
        let active_path = traces_dir.join("trace-0.jsonl");
        let file = open_restrictive_append(&active_path)?;
        let active_file_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            traces_dir,
            max_file_bytes,
            max_ring_entries,
            redactor: redactor.into(),
            inner: Mutex::new(DebugLogInner {
                ring: VecDeque::with_capacity(max_ring_entries.min(512)),
                active_file_bytes,
            }),
        })
    }

    /// Returns the path of the traces directory managed by this inspector.
    #[must_use]
    pub fn traces_dir(&self) -> &Path {
        &self.traces_dir
    }

    /// Returns a snapshot of the bounded in-memory ring buffer.
    #[must_use]
    pub fn ring_snapshot(&self) -> Vec<DebugTraceRecord> {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.ring.iter().cloned().collect()
    }

    fn rotate_files_locked(&self) -> Result<(), CoreError> {
        // Shift trace-(N-2).jsonl -> trace-(N-1).jsonl ... trace-0.jsonl -> trace-1.jsonl.
        for idx in (0..MAX_TRACE_FILES.saturating_sub(1)).rev() {
            let src = self.traces_dir.join(format!("trace-{idx}.jsonl"));
            let dst = self.traces_dir.join(format!("trace-{}.jsonl", idx + 1));
            if src.exists() {
                fs::rename(&src, &dst).map_err(|err| {
                    CoreError::Storage(format!(
                        "failed to rotate debug trace file '{}': {err}",
                        src.display()
                    ))
                })?;
            }
        }
        let fresh = self.traces_dir.join("trace-0.jsonl");
        let _ = open_restrictive_truncate(&fresh)?;
        Ok(())
    }
}

impl WireTraceSink for TwoHopDebugLog {
    fn record_frame(&self, channel: &str, direction: WireDirection, payload: &str) {
        let redactor_snap = self.redactor.snapshot();
        let record = build_sanitized_record(channel, direction, payload, &redactor_snap);
        let Ok(mut line) = serde_json::to_string(&record) else {
            return;
        };
        line.push('\n');
        let line_bytes = u64::try_from(line.len()).unwrap_or(u64::MAX);

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.ring.len() >= self.max_ring_entries {
            guard.ring.pop_front();
        }
        guard.ring.push_back(record);

        if guard.active_file_bytes.saturating_add(line_bytes) > self.max_file_bytes
            && self.rotate_files_locked().is_ok()
        {
            guard.active_file_bytes = 0;
        }

        let active_path = self.traces_dir.join("trace-0.jsonl");
        if let Ok(mut file) = open_restrictive_append(&active_path)
            && file.write_all(line.as_bytes()).is_ok()
        {
            guard.active_file_bytes = guard.active_file_bytes.saturating_add(line_bytes);
        }
    }
}

/// Reads rotated JSONL trace files from `traces_dir` in chronological order and
/// returns up to `limit` records matching `session_id` (plus any child-hop
/// frames sharing a `traceparent` observed on `session_id`).
pub fn read_session_trace_records(
    traces_dir: &Path,
    session_id: &str,
    limit: usize,
) -> Result<Vec<DebugTraceRecord>, CoreError> {
    if !traces_dir.exists() {
        return Ok(Vec::new());
    }
    let mut all_records = Vec::new();
    // Oldest rotated file first (`trace-(N-1).jsonl` .. `trace-0.jsonl`).
    for idx in (0..MAX_TRACE_FILES).rev() {
        let path = traces_dir.join(format!("trace-{idx}.jsonl"));
        if !path.exists() {
            continue;
        }
        let file = File::open(&path).map_err(|err| {
            CoreError::Storage(format!(
                "failed to open trace file '{}': {err}",
                path.display()
            ))
        })?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let Ok(raw) = line else {
                continue;
            };
            if raw.trim().is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<DebugTraceRecord>(&raw) {
                all_records.push(rec);
            }
        }
    }

    // Collect every W3C `traceparent` observed on `session_id` so second-hop
    // child frames carrying the same `traceparent` are correlated too.
    let session_traceparents: std::collections::HashSet<String> = all_records
        .iter()
        .filter(|r| r.session_id.as_deref() == Some(session_id))
        .filter_map(|r| r.traceparent.clone())
        .collect();

    let mut matched: Vec<DebugTraceRecord> = all_records
        .into_iter()
        .filter(|r| {
            r.session_id.as_deref() == Some(session_id)
                || r.traceparent
                    .as_ref()
                    .is_some_and(|tp| session_traceparents.contains(tp))
        })
        .collect();

    if limit > 0 && matched.len() > limit {
        let keep_from = matched.len() - limit;
        matched.drain(..keep_from);
    }
    Ok(matched)
}

fn build_sanitized_record(
    channel: &str,
    direction: WireDirection,
    raw_payload: &str,
    redactor: &SecretRedactor,
) -> DebugTraceRecord {
    let scrubbed = scrub_inbound_acp_line_for_trace(raw_payload);
    let redacted = redactor.redact(&scrubbed);

    let (session_id, traceparent, method, payload_val) =
        match serde_json::from_str::<Value>(&redacted) {
            Ok(mut val) => {
                let sid = extract_session_id(&val);
                let tp = extract_traceparent(&val);
                let method = val.get("method").and_then(Value::as_str).map(str::to_owned);
                strip_heavy_payloads(&mut val);
                (sid, tp, method, val)
            }
            Err(_) => {
                let val = if redacted.len() > MAX_INLINE_FIELD_BYTES {
                    omitted_payload_marker(redacted.as_bytes())
                } else {
                    Value::String(redacted)
                };
                (None, None, None, val)
            }
        };

    DebugTraceRecord {
        timestamp_ms: now_epoch_ms(),
        channel: channel.to_owned(),
        direction: match direction {
            WireDirection::Inbound => "inbound".to_owned(),
            WireDirection::Outbound => "outbound".to_owned(),
        },
        session_id,
        traceparent,
        method,
        payload: payload_val,
    }
}

fn extract_session_id(val: &Value) -> Option<String> {
    val.get("params")
        .and_then(|p| p.get("sessionId").or_else(|| p.get("parentSessionId")))
        .and_then(Value::as_str)
        .or_else(|| {
            val.get("result")
                .and_then(|r| r.get("sessionId"))
                .and_then(Value::as_str)
        })
        .map(str::to_owned)
}

fn extract_traceparent(val: &Value) -> Option<String> {
    val.get("params")
        .and_then(|p| p.get("_meta"))
        .and_then(|m| m.get("traceparent"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn strip_heavy_payloads(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                let is_binary_key = matches!(
                    key.as_str(),
                    "data" | "blob" | "image" | "base64" | "content_bytes"
                );
                if let Value::String(s) = child
                    && (is_binary_key
                        || s.starts_with("data:image/")
                        || s.len() > MAX_INLINE_FIELD_BYTES)
                {
                    *child = omitted_payload_marker(s.as_bytes());
                    continue;
                }
                strip_heavy_payloads(child);
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                strip_heavy_payloads(item);
            }
        }
        Value::String(s) if s.len() > MAX_INLINE_FIELD_BYTES || s.starts_with("data:image/") => {
            *value = omitted_payload_marker(s.as_bytes());
        }
        _ => {}
    }
}

fn omitted_payload_marker(bytes: &[u8]) -> Value {
    let digest = ContentHash::from_bytes(bytes);
    json!({
        "omitted_payload": true,
        "blake3": digest.as_str(),
        "bytes": bytes.len(),
    })
}

fn ensure_restrictive_dir(dir: &Path) -> Result<(), CoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        if !dir.exists() {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .map_err(|err| {
                    CoreError::Storage(format!(
                        "failed to create traces directory '{}': {err}",
                        dir.display()
                    ))
                })?;
        }
        let perms = fs::Permissions::from_mode(0o700);
        fs::set_permissions(dir, perms).map_err(|err| {
            CoreError::Storage(format!(
                "failed to enforce 0700 permissions on '{}': {err}",
                dir.display()
            ))
        })?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir).map_err(|err| {
            CoreError::Storage(format!(
                "failed to create traces directory '{}': {err}",
                dir.display()
            ))
        })?;
    }
    Ok(())
}

fn open_restrictive_append(path: &Path) -> Result<File, CoreError> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path).map_err(|err| {
        CoreError::Storage(format!(
            "failed to open debug trace file '{}': {err}",
            path.display()
        ))
    })?;
    enforce_file_mode_0600(path)?;
    Ok(file)
}

fn open_restrictive_truncate(path: &Path) -> Result<File, CoreError> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path).map_err(|err| {
        CoreError::Storage(format!(
            "failed to create rotated debug trace file '{}': {err}",
            path.display()
        ))
    })?;
    enforce_file_mode_0600(path)?;
    Ok(file)
}

fn enforce_file_mode_0600(path: &Path) -> Result<(), CoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o600);
        fs::set_permissions(path, perms).map_err(|err| {
            CoreError::Storage(format!(
                "failed to enforce 0600 permissions on '{}': {err}",
                path.display()
            ))
        })?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}
