// SPDX-License-Identifier: AGPL-3.0-only

//! Optional local auxiliary-process LLMLingua-2 reference backend
//! (`feature = "llmlingua-reference"`).
//!
//! Security & architectural invariants:
//! 1. **Strictly local:** executes a configured local helper binary via
//!    `std::process::Command` with separated arguments (zero shell
//!    interpolation, zero remote generative APIs).
//! 2. **Never receives critical blocks or secrets:** `HandoffBuilder` passes
//!    only non-critical narrative, [`VerbatimShield`] shields embedded code,
//!    diffs, errors, and commands before IPC, and [`SecretRedactor`] scrubs any
//!    registered secrets prior to transmission.
//! 3. **Bounded 512-token windows & timeout:** splits input via [`Chunker512`]
//!    and kills the child process if `timeout` elapses, returning
//!    [`CoreError::Compression`] so `HandoffBuilder` falls back automatically
//!    to uncompressed context.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use kat0_nex0_core::error::CoreError;
use kat0_nex0_core::redaction::SecretRedactor;
use kat0_nex0_core::session::TokenBudget;
use kat0_nex0_core::traits::PromptCompressor;
use serde::{Deserialize, Serialize};

use crate::chunker::{Chunker512, VerbatimShield};

/// Configuration for the local auxiliary LLMLingua-2 reference process.
#[derive(Debug, Clone)]
pub struct ReferenceProcessConfig {
    /// Absolute or PATH-resolved executable (invoked directly, never via shell).
    pub executable: PathBuf,
    /// Separated CLI arguments passed directly to `executable`.
    pub args: Vec<String>,
    /// Hard wall-clock timeout before terminating the helper and falling back.
    pub timeout: Duration,
    /// Desired retention ratio (`0.25..=0.95`) forwarded to the local helper.
    pub target_ratio: f32,
}

#[derive(Debug, Serialize)]
struct ReferenceRequest<'a> {
    chunks: &'a [String],
    target_ratio: f32,
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct ReferenceResponse {
    compressed_chunks: Vec<String>,
}

/// Local auxiliary-process [`PromptCompressor`] for evaluating the reference
/// `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` model
/// during PoC without coupling Python into the core Rust binary.
#[derive(Debug)]
pub struct ReferenceProcessCompressor {
    config: ReferenceProcessConfig,
    chunker: Chunker512,
    redactor: SecretRedactor,
}

impl ReferenceProcessCompressor {
    /// Creates a new reference-process compressor with an optional secret redactor.
    #[must_use]
    pub fn new(config: ReferenceProcessConfig, redactor: SecretRedactor) -> Self {
        Self {
            config,
            chunker: Chunker512::default(),
            redactor,
        }
    }

    /// Returns the telemetry backend identifier for `token_metrics`.
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        "llmlingua-reference"
    }
}

impl PromptCompressor for ReferenceProcessCompressor {
    fn compress(&self, text: &str, budget: TokenBudget) -> Result<String, CoreError> {
        if text.trim().is_empty() {
            return Ok(String::new());
        }

        // Scrub any registered secrets before sending text to an auxiliary process.
        let redacted = self.redactor.redact(text);
        let shield = VerbatimShield::shield(&redacted);
        let chunks = self.chunker.chunk(shield.shielded_text());

        let payload = serde_json::to_vec(&ReferenceRequest {
            chunks: &chunks,
            target_ratio: self.config.target_ratio.clamp(0.25, 0.95),
            max_tokens: budget.max_tokens(),
        })
        .map_err(|err| {
            CoreError::Compression(format!("failed to serialize reference request: {err}"))
        })?;

        let mut child = Command::new(&self.config.executable)
            .args(&self.config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                CoreError::Compression(format!(
                    "failed to spawn local llmlingua-reference helper '{}': {err}",
                    self.config.executable.display()
                ))
            })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload).map_err(|err| {
                let _ = child.kill();
                let _ = child.wait();
                CoreError::Compression(format!(
                    "failed to write to llmlingua-reference stdin: {err}"
                ))
            })?;
        }

        let deadline = Instant::now() + self.config.timeout;
        loop {
            match child.try_wait() {
                Ok(Some(_status)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(CoreError::Compression(format!(
                            "llmlingua-reference helper timed out after {}ms",
                            self.config.timeout.as_millis()
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CoreError::Compression(format!(
                        "failed polling llmlingua-reference helper: {err}"
                    )));
                }
            }
        }

        let output = child.wait_with_output().map_err(|err| {
            CoreError::Compression(format!(
                "failed to collect llmlingua-reference output: {err}"
            ))
        })?;

        if !output.status.success() {
            return Err(CoreError::Compression(format!(
                "llmlingua-reference helper exited with status {}",
                output.status
            )));
        }

        let parsed: ReferenceResponse = serde_json::from_slice(&output.stdout).map_err(|err| {
            CoreError::Compression(format!(
                "invalid JSON from llmlingua-reference helper: {err}"
            ))
        })?;

        if parsed.compressed_chunks.len() != chunks.len() {
            return Err(CoreError::Compression(format!(
                "llmlingua-reference returned {} chunks for {} inputs",
                parsed.compressed_chunks.len(),
                chunks.len()
            )));
        }

        let joined = parsed.compressed_chunks.join("\n");
        shield.restore(&joined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_executable_triggers_error_for_safe_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let compressor = ReferenceProcessCompressor::new(
            ReferenceProcessConfig {
                executable: PathBuf::from("/nonexistent/kat0-nex0-llmlingua2-helper"),
                args: Vec::new(),
                timeout: Duration::from_millis(500),
                target_ratio: 0.5,
            },
            SecretRedactor::new(),
        );
        assert_eq!(compressor.backend_name(), "llmlingua-reference");
        assert!(
            compressor
                .compress("Some narrative text.", TokenBudget::new(100)?)
                .is_err()
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn local_helper_redacts_secrets_preserves_code_and_enforces_timeout()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new()?;
        let script = dir.path().join("mock-llmlingua.sh");
        // Echoes input chunks back as compressed_chunks while verifying stdin has no secret.
        std::fs::write(
            &script,
            "#!/bin/sh\nINPUT=$(cat)\nif echo \"$INPUT\" | grep -q \"SUPER_SECRET_TOKEN\"; then exit 42; fi\nprintf '{\"compressed_chunks\":[\"%s\"]}\n' \"__NEX0_VERBATIM_0__ ok\"\n",
        )?;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;

        let mut redactor = SecretRedactor::new();
        redactor.register("SUPER_SECRET_TOKEN".into());
        let compressor = ReferenceProcessCompressor::new(
            ReferenceProcessConfig {
                executable: script,
                args: Vec::new(),
                timeout: Duration::from_secs(2),
                target_ratio: 0.5,
            },
            redactor,
        );

        let out = compressor.compress(
            "Leaked SUPER_SECRET_TOKEN with `cargo test --offline`.",
            TokenBudget::new(200)?,
        )?;
        assert!(out.contains("`cargo test --offline`"));
        assert!(!out.contains("SUPER_SECRET_TOKEN"));

        // Timeout script must be terminated cleanly and return Err.
        let slow_script = dir.path().join("slow-llmlingua.sh");
        std::fs::write(&slow_script, "#!/bin/sh\nsleep 5\n")?;
        std::fs::set_permissions(&slow_script, std::fs::Permissions::from_mode(0o700))?;
        let slow = ReferenceProcessCompressor::new(
            ReferenceProcessConfig {
                executable: slow_script,
                args: Vec::new(),
                timeout: Duration::from_millis(80),
                target_ratio: 0.5,
            },
            SecretRedactor::new(),
        );
        assert!(
            slow.compress("Narrative needing compression.", TokenBudget::new(100)?)
                .is_err()
        );
        Ok(())
    }
}
