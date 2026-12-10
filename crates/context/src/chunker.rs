// SPDX-License-Identifier: AGPL-3.0-only

//! Safe 512-token chunking and verbatim span shielding for local LLMLingua-2
//! token classification.
//!
//! BERT and XLM-RoBERTa token-classification models (including
//! `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`) enforce a
//! strict 512-token context window including `[CLS]` and `[SEP]`. This module
//! guarantees:
//! 1. Verbatim spans inside compressible narrative (fenced code blocks,
//!    unified Git diffs, Rust compiler error lines, inline code, and exact CLI
//!    commands) are shielded behind unique sentinels before classification and
//!    verified 100% intact on restoration.
//! 2. Input text is split into bounded chunks of at most
//!    [`MAX_CONTENT_TOKENS`] (`510`) tokens without splitting inside sentinels
//!    or UTF-8 characters.

use kat0_nex0_core::error::CoreError;

use crate::count_tokens;

/// Hard sequence length limit of BERT/XLM-RoBERTa LLMLingua-2 classifiers.
pub const MAX_MODEL_WINDOW_TOKENS: usize = 512;

/// Maximum content tokens per chunk, reserving 2 slots for `[CLS]` and `[SEP]`.
pub const MAX_CONTENT_TOKENS: usize = MAX_MODEL_WINDOW_TOKENS - 2;

const SENTINEL_PREFIX: &str = "__NEX0_VERBATIM_";
const SENTINEL_SUFFIX: &str = "__";

/// Extracted verbatim spans replaced by unbreakable sentinel tokens during
/// local token classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbatimShield {
    shielded_text: String,
    spans: Vec<String>,
}

impl VerbatimShield {
    /// Extracts fenced code blocks, unified diff hunks, compiler error lines,
    /// exact command lines, and inline code spans from `input`, replacing each
    /// with a unique sentinel token.
    #[must_use]
    pub fn shield(input: &str) -> Self {
        let mut spans: Vec<String> = Vec::new();
        let after_fences = shield_fenced_blocks(input, &mut spans);
        let after_lines = shield_protected_lines(&after_fences, &mut spans);
        let shielded_text = shield_inline_code(&after_lines, &mut spans);
        Self {
            shielded_text,
            spans,
        }
    }

    /// Returns the text with protected spans replaced by sentinels.
    #[must_use]
    pub fn shielded_text(&self) -> &str {
        &self.shielded_text
    }

    /// Number of verbatim spans protected in this text.
    #[must_use]
    pub fn span_count(&self) -> usize {
        self.spans.len()
    }

    /// Restores every protected span verbatim into `compressed`.
    ///
    /// Returns [`CoreError::Compression`] if any sentinel was dropped or
    /// corrupted so callers automatically fall back to uncompressed text.
    pub fn restore(&self, compressed: &str) -> Result<String, CoreError> {
        let mut out = compressed.to_owned();
        // Restore in reverse order so nested/earlier sentinels expand cleanly.
        for (idx, original) in self.spans.iter().enumerate().rev() {
            let sentinel = format!("{SENTINEL_PREFIX}{idx}{SENTINEL_SUFFIX}");
            if !out.contains(&sentinel) {
                return Err(CoreError::Compression(format!(
                    "protected verbatim span {idx} was dropped during compression; triggering fallback"
                )));
            }
            out = out.replacen(&sentinel, original, 1);
        }
        Ok(out)
    }
}

/// Returns `true` when `token` is a verbatim shield sentinel that must never be dropped.
#[must_use]
pub fn is_verbatim_sentinel(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
    trimmed.starts_with(SENTINEL_PREFIX) && trimmed.ends_with(SENTINEL_SUFFIX)
}

fn push_span(spans: &mut Vec<String>, raw: String) -> String {
    let idx = spans.len();
    spans.push(raw);
    format!("{SENTINEL_PREFIX}{idx}{SENTINEL_SUFFIX}")
}

fn shield_fenced_blocks(input: &str, spans: &mut Vec<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_fence = false;
    let mut fence_buf = String::new();

    for segment in input.split_inclusive('\n') {
        let trimmed = segment.trim_start();
        if trimmed.starts_with("```") {
            if !in_fence {
                in_fence = true;
                fence_buf.clear();
                fence_buf.push_str(segment);
            } else {
                let has_nl = segment.ends_with('\n');
                let line = segment.strip_suffix('\n').unwrap_or(segment);
                fence_buf.push_str(line);
                let sentinel = push_span(spans, std::mem::take(&mut fence_buf));
                out.push_str(&sentinel);
                if has_nl {
                    out.push('\n');
                }
                in_fence = false;
            }
        } else if in_fence {
            fence_buf.push_str(segment);
        } else {
            out.push_str(segment);
        }
    }

    // Unclosed fence: still protect everything from the opening fence onward.
    if in_fence && !fence_buf.is_empty() {
        let sentinel = push_span(spans, fence_buf);
        out.push_str(&sentinel);
    }

    out
}

fn shield_protected_lines(input: &str, spans: &mut Vec<String>) -> String {
    let mut out = String::with_capacity(input.len());
    for segment in input.split_inclusive('\n') {
        let has_nl = segment.ends_with('\n');
        let line = segment.strip_suffix('\n').unwrap_or(segment);
        let trimmed = line.trim_start();

        if is_protected_technical_line(trimmed) && !is_verbatim_sentinel(trimmed) {
            let sentinel = push_span(spans, line.to_owned());
            out.push_str(&sentinel);
            if has_nl {
                out.push('\n');
            }
        } else {
            out.push_str(segment);
        }
    }
    out
}

fn is_protected_technical_line(trimmed: &str) -> bool {
    trimmed.starts_with("diff --git ")
        || trimmed.starts_with("--- a/")
        || trimmed.starts_with("+++ b/")
        || trimmed.starts_with("@@ ")
        || trimmed.starts_with("error[E")
        || trimmed.starts_with("error:")
        || trimmed.starts_with("warning[")
        || trimmed.starts_with("panicked at ")
        || trimmed.starts_with("$ ")
        || trimmed.starts_with("cargo ")
        || trimmed.starts_with("git ")
        || trimmed.starts_with("kat0-nex0 ")
        || trimmed.starts_with("kat0-pipeline ")
        || (trimmed.starts_with('+') && !trimmed.starts_with("+++") && trimmed.len() > 2)
        || (trimmed.starts_with('-') && !trimmed.starts_with("---") && trimmed.starts_with("- "))
            && trimmed.contains("::")
}

fn shield_inline_code(input: &str, spans: &mut Vec<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(start) = rest.find('`') {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        if let Some(end) = after_open.find('`') {
            let full_span = &rest[start..=start + 1 + end];
            // Only shield non-empty single-line inline code spans.
            if !full_span.contains('\n') && end > 0 {
                let sentinel = push_span(spans, full_span.to_owned());
                out.push_str(&sentinel);
            } else {
                out.push_str(full_span);
            }
            rest = &after_open[end + 1..];
        } else {
            out.push_str(&rest[start..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Deterministic chunker guaranteeing every emitted chunk fits within the
/// 512-token BERT/XLM-RoBERTa window (`max_content_tokens <= 510`).
#[derive(Debug, Clone, Copy)]
pub struct Chunker512 {
    max_content_tokens: usize,
}

impl Default for Chunker512 {
    fn default() -> Self {
        Self {
            max_content_tokens: MAX_CONTENT_TOKENS,
        }
    }
}

impl Chunker512 {
    /// Creates a chunker with a custom per-chunk token ceiling clamped to
    /// `1..=MAX_CONTENT_TOKENS`.
    #[must_use]
    pub fn new(max_content_tokens: usize) -> Self {
        Self {
            max_content_tokens: max_content_tokens.clamp(1, MAX_CONTENT_TOKENS),
        }
    }

    /// Returns the configured maximum content tokens per chunk (`<= 510`).
    #[must_use]
    pub const fn max_content_tokens(&self) -> usize {
        self.max_content_tokens
    }

    /// Splits `text` into ordered chunks, each strictly bounded by
    /// `self.max_content_tokens` BPE tokens (unless a single unbreakable token
    /// exceeds the limit, in which case it is emitted alone so sentinels are
    /// never corrupted).
    #[must_use]
    pub fn chunk(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        if count_tokens(text) <= self.max_content_tokens {
            return vec![text.to_owned()];
        }

        let mut chunks: Vec<String> = Vec::new();
        let mut current = String::new();

        for line in text.split('\n') {
            let candidate = if current.is_empty() {
                line.to_owned()
            } else {
                format!("{current}\n{line}")
            };

            if count_tokens(&candidate) <= self.max_content_tokens {
                current = candidate;
                continue;
            }

            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }

            if count_tokens(line) <= self.max_content_tokens {
                current = line.to_owned();
                continue;
            }

            // Line itself exceeds max_content_tokens: split by whitespace words.
            let mut line_buf = String::new();
            for word in line.split_whitespace() {
                let next = if line_buf.is_empty() {
                    word.to_owned()
                } else {
                    format!("{line_buf} {word}")
                };
                if count_tokens(&next) <= self.max_content_tokens {
                    line_buf = next;
                } else {
                    if !line_buf.is_empty() {
                        chunks.push(std::mem::take(&mut line_buf));
                    }
                    line_buf = word.to_owned();
                }
            }
            if !line_buf.is_empty() {
                current = line_buf;
            }
        }

        if !current.is_empty() {
            chunks.push(current);
        }

        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunker_respects_510_token_window_across_long_multilingual_text() {
        let long_text = "Esta es una explicación detallada de arquitectura en español con context switching entre Codex y Antigravity. ".repeat(120);
        assert!(count_tokens(&long_text) > MAX_CONTENT_TOKENS * 2);

        let chunker = Chunker512::default();
        let chunks = chunker.chunk(&long_text);
        assert!(chunks.len() >= 3);
        for chunk in &chunks {
            assert!(
                count_tokens(chunk) <= MAX_CONTENT_TOKENS,
                "chunk exceeded 510 tokens: {}",
                count_tokens(chunk)
            );
        }
    }

    #[test]
    fn verbatim_shield_protects_code_diffs_errors_and_detects_corruption()
    -> Result<(), Box<dyn std::error::Error>> {
        let sample = "Explicación extensa.\n```rust\nfn main() { println!(\"ok\"); }\n```\nerror[E0382]: borrow of moved value\ndiff --git a/src/lib.rs b/src/lib.rs\nUsa `cargo test --offline` siempre.";
        let shield = VerbatimShield::shield(sample);
        assert!(shield.span_count() >= 4);
        assert!(!shield.shielded_text().contains("fn main()"));
        assert!(!shield.shielded_text().contains("error[E0382]"));

        let restored = shield.restore(shield.shielded_text())?;
        assert_eq!(restored, sample);

        // Dropping a sentinel must return Err to trigger safe fallback.
        let corrupted = shield
            .shielded_text()
            .replace("__NEX0_VERBATIM_0__", "dropped");
        assert!(shield.restore(&corrupted).is_err());
        Ok(())
    }
}
