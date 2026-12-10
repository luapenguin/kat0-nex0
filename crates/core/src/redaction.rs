// SPDX-License-Identifier: Apache-2.0

//! Centralized secret redaction with longest-first masking and opaque `Debug`.

use std::fmt;

use secrecy::{ExposeSecret, SecretString};

/// Redactor that masks registered secrets before persistence, logging, or handoff.
#[derive(Clone, Default)]
pub struct SecretRedactor {
    secrets: Vec<SecretString>,
}

impl SecretRedactor {
    /// Creates an empty redactor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            secrets: Vec::new(),
        }
    }

    /// Registers a secret value for masking.
    ///
    /// Secrets are sorted longest-first so shorter substrings never partially
    /// corrupt longer tokens during replacement.
    pub fn register(&mut self, secret: SecretString) {
        if secret.expose_secret().is_empty() {
            return;
        }
        self.secrets.push(secret);
        self.secrets
            .sort_by_key(|secret| std::cmp::Reverse(secret.expose_secret().len()));
    }

    /// Replaces all registered secrets found in `input` with `[REDACTED]`.
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        let mut output = input.to_owned();
        for secret in &self.secrets {
            let needle = secret.expose_secret();
            if !needle.is_empty() && output.contains(needle) {
                output = output.replace(needle, "[REDACTED]");
            }
        }
        output
    }
}

impl fmt::Debug for SecretRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretRedactor")
            .field("registered_count", &self.secrets.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_longest_secret_first_and_hides_debug() {
        let mut redactor = SecretRedactor::new();
        redactor.register(SecretString::from("abc"));
        redactor.register(SecretString::from("abcdef-secret-token"));

        let sanitized = redactor.redact("Authorization: Bearer abcdef-secret-token and abc");
        assert_eq!(sanitized, "Authorization: Bearer [REDACTED] and [REDACTED]");

        let debug_repr = format!("{redactor:?}");
        assert!(!debug_repr.contains("abcdef"));
        assert!(!debug_repr.contains("abc"));
    }
}
