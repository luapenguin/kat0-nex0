// SPDX-License-Identifier: AGPL-3.0-only

//! Pure validation contracts for ACP `elicitation/create` (`form` / `url`) and
//! `elicitation/complete` payloads (Layer 0, zero I/O).
//!
//! Enforces strict size quotas, safe URL schemes (`https://` or strictly local
//! loopback `http://127.0.0.1|localhost|[::1]`), and forbids requesting secrets,
//! passwords, or OAuth tokens through `form` mode.

use std::net::IpAddr;

use serde_json::Value;
use url::{Host, Url};

use crate::error::CoreError;

/// Maximum serialized UTF-8 byte length accepted for an elicitation `requestedSchema`.
pub const MAX_ELICITATION_SCHEMA_BYTES: usize = 16 * 1024;
/// Maximum number of top-level properties accepted in a `form` elicitation schema.
pub const MAX_ELICITATION_PROPERTIES: usize = 32;
/// Maximum UTF-8 byte length accepted for an elicitation `message`.
pub const MAX_ELICITATION_MESSAGE_BYTES: usize = 2_048;

/// Supported ACP elicitation modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElicitationMode {
    /// Structured JSON Schema form rendered by the ACP client.
    Form,
    /// Out-of-band secure browser/URL interaction (`elicitation/complete`).
    Url,
}

impl ElicitationMode {
    /// Stable ACP wire mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Form => "form",
            Self::Url => "url",
        }
    }
}

/// Validated metadata extracted from an `elicitation/create` request payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedElicitation {
    /// Validated elicitation mode (`Form` or `Url`).
    pub mode: ElicitationMode,
    /// Optional explicit elicitation identifier (always present for `Url` mode).
    pub elicitation_id: Option<String>,
    /// Validated user-facing prompt message.
    pub message: String,
    /// Validated target URL for `Url` mode.
    pub url: Option<String>,
}

/// Validates an ACP `elicitation/create` `params` JSON object against schema
/// bounds, URL scheme restrictions, and forbidden secret-harvesting field names.
pub fn validate_elicitation_request(params: &Value) -> Result<ValidatedElicitation, CoreError> {
    let Some(obj) = params.as_object() else {
        return Err(CoreError::InvalidConfig(
            "elicitation/create params must be a JSON object".to_owned(),
        ));
    };

    let mode = match obj.get("mode").and_then(Value::as_str) {
        Some("form") => ElicitationMode::Form,
        Some("url") => ElicitationMode::Url,
        Some(other) => {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported elicitation mode '{other}' (expected 'form' or 'url')"
            )));
        }
        None => {
            return Err(CoreError::InvalidConfig(
                "elicitation/create missing string 'mode'".to_owned(),
            ));
        }
    };

    let Some(raw_message) = obj.get("message").and_then(Value::as_str) else {
        return Err(CoreError::InvalidConfig(
            "elicitation/create missing string 'message'".to_owned(),
        ));
    };
    let message = raw_message.trim();
    if message.is_empty() {
        return Err(CoreError::InvalidConfig(
            "elicitation/create 'message' must not be empty".to_owned(),
        ));
    }
    if message.len() > MAX_ELICITATION_MESSAGE_BYTES {
        return Err(CoreError::BudgetExceeded {
            requested: message.len(),
            limit: MAX_ELICITATION_MESSAGE_BYTES,
        });
    }

    match mode {
        ElicitationMode::Form => {
            let Some(schema) = obj.get("requestedSchema") else {
                return Err(CoreError::InvalidConfig(
                    "form elicitation missing 'requestedSchema'".to_owned(),
                ));
            };
            validate_form_schema(schema)?;
            let elicitation_id = obj
                .get("elicitationId")
                .and_then(Value::as_str)
                .map(validate_elicitation_id)
                .transpose()?;
            Ok(ValidatedElicitation {
                mode,
                elicitation_id,
                message: message.to_owned(),
                url: None,
            })
        }
        ElicitationMode::Url => {
            let raw_id = obj
                .get("elicitationId")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::InvalidConfig(
                        "url elicitation missing string 'elicitationId'".to_owned(),
                    )
                })?;
            let elicitation_id = validate_elicitation_id(raw_id)?;

            let raw_url = obj.get("url").and_then(Value::as_str).ok_or_else(|| {
                CoreError::InvalidConfig("url elicitation missing string 'url'".to_owned())
            })?;
            let validated_url = validate_elicitation_url(raw_url)?;
            Ok(ValidatedElicitation {
                mode,
                elicitation_id: Some(elicitation_id),
                message: message.to_owned(),
                url: Some(validated_url),
            })
        }
    }
}

fn validate_elicitation_id(raw: &str) -> Result<String, CoreError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(CoreError::InvalidIdentifier {
            kind: "ElicitationId",
            reason: "must be 1..=128 bytes",
        });
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        return Err(CoreError::InvalidIdentifier {
            kind: "ElicitationId",
            reason: "contains disallowed characters",
        });
    }
    Ok(trimmed.to_owned())
}

fn validate_form_schema(schema: &Value) -> Result<(), CoreError> {
    let encoded = serde_json::to_string(schema)
        .map_err(|err| CoreError::InvalidConfig(format!("invalid requestedSchema JSON: {err}")))?;
    if encoded.len() > MAX_ELICITATION_SCHEMA_BYTES {
        return Err(CoreError::BudgetExceeded {
            requested: encoded.len(),
            limit: MAX_ELICITATION_SCHEMA_BYTES,
        });
    }

    let Some(obj) = schema.as_object() else {
        return Err(CoreError::InvalidConfig(
            "requestedSchema must be a JSON object".to_owned(),
        ));
    };
    if obj.get("type").and_then(Value::as_str) != Some("object") {
        return Err(CoreError::InvalidConfig(
            "requestedSchema.type must be 'object'".to_owned(),
        ));
    }

    let Some(props) = obj.get("properties").and_then(Value::as_object) else {
        return Err(CoreError::InvalidConfig(
            "requestedSchema must define a 'properties' object".to_owned(),
        ));
    };
    if props.is_empty() {
        return Err(CoreError::InvalidConfig(
            "requestedSchema.properties must contain at least one field".to_owned(),
        ));
    }
    if props.len() > MAX_ELICITATION_PROPERTIES {
        return Err(CoreError::BudgetExceeded {
            requested: props.len(),
            limit: MAX_ELICITATION_PROPERTIES,
        });
    }

    for (field_name, field_schema) in props {
        if is_forbidden_secret_field(field_name) {
            return Err(CoreError::PermissionDenied(format!(
                "form elicitation may not request sensitive credential field '{field_name}'; use out-of-band 'url' mode instead"
            )));
        }
        if let Some(field_obj) = field_schema.as_object() {
            if let Some(format_val) = field_obj.get("format").and_then(Value::as_str)
                && format_val.eq_ignore_ascii_case("password")
            {
                return Err(CoreError::PermissionDenied(format!(
                    "form elicitation field '{field_name}' uses forbidden format 'password'"
                )));
            }
            for meta_key in ["title", "description"] {
                if let Some(text) = field_obj.get(meta_key).and_then(Value::as_str)
                    && is_forbidden_secret_text(text)
                {
                    return Err(CoreError::PermissionDenied(format!(
                        "form elicitation field '{field_name}' appears to request credentials or secrets via '{meta_key}'"
                    )));
                }
            }
        }
    }

    Ok(())
}

/// Validates that an out-of-band `url` elicitation uses `https://` or strictly
/// loopback `http://` (`127.0.0.1`, `::1`, `localhost`) with no embedded
/// `username:password@` credentials.
pub fn validate_elicitation_url(raw_url: &str) -> Result<String, CoreError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() || trimmed.len() > 2_048 {
        return Err(CoreError::InvalidConfig(
            "elicitation URL must be 1..=2048 bytes".to_owned(),
        ));
    }
    let parsed = Url::parse(trimmed)
        .map_err(|err| CoreError::InvalidConfig(format!("invalid elicitation URL: {err}")))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CoreError::PermissionDenied(
            "elicitation URL must not embed userinfo credentials".to_owned(),
        ));
    }

    match parsed.scheme() {
        "https" => {
            if parsed.host().is_none() {
                return Err(CoreError::InvalidConfig(
                    "https elicitation URL missing host".to_owned(),
                ));
            }
            Ok(parsed.to_string())
        }
        "http" => {
            let is_loopback = match parsed.host() {
                Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
                Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
                Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
                None => false,
            };
            if !is_loopback {
                return Err(CoreError::PermissionDenied(
                    "plain http:// elicitation URLs are restricted to loopback (127.0.0.1, ::1, localhost)"
                        .to_owned(),
                ));
            }
            Ok(parsed.to_string())
        }
        other => Err(CoreError::PermissionDenied(format!(
            "disallowed elicitation URL scheme '{other}' (only https or loopback http allowed)"
        ))),
    }
}

fn is_forbidden_secret_field(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const FORBIDDEN: &[&str] = &[
        "password",
        "passwd",
        "passphrase",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_key",
        "private_key",
        "ssh_key",
        "oauth",
        "credential",
        "bearer",
        "cookie",
        "authorization",
    ];
    FORBIDDEN.iter().any(|kw| lower.contains(kw))
}

fn is_forbidden_secret_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const FORBIDDEN: &[&str] = &[
        "api key",
        "api_key",
        "oauth token",
        "access token",
        "bearer token",
        "private key",
        "password",
        "passphrase",
        "client secret",
    ];
    FORBIDDEN.iter().any(|kw| lower.contains(kw))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn validates_safe_form_and_url_elicitations() -> Result<(), Box<dyn std::error::Error>> {
        let form = validate_elicitation_request(&json!({
            "mode": "form",
            "message": "Configure workspace trust options",
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "title": "Trust Scope",
                        "enum": ["session", "persistent", "deny"]
                    },
                    "enable_mcp": {
                        "type": "boolean",
                        "title": "Enable local MCP servers"
                    }
                },
                "required": ["scope"]
            }
        }))?;
        assert_eq!(form.mode, ElicitationMode::Form);

        let local_url = validate_elicitation_request(&json!({
            "mode": "url",
            "elicitationId": "mcphub-auth-1",
            "url": "http://127.0.0.1:8080/login",
            "message": "Authenticate with your local MCPHub portal"
        }))?;
        assert_eq!(local_url.mode, ElicitationMode::Url);
        assert_eq!(local_url.elicitation_id.as_deref(), Some("mcphub-auth-1"));

        let https_url = validate_elicitation_request(&json!({
            "mode": "url",
            "elicitationId": "ext-portal-2",
            "url": "https://portal.example.com/authorize?id=1",
            "message": "Open external authorization portal"
        }))?;
        assert_eq!(https_url.mode, ElicitationMode::Url);
        Ok(())
    }

    #[test]
    fn rejects_secret_fields_oversized_schemas_and_unsafe_urls() {
        // Forbidden secret field name in form mode.
        assert!(
            validate_elicitation_request(&json!({
                "mode": "form",
                "message": "Provide credentials",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "api_key": { "type": "string", "title": "Key" }
                    }
                }
            }))
            .is_err()
        );

        // Forbidden password format or secret wording in description.
        assert!(
            validate_elicitation_request(&json!({
                "mode": "form",
                "message": "Enter value",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "input": { "type": "string", "format": "password" }
                    }
                }
            }))
            .is_err()
        );
        assert!(
            validate_elicitation_request(&json!({
                "mode": "form",
                "message": "Enter value",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "value": { "type": "string", "description": "Paste your OAuth token here" }
                    }
                }
            }))
            .is_err()
        );

        // Oversized schema (> 16 KiB).
        let huge = "a".repeat(MAX_ELICITATION_SCHEMA_BYTES + 100);
        assert!(
            validate_elicitation_request(&json!({
                "mode": "form",
                "message": "Oversized",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "note": { "type": "string", "description": huge }
                    }
                }
            }))
            .is_err()
        );

        // Disallowed URL schemes, non-loopback http, and embedded userinfo.
        for bad_url in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "http://example.com/auth",
            "https://user:pass@example.com/auth",
        ] {
            assert!(
                validate_elicitation_request(&json!({
                    "mode": "url",
                    "elicitationId": "bad-1",
                    "url": bad_url,
                    "message": "Click link"
                }))
                .is_err(),
                "expected '{bad_url}' to be rejected"
            );
        }
    }
}
