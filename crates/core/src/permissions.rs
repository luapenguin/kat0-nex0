// SPDX-License-Identifier: Apache-2.0

//! Workspace Permission Manager domain types and intersection algebra.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Scope of explicit user trust granted to a workspace root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustScope {
    /// Valid only for the active session; expires on close.
    Session,
    /// Persisted locally per canonical project root; revocable at any time.
    Persistent,
    /// Explicitly denied by the user.
    Denied,
}

impl TrustScope {
    /// Stable database string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Persistent => "persistent",
            Self::Denied => "denied",
        }
    }

    /// Parses a stored trust scope tag.
    pub fn parse(value: &str) -> Result<Self, CoreError> {
        match value {
            "session" => Ok(Self::Session),
            "persistent" => Ok(Self::Persistent),
            "denied" => Ok(Self::Denied),
            _ => Err(CoreError::InvalidIdentifier {
                kind: "TrustScope",
                reason: "unknown trust scope",
            }),
        }
    }
}

/// Effective authorization outcome for an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionDecision {
    /// Permitted within the active sandbox and scope.
    Allow,
    /// Requires explicit user confirmation or escalation.
    Ask,
    /// Blocked unconditionally.
    Deny,
}

impl PermissionDecision {
    /// Stable database string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }

    /// Parses a stored permission decision tag.
    pub fn parse(value: &str) -> Result<Self, CoreError> {
        match value {
            "allow" => Ok(Self::Allow),
            "ask" => Ok(Self::Ask),
            "deny" => Ok(Self::Deny),
            _ => Err(CoreError::InvalidIdentifier {
                kind: "PermissionDecision",
                reason: "unknown permission decision",
            }),
        }
    }

    /// Computes the security-preserving intersection of two layers:
    /// `kat0-nex0 ∩ runtime ∩ OS ∩ MCP`.
    ///
    /// A `Deny` from any layer can never be turned into `Ask` or `Allow`,
    /// and an `Ask` can never be weakened into `Allow`.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Deny, _) | (_, Self::Deny) => Self::Deny,
            (Self::Ask, _) | (_, Self::Ask) => Self::Ask,
            (Self::Allow, Self::Allow) => Self::Allow,
        }
    }
}

/// Validated canonical workspace root string (normalized by the caller).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalWorkspaceRoot(String);

impl CanonicalWorkspaceRoot {
    /// Wraps an already-canonicalized absolute path string, rejecting empty
    /// values, null bytes, or relative traversal components.
    pub fn new(canonical_path: impl Into<String>) -> Result<Self, CoreError> {
        let path = canonical_path.into();
        if path.is_empty() || path.contains('\0') {
            return Err(CoreError::InvalidPath(
                "workspace root must be non-empty and contain no NUL bytes".to_owned(),
            ));
        }
        if !path.starts_with('/') {
            return Err(CoreError::InvalidPath(
                "workspace root must be a canonical absolute path".to_owned(),
            ));
        }
        if path.split('/').any(|segment| segment == "..") {
            return Err(CoreError::InvalidPath(
                "workspace root must not contain '..' segments".to_owned(),
            ));
        }
        Ok(Self(path))
    }

    /// Returns the canonical path string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Stored workspace authorization record (isolated from LLM context).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceTrustRecord {
    /// Canonical project root.
    pub workspace_root: CanonicalWorkspaceRoot,
    /// Granted scope.
    pub scope: TrustScope,
    /// Creation/update timestamp in Unix epoch milliseconds.
    pub updated_at_ms: i64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_intersection_never_weakens_restrictions() {
        assert_eq!(
            PermissionDecision::Allow.intersect(PermissionDecision::Allow),
            PermissionDecision::Allow
        );
        assert_eq!(
            PermissionDecision::Allow.intersect(PermissionDecision::Ask),
            PermissionDecision::Ask
        );
        assert_eq!(
            PermissionDecision::Ask.intersect(PermissionDecision::Deny),
            PermissionDecision::Deny
        );
        assert_eq!(
            PermissionDecision::Deny.intersect(PermissionDecision::Allow),
            PermissionDecision::Deny
        );
    }

    #[test]
    fn canonical_workspace_root_rejects_traversal() {
        assert!(CanonicalWorkspaceRoot::new("relative/path").is_err());
        assert!(CanonicalWorkspaceRoot::new("/tmp/../etc").is_err());
        assert!(CanonicalWorkspaceRoot::new("/workspace/project").is_ok());
    }
}
