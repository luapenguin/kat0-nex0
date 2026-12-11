// SPDX-License-Identifier: AGPL-3.0-only

//! Monotonic-friendly wall-clock timestamp helper shared across all crates.

use std::time::{SystemTime, UNIX_EPOCH};

/// Returns the current Unix timestamp in milliseconds, saturating to `0` if
/// the system clock is set prior to the Unix epoch.
#[must_use]
pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn now_epoch_ms_returns_positive_timestamp() {
        assert!(now_epoch_ms() > 0);
    }
}
