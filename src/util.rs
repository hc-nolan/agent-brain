//! Small helpers shared across modules.

use std::env;

/// Largest integer a JSON number can carry without losing precision.
pub const MAX_SEQ: i64 = 9_007_199_254_740_991;

pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Read a non-empty environment variable.
pub fn env_text(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.is_empty())
}
