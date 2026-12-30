//! Small helpers shared across modules.

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Largest integer a JSON number can carry without losing precision.
pub const MAX_SEQ: i64 = 9_007_199_254_740_991;

pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// The time `age` ago, in the format of [`now_iso`].
pub fn iso_ago(age: chrono::Duration) -> String {
    (chrono::Utc::now() - age).to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Read a non-empty environment variable.
pub fn env_text(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.is_empty())
}

/// The user's home directory: on Windows `USERPROFILE` first (Git Bash sets
/// `HOME` to a POSIX path), then `HOME`; on Unix `HOME`. `HOMEDRIVE`+`HOMEPATH`
/// is the last Windows fallback.
pub fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        for name in ["USERPROFILE", "HOME"] {
            if let Some(home) = env_text(name) {
                return Some(PathBuf::from(home));
            }
        }
    }
    #[cfg(not(windows))]
    if let Some(home) = env_text("HOME") {
        return Some(PathBuf::from(home));
    }
    let drive = env_text("HOMEDRIVE")?;
    let path = env_text("HOMEPATH")?;
    Some(PathBuf::from(format!("{drive}{path}")))
}

/// Replaces a file even where rename refuses an existing destination (Windows).
pub fn replace_file(staged: &Path, path: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        match fs::rename(staged, path) {
            Ok(()) => Ok(()),
            Err(_) if path.exists() && staged.exists() => {
                fs::remove_file(path)?;
                fs::rename(staged, path)
            }
            Err(error) => Err(error),
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(staged, path)
    }
}
