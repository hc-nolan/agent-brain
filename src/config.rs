//! Credentials without putting them on a command line: `ps` shows arguments, and
//! an env var is inherited by every child. So a key may be named by reference —
//! the file is read at startup and the value never leaves this process.
//!
//!   AGENT_BRAIN_LLM_KEY=sk-…                       (fine for a throwaway container)
//!   AGENT_BRAIN_LLM_KEY_JSON=~/.pi/agent/auth.json#opencode-go.key
//!   AGENT_BRAIN_LLM_KEY_FILE=~/.config/agent-brain/key   (whole file is the secret)

use crate::embed::{
    EmbedError, Embedder, OpenAiEmbedderOptions, hashing_embedder, openai_embedder,
};
use crate::llm::{Llm, OpenAiLlmOptions, openai_llm};
use crate::util::env_text;
use serde_json::Value;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("config io: {0}")]
    Io(#[from] std::io::Error),
    #[error("config json: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Embed(#[from] EmbedError),
    #[error("{0}")]
    Message(String),
}

pub fn embedder_from_env() -> Result<Option<Arc<dyn Embedder>>, ConfigError> {
    let kind = env::var("AGENT_BRAIN_EMBED")
        .unwrap_or_else(|_| "none".to_string())
        .to_lowercase();
    if kind == "none" || kind == "off" {
        return Ok(None);
    }
    if kind == "hash" {
        let dim = env_usize("AGENT_BRAIN_EMBED_DIM", 256)?;
        return Ok(Some(Arc::new(hashing_embedder(dim)?)));
    }
    if kind == "local" {
        eprintln!(
            "agent-brain: local embedder unavailable (not built in this port); falling back to hashing"
        );
        let dim = env_usize("AGENT_BRAIN_EMBED_DIM", 256)?;
        return Ok(Some(Arc::new(hashing_embedder(dim)?)));
    }
    if kind == "openai" {
        let base_url = env_text("AGENT_BRAIN_EMBED_URL");
        let model = env_text("AGENT_BRAIN_EMBED_MODEL");
        let (Some(base_url), Some(model)) = (base_url, model) else {
            return Err(ConfigError::Message(
                "AGENT_BRAIN_EMBED=openai needs AGENT_BRAIN_EMBED_URL and AGENT_BRAIN_EMBED_MODEL"
                    .into(),
            ));
        };
        let dim = env_usize("AGENT_BRAIN_EMBED_DIM", 1024)?;
        let relevance_floor = match env_text("AGENT_BRAIN_EMBED_FLOOR") {
            Some(value) => Some(parse_floor(&value)?),
            None => None,
        };
        let query_prefix = env_text("AGENT_BRAIN_EMBED_QUERY_PREFIX").map(unescape);
        let api_key = secret("AGENT_BRAIN_EMBED_KEY")?;
        return Ok(Some(Arc::new(openai_embedder(OpenAiEmbedderOptions {
            base_url,
            api_key,
            model,
            dim,
            timeout_ms: None,
            relevance_floor,
            query_prefix,
        }))));
    }
    Err(ConfigError::Message(format!(
        "unknown AGENT_BRAIN_EMBED {kind} (use none|hash|openai|local)"
    )))
}

/// Turns literal `\n` and `\t` into control characters, because systemd's
/// `EnvironmentFile=` keeps them as text unless the value is quoted.
fn unescape(value: String) -> String {
    value.replace("\\n", "\n").replace("\\t", "\t")
}

fn parse_floor(value: &str) -> Result<f64, ConfigError> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|floor| (0.0..=1.0).contains(floor))
        .ok_or_else(|| {
            ConfigError::Message(format!(
                "AGENT_BRAIN_EMBED_FLOOR must be between 0 and 1, got {value}"
            ))
        })
}

/// The headers a known gateway needs, added to the ones already chosen.
pub(crate) fn gateway_headers(
    base_url: &str,
    mut headers: HashMap<String, String>,
) -> HashMap<String, String> {
    // OpenCode's gateway refuses a request it cannot route to a session, and it is
    // the cheapest way to reach the model this project was developed against.
    if base_url.contains("opencode.ai")
        && !headers
            .keys()
            .any(|name| name.eq_ignore_ascii_case("x-opencode-session"))
    {
        headers.insert(
            "x-opencode-session".into(),
            format!("agent-brain-{}", session_token()),
        );
    }
    headers
}

pub fn llm_from_env() -> Result<Option<Arc<dyn Llm>>, ConfigError> {
    let base_url = env_text("AGENT_BRAIN_LLM_URL");
    let model = env_text("AGENT_BRAIN_LLM_MODEL");
    let (Some(base_url), Some(model)) = (base_url, model) else {
        return Ok(None);
    };
    let headers = gateway_headers(
        &base_url,
        parse_headers(&env::var("AGENT_BRAIN_LLM_HEADERS").unwrap_or_default()),
    );
    let api_key = secret("AGENT_BRAIN_LLM_KEY")?;
    let temperature = env::var("AGENT_BRAIN_LLM_TEMPERATURE")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    let max_tokens = match env::var("AGENT_BRAIN_LLM_MAX_TOKENS") {
        Ok(value) if !value.is_empty() => {
            let parsed = value.parse::<u32>().map_err(|_| {
                ConfigError::Message("AGENT_BRAIN_LLM_MAX_TOKENS must be a positive integer".into())
            })?;
            if parsed == 0 {
                return Err(ConfigError::Message(
                    "AGENT_BRAIN_LLM_MAX_TOKENS must be a positive integer".into(),
                ));
            }
            Some(parsed)
        }
        _ => None,
    };
    Ok(Some(Arc::new(openai_llm(OpenAiLlmOptions {
        base_url,
        model,
        api_key,
        temperature: Some(temperature),
        max_tokens,
        headers,
        ..Default::default()
    }))))
}

fn env_usize(name: &str, default: usize) -> Result<usize, ConfigError> {
    match env::var(name) {
        Ok(value) if !value.is_empty() => value
            .parse::<usize>()
            .map_err(|_| ConfigError::Message(format!("{name} must be a positive integer"))),
        _ => Ok(default),
    }
}

fn parse_headers(raw: &str) -> HashMap<String, String> {
    if raw.is_empty() {
        return HashMap::new();
    }
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) else {
        return HashMap::new();
    };
    map.into_iter()
        .map(|(key, value)| {
            let value = match value {
                Value::String(text) => text,
                other => other.to_string(),
            };
            (key, value)
        })
        .collect()
}

fn session_token() -> String {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:x}-{:x}-{n:x}", std::process::id())
}

pub fn secret(env_name: &str) -> Result<Option<String>, ConfigError> {
    if let Ok(direct) = env::var(env_name)
        && !direct.is_empty()
    {
        return Ok(Some(direct));
    }

    if let Ok(reference) = env::var(format!("{env_name}_JSON"))
        && !reference.is_empty()
    {
        return read_json_path(&reference);
    }

    if let Ok(file) = env::var(format!("{env_name}_FILE"))
        && !file.is_empty()
    {
        let value = fs::read_to_string(expand(&file))?;
        return Ok(Some(value.trim().to_string()));
    }

    Ok(None)
}

fn read_json_path(reference: &str) -> Result<Option<String>, ConfigError> {
    let (file, path) = match reference.rfind('#') {
        Some(hash) => (&reference[..hash], &reference[hash + 1..]),
        None => (reference, ""),
    };
    let document: Value = serde_json::from_str(&fs::read_to_string(expand(file))?)?;
    let mut cursor = &document;
    for step in path.split('.').filter(|step| !step.is_empty()) {
        match cursor {
            Value::Object(map) => match map.get(step) {
                Some(next) => cursor = next,
                None => return Ok(None),
            },
            _ => return Ok(None),
        }
    }
    Ok(match cursor {
        Value::String(value) => Some(value.clone()),
        _ => None,
    })
}

fn expand(path: &str) -> PathBuf {
    let home = home_dir();
    if path == "~" {
        return home;
    }
    if let Some(rest) = path.strip_prefix("~/") {
        return home.join(rest);
    }
    if let Some(rest) = path.strip_prefix("~\\") {
        return home.join(rest);
    }
    Path::new(path).to_path_buf()
}

fn home_dir() -> PathBuf {
    crate::util::home_dir().unwrap_or_else(|| PathBuf::from("~"))
}

/// Load `~/.config/agent-brain/env` into the environment without overriding
/// variables that are already set. systemd reads this file itself; on Windows
/// nothing else does, so the daemon and the CLI read it the same way.
pub fn load_env_file() {
    let Some(home) = crate::util::home_dir() else {
        return;
    };
    load_env_file_at(&home.join(".config/agent-brain/env"));
}

fn load_env_file_at(path: &Path) {
    let Ok(text) = fs::read_to_string(path) else {
        return;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if !key.starts_with("AGENT_BRAIN_") || env::var_os(key).is_some() {
            continue;
        }
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|inner| inner.strip_suffix('"'))
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|inner| inner.strip_suffix('\''))
            })
            .unwrap_or(value);
        // SAFETY: called at startup before other threads read the environment.
        unsafe {
            env::set_var(key, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn unique_env(tag: &str) -> String {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        format!("AGENT_BRAIN_TEST_{tag}_{}_{}", std::process::id(), n)
    }

    #[test]
    fn reads_direct_json_fragment_and_file_secrets() {
        let name = unique_env("SECRET");
        unsafe {
            env::set_var(&name, "from-env");
        }
        assert_eq!(secret(&name).unwrap().as_deref(), Some("from-env"));
        unsafe {
            env::remove_var(&name);
        }

        let dir = env::temp_dir().join(format!("agent-brain-config-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let json_path = dir.join("auth.json");
        fs::write(&json_path, r#"{"provider":{"key":"nested"}}"#).unwrap();
        let json_name = unique_env("JSON");
        unsafe {
            env::set_var(
                format!("{json_name}_JSON"),
                format!("{}#provider.key", json_path.display()),
            );
        }
        assert_eq!(secret(&json_name).unwrap().as_deref(), Some("nested"));
        unsafe {
            env::remove_var(format!("{json_name}_JSON"));
        }

        let file_path = dir.join("key");
        fs::write(&file_path, "  whole-file\n").unwrap();
        let file_name = unique_env("FILE");
        unsafe {
            env::set_var(format!("{file_name}_FILE"), &file_path);
        }
        assert_eq!(secret(&file_name).unwrap().as_deref(), Some("whole-file"));
        unsafe {
            env::remove_var(format!("{file_name}_FILE"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_file_sets_missing_variables_and_keeps_existing_ones() {
        let dir = env::temp_dir().join(format!("agent-brain-envfile-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let missing = unique_env("FILE_SET");
        let present = unique_env("FILE_PRESENT");
        unsafe {
            env::remove_var(&missing);
            env::set_var(&present, "from-env");
        }
        let path = dir.join("env");
        fs::write(
            &path,
            format!("# comment\n{missing}=from-file\n{present}=from-file\nPATH=nope\n"),
        )
        .unwrap();
        load_env_file_at(&path);
        assert_eq!(env::var(&missing).unwrap(), "from-file");
        assert_eq!(env::var(&present).unwrap(), "from-env");
        assert_ne!(env::var("PATH").unwrap_or_default(), "nope");
        unsafe {
            env::remove_var(&missing);
            env::remove_var(&present);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn embed_floor_must_be_a_score() {
        assert_eq!(super::parse_floor("0.72").unwrap(), 0.72);
        for bad in ["1.5", "-0.1", "NaN", "high"] {
            assert!(super::parse_floor(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn query_prefix_unescapes_newlines() {
        assert_eq!(
            super::unescape("Instruct: x\\nQuery: ".into()),
            "Instruct: x\nQuery: "
        );
        assert_eq!(super::unescape("plain".into()), "plain");
    }
}
