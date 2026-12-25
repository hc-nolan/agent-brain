//! The one model call the brain needs: a cheap extractor that decides whether a
//! session taught something reusable.
//!
//! Deliberately OpenAI-compatible: one HTTP shape covers hosted endpoints, a
//! router (OpenRouter-style), and a local server, so the harness never depends on
//! a vendor SDK. Token usage is counted here, because "memory must not add
//! meaningful cost" is a claim we have to be able to show.

use crate::util::env_text;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    pub calls: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

#[async_trait]
pub trait Llm: Send + Sync {
    fn id(&self) -> &str;
    async fn json(&self, system: &str, user: &str) -> Result<Value, LlmError>;
    async fn text(&self, system: &str, user: &str) -> Result<String, LlmError>;
    fn usage(&self) -> Usage;
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("{0}")]
    Failed(String),
    #[error("model did not return JSON: {0}")]
    NotJson(String),
}

#[derive(Debug, Clone, Default)]
pub struct OpenAiLlmOptions {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub temperature: Option<f64>,
    pub timeout_ms: Option<u64>,
    pub max_tokens: Option<u32>,
    /// How much a reasoning model may think before answering, from
    /// `AGENT_BRAIN_LLM_REASONING`. Unset means the gateway default, which is the
    /// right answer for reflection: "is anything here reusable" is a judgement,
    /// and a model asked to reach it in six tokens says no to everything.
    pub reasoning_effort: Option<String>,
    /// Extra request headers: some gateways route by session id or vendor header.
    pub headers: HashMap<String, String>,
}

pub struct OpenAiLlm {
    id: String,
    base: String,
    api_key: Option<String>,
    model: String,
    temperature: f64,
    timeout: Duration,
    max_tokens: u32,
    reasoning_effort: Option<String>,
    headers: HashMap<String, String>,
    usage: Mutex<Usage>,
    client: reqwest::Client,
}

pub fn openai_llm(options: OpenAiLlmOptions) -> OpenAiLlm {
    // Tolerate a base URL that already names the endpoint: an operator who pastes
    // `https://host/v1/chat/completions` should not get a 404 on every extraction.
    let trimmed = options.base_url.trim_end_matches('/');
    let base = trimmed
        .strip_suffix("/chat/completions")
        .unwrap_or(trimmed)
        .to_string();
    let reasoning_effort = options
        .reasoning_effort
        .or_else(|| env_text("AGENT_BRAIN_LLM_REASONING"));
    OpenAiLlm {
        id: format!("openai:{}", options.model),
        base,
        api_key: options.api_key,
        model: options.model,
        temperature: options.temperature.unwrap_or(0.0),
        timeout: Duration::from_millis(options.timeout_ms.unwrap_or(60_000)),
        max_tokens: options.max_tokens.unwrap_or(2400),
        reasoning_effort,
        headers: options.headers,
        usage: Mutex::new(Usage::default()),
        client: reqwest::Client::new(),
    }
}

#[derive(Deserialize)]
struct Completion {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<ResponseUsage>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    message: Option<ChoiceMessage>,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct ResponseUsage {
    #[serde(default)]
    prompt_tokens: usize,
    #[serde(default)]
    completion_tokens: usize,
}

impl OpenAiLlm {
    async fn complete(
        &self,
        system: &str,
        user: &str,
        json_mode: bool,
    ) -> Result<String, LlmError> {
        let mut body = json!({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user },
            ],
        });
        if let Some(effort) = &self.reasoning_effort {
            body["reasoning_effort"] = json!(effort);
        }
        if json_mode {
            body["response_format"] = json!({ "type": "json_object" });
        }

        let mut request = self
            .client
            .post(format!("{}/chat/completions", self.base))
            .timeout(self.timeout)
            .json(&body);
        for (name, value) in &self.headers {
            request = request.header(name.as_str(), value.as_str());
        }
        if let Some(api_key) = &self.api_key {
            request = request.bearer_auth(api_key);
        }

        let response = request
            .send()
            .await
            .map_err(|error| LlmError::Failed(format!("model call failed: {error}")))?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(LlmError::Failed(
                format!("model call failed: HTTP {} {}", status.as_u16(), text)
                    .trim()
                    .to_string(),
            ));
        }
        let body: Completion = response
            .json()
            .await
            .map_err(|error| LlmError::Failed(format!("model call failed: {error}")))?;
        {
            let mut usage = self
                .usage
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            usage.calls += 1;
            if let Some(response_usage) = &body.usage {
                usage.prompt_tokens += response_usage.prompt_tokens;
                usage.completion_tokens += response_usage.completion_tokens;
            }
        }
        Ok(body
            .choices
            .first()
            .and_then(|choice| choice.message.as_ref())
            .and_then(|message| message.content.clone())
            .unwrap_or_default())
    }
}

#[async_trait]
impl Llm for OpenAiLlm {
    fn id(&self) -> &str {
        &self.id
    }

    fn usage(&self) -> Usage {
        *self
            .usage
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    async fn text(&self, system: &str, user: &str) -> Result<String, LlmError> {
        self.complete(system, user, false).await
    }

    async fn json(&self, system: &str, user: &str) -> Result<Value, LlmError> {
        let first = self.complete(system, user, true).await?;
        if let Some(parsed) = parse_json(&first) {
            return Ok(parsed);
        }
        // One repair attempt: ask for the same answer as strict JSON.
        let second = self
            .complete(
                &format!("{system}\n\nReply with a single JSON object and nothing else."),
                &format!("{user}\n\nYour previous reply was not valid JSON. Reply with the JSON object only."),
                true,
            )
            .await?;
        if let Some(repaired) = parse_json(&second) {
            return Ok(repaired);
        }
        Err(LlmError::NotJson(second.chars().take(200).collect()))
    }
}

/// A scripted model for tests: give it the replies it should return, in order.
pub struct FakeLlm {
    replies: Vec<Value>,
    index: AtomicUsize,
}

pub fn fake_llm(replies: Vec<Value>) -> FakeLlm {
    FakeLlm {
        replies,
        index: AtomicUsize::new(0),
    }
}

impl FakeLlm {
    fn next(&self) -> String {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let at = index.min(self.replies.len().saturating_sub(1));
        match self.replies.get(at) {
            Some(Value::String(text)) => text.clone(),
            Some(value) => value.to_string(),
            None => String::new(),
        }
    }
}

#[async_trait]
impl Llm for FakeLlm {
    fn id(&self) -> &str {
        "fake"
    }

    fn usage(&self) -> Usage {
        Usage {
            calls: self.index.load(Ordering::SeqCst),
            prompt_tokens: 0,
            completion_tokens: 0,
        }
    }

    async fn json(&self, _system: &str, _user: &str) -> Result<Value, LlmError> {
        let raw = self.next();
        serde_json::from_str(&raw)
            .map_err(|error| LlmError::Failed(format!("model did not return JSON: {error}")))
    }

    async fn text(&self, _system: &str, _user: &str) -> Result<String, LlmError> {
        Ok(self.next())
    }
}

pub fn parse_json(text: &str) -> Option<Value> {
    static FENCED: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"```(?:json)?\s*([\s\S]*?)```").unwrap());
    static BRACES: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"\{[\s\S]*\}").unwrap());

    let trimmed = text.trim();
    let mut candidates = vec![trimmed.to_string()];
    if let Some(captures) = FENCED.captures(trimmed)
        && let Some(inner) = captures.get(1)
    {
        let inner = inner.as_str().trim();
        if !inner.is_empty() {
            candidates.push(inner.to_string());
        }
    }
    if let Some(braces) = BRACES.find(trimmed) {
        candidates.push(braces.as_str().to_string());
    }
    for candidate in candidates {
        if let Ok(parsed) = serde_json::from_str::<Value>(&candidate) {
            return Some(parsed);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_from_fences_and_prose() {
        assert_eq!(parse_json(r#"{"a":1}"#), Some(json!({"a": 1})));
        assert_eq!(
            parse_json("here:\n```json\n{\"a\": 2}\n```\nthanks"),
            Some(json!({"a": 2}))
        );
        assert_eq!(
            parse_json("I think {\"a\": 3} is right"),
            Some(json!({"a": 3}))
        );
        assert_eq!(parse_json("not json at all"), None);
    }

    #[tokio::test]
    async fn fake_llm_returns_replies_in_order() {
        let llm = fake_llm(vec![json!("hello"), json!({"a": 1})]);
        assert_eq!(llm.text("s", "u").await.unwrap(), "hello");
        assert_eq!(llm.json("s", "u").await.unwrap(), json!({"a": 1}));
        assert_eq!(llm.usage().calls, 2);
    }
}
