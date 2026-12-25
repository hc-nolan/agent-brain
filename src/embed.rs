//! Embeddings, for the optional vector half of recall.
//!
//! Two providers: an OpenAI-compatible `/embeddings` endpoint (any hosted or
//! local server), and a deterministic hashing embedder that needs no network and
//! no model — the latter exists so tests, the committed demo store, and offline
//! judges all behave identically.
//!
//! A brain is pinned to the embedder's dimension when its vector index is
//! created, so the provider id is recorded next to the schema version.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;

pub type Vector = Vec<f64>;

#[async_trait]
pub trait Embedder: Send + Sync {
    /// Stable id recorded with the store; changing it means a new store.
    fn id(&self) -> &str;
    fn dim(&self) -> usize;
    /// Score below which a neighbour is not about the query. Relate scores cosine
    /// as `(1 + cosine) / 2`, so orthogonal vectors score 0.5, not 0.
    ///
    /// Models differ in how much affinity they assign to unrelated text: bge-small
    /// puts any two sentences of English at ~0.7, so a nearest-neighbour search over
    /// four facts always returns three of them, and a query about petrol comes back
    /// holding a note about impassable terrain. A per-embedder floor is what turns
    /// "nearest" into "related".
    fn relevance_floor(&self) -> f64;
    /// Score at which two entries say the same thing. Measured with bge-m3 on 277
    /// real entries: restatements score 0.92 and up, siblings on one topic below.
    fn duplicate_floor(&self) -> f64 {
        0.92
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vector>, EmbedError>;

    /// Embed a recall query. Instruction-aware models (Qwen3-Embedding and
    /// similar) expect a task prefix on queries but none on stored documents, so
    /// the OpenAI embedder overrides this to prepend one when configured.
    async fn embed_query(&self, query: &str) -> Result<Vector, EmbedError> {
        self.embed(&[query.to_string()])
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| EmbedError::Request("embedder returned no query vector".into()))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("embeddings failed: HTTP {status} {body}")]
    Http { status: u16, body: String },
    #[error("embeddings request failed: {0}")]
    Request(String),
    #[error("embedder returned {got} dimensions, the brain was built for {want}")]
    Dim { got: usize, want: usize },
    #[error("dim must be positive")]
    InvalidDim,
}

#[derive(Debug, Clone)]
pub struct OpenAiEmbedderOptions {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub dim: usize,
    pub timeout_ms: Option<u64>,
    /// Overrides [`DEFAULT_OPENAI_FLOOR`]; the right value depends on the model.
    pub relevance_floor: Option<f64>,
    /// Prepended to recall queries only, never to documents. `None` embeds the
    /// query as written.
    pub query_prefix: Option<String>,
}

/// Cosine 0.3, what text-embedding-3-small needs to stop returning everything, on
/// Relate's `(1 + cosine) / 2` score scale.
pub const DEFAULT_OPENAI_FLOOR: f64 = 0.65;

/// An OpenAI-compatible `/embeddings` client.
pub struct OpenAiEmbedder {
    id: String,
    base: String,
    api_key: Option<String>,
    model: String,
    dim: usize,
    timeout: Duration,
    relevance_floor: f64,
    query_prefix: Option<String>,
    client: reqwest::Client,
}

pub fn openai_embedder(options: OpenAiEmbedderOptions) -> OpenAiEmbedder {
    let base = options.base_url.trim_end_matches('/').to_string();
    let dim = options.dim;
    OpenAiEmbedder {
        id: format!("openai:{}:{}", options.model, dim),
        base,
        api_key: options.api_key,
        model: options.model,
        dim,
        timeout: Duration::from_millis(options.timeout_ms.unwrap_or(20_000)),
        relevance_floor: options.relevance_floor.unwrap_or(DEFAULT_OPENAI_FLOOR),
        query_prefix: options.query_prefix,
        client: reqwest::Client::new(),
    }
}

#[derive(Deserialize)]
struct EmbedResponse {
    #[serde(default)]
    data: Vec<EmbedDatum>,
}

#[derive(Deserialize)]
struct EmbedDatum {
    #[serde(default)]
    embedding: Vec<f64>,
    #[serde(default)]
    index: usize,
}

#[async_trait]
impl Embedder for OpenAiEmbedder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn relevance_floor(&self) -> f64 {
        self.relevance_floor
    }

    async fn embed_query(&self, query: &str) -> Result<Vector, EmbedError> {
        let text = match &self.query_prefix {
            Some(prefix) => format!("{prefix}{query}"),
            None => query.to_string(),
        };
        self.embed(&[text])
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| EmbedError::Request("embedder returned no query vector".into()))
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vector>, EmbedError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut request = self
            .client
            .post(format!("{}/embeddings", self.base))
            .timeout(self.timeout)
            .json(&json!({ "model": self.model, "input": texts }));
        if let Some(api_key) = &self.api_key {
            request = request.bearer_auth(api_key);
        }
        let response = request
            .send()
            .await
            .map_err(|error| EmbedError::Request(error.to_string()))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(EmbedError::Http {
                status: status.as_u16(),
                body,
            });
        }
        let body: EmbedResponse = response
            .json()
            .await
            .map_err(|error| EmbedError::Request(error.to_string()))?;
        let mut rows = body.data;
        rows.sort_by_key(|row| row.index);
        let vectors: Vec<Vector> = rows.into_iter().map(|row| row.embedding).collect();
        for vector in &vectors {
            if vector.len() != self.dim {
                return Err(EmbedError::Dim {
                    got: vector.len(),
                    want: self.dim,
                });
            }
        }
        Ok(vectors)
    }
}

/// Deterministic embeddings with no model: tokens are hashed into buckets and the
/// vector is L2-normalised. It is a bag of words, not semantics — good enough to
/// prove the plumbing, and honest about being weak.
pub struct HashingEmbedder {
    id: String,
    dim: usize,
}

pub fn hashing_embedder(dim: usize) -> Result<HashingEmbedder, EmbedError> {
    if dim == 0 {
        return Err(EmbedError::InvalidDim);
    }
    Ok(HashingEmbedder {
        id: format!("hash:{dim}"),
        dim,
    })
}

#[async_trait]
impl Embedder for HashingEmbedder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn relevance_floor(&self) -> f64 {
        // Random-ish buckets: unrelated text lands near 0.
        0.12
    }

    fn duplicate_floor(&self) -> f64 {
        // Word overlap, not meaning: ask for nearly the same words.
        0.95
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vector>, EmbedError> {
        Ok(texts.iter().map(|text| hash_text(text, self.dim)).collect())
    }
}

fn hash_text(text: &str, dim: usize) -> Vector {
    let mut vector = vec![0.0f64; dim];
    for token in tokenize(&text.to_lowercase()) {
        vector[(fnv(token) as usize) % dim] += 1.0;
    }
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    let norm = if norm == 0.0 || norm.is_nan() {
        1.0
    } else {
        norm
    };
    vector.into_iter().map(|value| value / norm).collect()
}

/// Split on `[^\p{L}\p{N}_]+` after lowercasing, dropping empty pieces.
fn tokenize(text: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    for (index, ch) in text.char_indices() {
        let keep = ch.is_alphanumeric() || ch == '_';
        match (keep, start) {
            (true, None) => start = Some(index),
            (false, Some(at)) => {
                tokens.push(&text[at..index]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(at) = start {
        tokens.push(&text[at..]);
    }
    tokens
}

fn fnv(text: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for code in text.encode_utf16() {
        hash ^= code as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn hashing_is_deterministic_and_normalised() {
        let embedder = hashing_embedder(16).unwrap();
        assert_eq!(embedder.id(), "hash:16");
        assert_eq!(embedder.dim(), 16);
        let first = embedder
            .embed(&["Convoy Benghazi fuel".into()])
            .await
            .unwrap();
        let second = embedder
            .embed(&["convoy   benghazi FUEL".into()])
            .await
            .unwrap();
        assert_eq!(first, second);
        let norm: f64 = first[0]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        let empty = embedder.embed(&["   ".into()]).await.unwrap();
        assert_eq!(empty[0], vec![0.0; 16]);
        assert!(matches!(hashing_embedder(0), Err(EmbedError::InvalidDim)));
        assert_eq!(embedder.embed(&[]).await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn query_prefix_applies_to_queries_only() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let body = loop {
                    let n = socket.read(&mut chunk).await.unwrap();
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(split) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let headers = String::from_utf8_lossy(&buf[..split]).to_lowercase();
                    let length: usize = headers
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length: "))
                        .and_then(|value| value.trim().parse().ok())
                        .unwrap_or(0);
                    if buf.len() >= split + 4 + length {
                        break buf[split + 4..split + 4 + length].to_vec();
                    }
                };
                let response = "{\"data\":[{\"embedding\":[0.1,0.2],\"index\":0}]}";
                socket
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{response}",
                            response.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                bodies.push(String::from_utf8(body).unwrap());
            }
            bodies
        });

        let embedder = openai_embedder(OpenAiEmbedderOptions {
            base_url: format!("http://{addr}/v1"),
            api_key: None,
            model: "m".into(),
            dim: 2,
            timeout_ms: None,
            relevance_floor: None,
            query_prefix: Some("Instruct: x\nQuery: ".into()),
        });
        embedder.embed(&["doc".into()]).await.unwrap();
        let query = embedder.embed_query("q").await.unwrap();
        assert_eq!(query, vec![0.1, 0.2]);
        let bodies = server.await.unwrap();
        assert!(bodies[0].contains("\"doc\"") && !bodies[0].contains("Instruct"));
        assert!(bodies[1].contains("Instruct: x\\nQuery: q"));
    }
}
