//! Remote gateway mode.
//!
//! A daemon configured with `AGENT_BRAIN_REMOTE_URL` sits in front of a local
//! fallback store. Requests are forwarded to the remote brain when it is
//! reachable; when it is not, hooks and recalls are served by the local store.
//! Events captured while offline are later synced back to the remote brain.

use crate::brain::Brain;
use crate::secure::client::{Channel, ChannelError, Joined, Reply};
use crate::server::AppState;
use crate::transcripts::{EventRow, SessionRow};
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Mutex as AsyncMutex;

const MAX_FORWARD_BYTES: usize = 16 * 1024 * 1024;
const HEALTH_TIMEOUT: Duration = Duration::from_millis(650);
const HEALTH_CACHE: Duration = Duration::from_secs(1);
const MAX_SYNC_FAILURES_BEFORE_RESUMING: usize = 3;

enum ForwardError {
    /// The connection could not be established, so the request was not sent.
    Connect(String),
    /// The request may have reached the remote; never blindly replay it locally.
    Failed(String),
}

impl ForwardError {
    fn text(&self) -> &str {
        match self {
            Self::Connect(text) | Self::Failed(text) => text,
        }
    }
}

pub struct Gateway {
    base: String,
    client: reqwest::Client,
    /// Set when this host has joined the remote brain.
    channel: Option<Channel>,
    pending_sync: AtomicBool,
    sync_failures: AtomicUsize,
    availability: Mutex<Option<(Instant, bool)>>,
}

impl Gateway {
    pub fn new(base: &str) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(600))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base: base.trim_end_matches('/').to_string(),
            client,
            channel: None,
            // Until the worker proves the local store is fully synced, serve
            // locally so a restarted gateway cannot race a pending replay.
            pending_sync: AtomicBool::new(true),
            sync_failures: AtomicUsize::new(0),
            availability: Mutex::new(None),
        }
    }

    pub fn with_joined(mut self, joined: Joined) -> Self {
        self.channel = Some(Channel::new(&self.base, joined));
        self
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn is_pending(&self) -> bool {
        self.pending_sync.load(Ordering::Acquire)
    }

    pub fn mark_pending(&self) {
        self.pending_sync.store(true, Ordering::Release);
        self.sync_failures.store(0, Ordering::Release);
    }

    pub fn last_reachable(&self) -> Option<bool> {
        self.availability
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .map(|(_, reachable)| reachable)
    }

    fn clear_pending(&self) {
        self.pending_sync.store(false, Ordering::Release);
        self.sync_failures.store(0, Ordering::Release);
    }

    pub async fn available(&self) -> bool {
        if let Some(cached) = *self
            .availability
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            let (at, reachable) = cached;
            if at.elapsed() < HEALTH_CACHE {
                return reachable;
            }
        }
        let reachable = self.probe().await;
        *self
            .availability
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((Instant::now(), reachable));
        reachable
    }

    async fn probe(&self) -> bool {
        let url = format!("{}/health", self.base);
        let response = match self.client.get(url).timeout(HEALTH_TIMEOUT).send().await {
            Ok(response) => response,
            Err(_) => return false,
        };
        if !response.status().is_success() {
            return false;
        }
        let body: Value = match response.json().await {
            Ok(body) => body,
            Err(_) => return false,
        };
        body.get("ok").and_then(Value::as_bool) == Some(true)
    }

    async fn forward(
        &self,
        method: &Method,
        uri: &Uri,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<Response, ForwardError> {
        let path = uri
            .path_and_query()
            .map(|value| value.as_str())
            .unwrap_or("/");
        let timeout = if uri.path().ends_with("/v1/reflect") {
            Duration::from_secs(180)
        } else if uri.path().ends_with("/v1/hook") {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(5)
        };
        let reply = self.send(method, path, headers, body, timeout).await?;
        let mut builder = Response::builder().status(reply.status);
        if let Some(content_type) = reply.content_type {
            builder = builder.header(axum::http::header::CONTENT_TYPE, content_type);
        }
        builder
            .body(Body::from(reply.body))
            .map_err(|error| ForwardError::Failed(error.to_string()))
    }

    /// One request to the remote brain, encrypted if this host has joined it.
    async fn send(
        &self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
        body: &[u8],
        timeout: Duration,
    ) -> Result<Reply, ForwardError> {
        if let Some(channel) = &self.channel {
            return channel
                .request(method.as_str(), path, body, timeout)
                .await
                .map_err(|error| match error {
                    ChannelError::NotSent(error) => ForwardError::Connect(error),
                    ChannelError::Failed(error) => ForwardError::Failed(error),
                });
        }
        let url = format!("{}{}", self.base, path);
        let method = reqwest::Method::from_bytes(method.as_str().as_bytes())
            .map_err(|error| ForwardError::Failed(error.to_string()))?;
        let mut request = self.client.request(method, url).timeout(timeout);
        for (name, value) in headers {
            let name_text = name.as_str().to_ascii_lowercase();
            if matches!(
                name_text.as_str(),
                "host"
                    | "origin"
                    | "content-length"
                    | "connection"
                    | "keep-alive"
                    | "proxy-authenticate"
                    | "proxy-authorization"
                    | "te"
                    | "trailer"
                    | "transfer-encoding"
                    | "upgrade"
            ) {
                continue;
            }
            if let (Ok(req_name), Ok(req_value)) = (
                reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
                reqwest::header::HeaderValue::from_bytes(value.as_bytes()),
            ) {
                request = request.header(req_name, req_value);
            }
        }
        if !body.is_empty() {
            request = request.body(body.to_vec());
        }
        let response = match request.send().await {
            Ok(response) => response,
            Err(error) if error.is_connect() => {
                return Err(ForwardError::Connect(error.to_string()));
            }
            Err(error) => return Err(ForwardError::Failed(error.to_string())),
        };
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(String::from);
        let body = response
            .bytes()
            .await
            .map_err(|error| ForwardError::Failed(error.to_string()))?
            .to_vec();
        Ok(Reply {
            status,
            content_type,
            body,
        })
    }

    async fn post_json(&self, path: &str, body: &Value) -> Result<Value, String> {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        let reply = self
            .send(
                &Method::POST,
                path,
                &headers,
                body.to_string().as_bytes(),
                Duration::from_secs(60),
            )
            .await
            .map_err(|error| format!("remote POST {path}: {}", error.text()))?;
        let text = String::from_utf8_lossy(&reply.body);
        if !(200..300).contains(&reply.status) {
            return Err(format!("remote POST {path}: HTTP {}: {text}", reply.status));
        }
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_str(&text).map_err(|error| format!("remote POST {path}: {error}"))
    }

    async fn post_ok(&self, path: &str, body: &Value) -> Result<(), String> {
        self.post_json(path, body).await.map(|_| ())
    }

    async fn get_json<T: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<T, String> {
        let raw = format!("{}{}", self.base, path);
        let mut url = reqwest::Url::parse(&raw).map_err(|error| error.to_string())?;
        {
            let mut pairs = url.query_pairs_mut();
            for (key, value) in query {
                pairs.append_pair(key, value);
            }
        }
        let target = format!("{path}?{}", url.query().unwrap_or_default());
        let reply = self
            .send(
                &Method::GET,
                &target,
                &HeaderMap::new(),
                &[],
                Duration::from_secs(20),
            )
            .await
            .map_err(|error| format!("remote GET {path}: {}", error.text()))?;
        if !(200..300).contains(&reply.status) {
            let text = String::from_utf8_lossy(&reply.body);
            return Err(format!("remote GET {path}: HTTP {}: {text}", reply.status));
        }
        serde_json::from_slice(&reply.body).map_err(|error| error.to_string())
    }
}

pub async fn middleware(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let Some(gateway) = state.gateway.clone() else {
        return next.run(request).await;
    };
    if request.uri().path() == "/health" {
        return next.run(request).await;
    }

    let serve_local = gateway.is_pending() || !gateway.available().await;
    if serve_local {
        return local_with_mark(&gateway, request, next).await;
    }

    let (parts, body) = request.into_parts();
    let bytes = match to_bytes(body, MAX_FORWARD_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("request body too large: {error}"),
            )
                .into_response();
        }
    };
    match gateway
        .forward(&parts.method, &parts.uri, &parts.headers, &bytes)
        .await
    {
        Ok(response) => response,
        Err(ForwardError::Connect(error)) => {
            eprintln!(
                "agent-brain gateway: using local brain, the remote did not take the request: {error}"
            );
            let request = Request::from_parts(parts, Body::from(bytes));
            local_with_mark(&gateway, request, next).await
        }
        Err(ForwardError::Failed(error)) => {
            eprintln!("agent-brain gateway: remote request failed: {error}");
            (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": format!("remote request failed: {error}") })),
            )
                .into_response()
        }
    }
}

async fn local_with_mark(gateway: &Gateway, request: Request, next: Next) -> Response {
    let mutating = is_mutating(request.method(), request.uri().path());
    let response = next.run(request).await;
    if mutating && response.status().is_success() {
        gateway.mark_pending();
    }
    response
}

fn is_mutating(method: &Method, path: &str) -> bool {
    if method != Method::POST {
        return false;
    }
    let Some(action) = path.strip_prefix("/v1/") else {
        return false;
    };
    !matches!(action, "recall" | "search")
}

/// Forward locally captured fallback transcripts to the remote brain once it is
/// reachable again. Called from the daemon worker tick.
pub async fn sync_tick(state: &AppState) {
    let Some(gateway) = state.gateway.clone() else {
        return;
    };
    if !gateway.available().await {
        return;
    }
    let handle = match crate::server::brain_for(state).await {
        Ok(handle) => handle,
        Err(error) => {
            eprintln!(
                "agent-brain gateway sync: cannot open local brain: {}",
                error.message
            );
            return;
        }
    };
    let failure = match sync_pending(&gateway, &handle).await {
        Ok(true) => {
            gateway.clear_pending();
            return;
        }
        Ok(false) => "local fallback still has unsynced data".to_string(),
        Err(error) => error,
    };
    let failures = gateway.sync_failures.fetch_add(1, Ordering::AcqRel) + 1;
    eprintln!("agent-brain gateway sync: {failure} (attempt {failures})");
    if failures >= MAX_SYNC_FAILURES_BEFORE_RESUMING {
        eprintln!(
            "agent-brain gateway: resuming remote forwarding while still retrying local sync"
        );
        gateway.clear_pending();
    }
}

struct SyncBatch {
    session: SessionRow,
    events: Vec<EventRow>,
    needs_end: bool,
    needs_encode: bool,
    encode_requested_at: Option<String>,
    local_base_turn: i64,
}

async fn sync_pending(gateway: &Gateway, handle: &Arc<AsyncMutex<Brain>>) -> Result<bool, String> {
    let batches = {
        let brain = handle.lock().await;
        let sessions = brain
            .transcripts
            .sessions()
            .map_err(|error| error.to_string())?;
        let mut batches = Vec::new();
        for session in sessions {
            if session.id.trim().is_empty() {
                continue;
            }
            let (synced_seq, synced_end_at) = brain
                .transcripts
                .sync_state(&session.id)
                .map_err(|error| error.to_string())?;
            let events = brain
                .transcripts
                .read(&session.id, synced_seq + 1, i64::MAX)
                .map_err(|error| error.to_string())?;
            let needs_end = session
                .ended_at
                .as_deref()
                .is_some_and(|end| synced_end_at.as_deref() != Some(end));
            let encode_requested_at = brain
                .transcripts
                .encode_requested_at(&session.id)
                .map_err(|error| error.to_string())?;
            let needs_encode = encode_requested_at.is_some();
            if events.is_empty() && !needs_end && !needs_encode {
                continue;
            }
            let local_base_turn = if synced_seq >= 0 {
                brain
                    .transcripts
                    .read(&session.id, 0, synced_seq)
                    .map_err(|error| error.to_string())?
                    .iter()
                    .filter_map(|event| event.turn)
                    .max()
                    .unwrap_or(0)
            } else {
                0
            };
            batches.push(SyncBatch {
                session,
                events,
                needs_end,
                needs_encode,
                encode_requested_at,
                local_base_turn,
            });
        }
        batches
    };

    let mut had_errors = false;
    for batch in batches {
        if let Err(error) = sync_batch(gateway, handle, &batch).await {
            eprintln!(
                "agent-brain gateway sync: session {} failed: {error}",
                batch.session.id
            );
            had_errors = true;
        }
    }

    let remaining = {
        let brain = handle.lock().await;
        brain
            .transcripts
            .has_unsynced()
            .map_err(|error| error.to_string())?
    };
    Ok(!remaining && !had_errors)
}

async fn sync_batch(
    gateway: &Gateway,
    handle: &Arc<AsyncMutex<Brain>>,
    batch: &SyncBatch,
) -> Result<(), String> {
    let session = &batch.session;
    gateway
        .post_ok(
            "/v1/session",
            &json!({
                "id": session.id,
                "agent": session.agent,
                "project": session.project,
                "cwd": session.cwd,
                "branch": session.branch,
                "at": session.started_at,
            }),
        )
        .await?;

    if !batch.events.is_empty() {
        let remote_events: Vec<EventRow> = gateway
            .get_json(
                "/v1/read",
                &[
                    ("session", session.id.as_str()),
                    ("from", "0"),
                    ("to", "10000"),
                ],
            )
            .await?;
        let maxseq: Value = gateway
            .get_json("/v1/maxseq", &[("session", session.id.as_str())])
            .await
            .unwrap_or(Value::Null);
        let remote_max_seq = maxseq
            .get("maxSeq")
            .and_then(Value::as_i64)
            .or_else(|| remote_events.iter().map(|event| event.seq).max())
            .unwrap_or(0);
        let remote_max_turn = remote_events
            .iter()
            .filter_map(|event| event.turn)
            .max()
            .unwrap_or(0);
        let turn_offset = (remote_max_turn - batch.local_base_turn).max(0);
        let overlap = overlap_len(&remote_events, &batch.events);
        let new_events = &batch.events[overlap..];
        if !new_events.is_empty() {
            let mut shifted = Vec::with_capacity(new_events.len());
            for (index, event) in new_events.iter().enumerate() {
                let mut event = event.clone();
                event.seq = remote_max_seq + 1 + index as i64;
                event.turn = event.turn.map(|turn| turn + turn_offset);
                shifted.push(event);
            }
            let response = gateway
                .post_json(
                    "/v1/events",
                    &json!({ "session": session.id, "events": shifted }),
                )
                .await?;
            if let Some(written) = response.get("written").and_then(Value::as_u64)
                && written as usize != shifted.len()
            {
                return Err(format!(
                    "remote accepted {written} of {} events",
                    shifted.len()
                ));
            }
        }
        let last_seq = batch
            .events
            .iter()
            .map(|event| event.seq)
            .max()
            .unwrap_or(0);
        let brain = handle.lock().await;
        brain
            .transcripts
            .sync_mark(&session.id, last_seq)
            .map_err(|error| error.to_string())?;
    }

    if batch.needs_end {
        let ended_at = session.ended_at.clone().unwrap_or_default();
        gateway
            .post_ok(
                "/v1/end",
                &json!({
                    "session": session.id,
                    "summary": session.summary,
                    "at": ended_at,
                }),
            )
            .await?;
        let brain = handle.lock().await;
        brain
            .transcripts
            .sync_mark_end(&session.id, &ended_at)
            .map_err(|error| error.to_string())?;
    }

    if batch.needs_encode && !batch.needs_end {
        gateway
            .post_ok(
                "/v1/hook",
                &json!({
                    "agent": "gateway",
                    "event": "encode",
                    "session": session.id,
                }),
            )
            .await?;
    }
    if let Some(requested_at) = &batch.encode_requested_at {
        let brain = handle.lock().await;
        brain
            .transcripts
            .complete_encode(&session.id, requested_at)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn same_event(a: &EventRow, b: &EventRow) -> bool {
    a.kind == b.kind
        && a.text == b.text
        && a.at == b.at
        && a.turn == b.turn
        && a.side == b.side
        && a.role == b.role
        && a.r#ref == b.r#ref
}

fn overlap_len(remote: &[EventRow], local: &[EventRow]) -> usize {
    if local.is_empty() {
        return 0;
    }
    let mut best = 0;
    for start in 0..remote.len() {
        if !same_event(&remote[start], &local[0]) {
            continue;
        }
        let mut count = 0;
        while start + count < remote.len()
            && count < local.len()
            && same_event(&remote[start + count], &local[count])
        {
            count += 1;
        }
        best = best.max(count);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(seq: i64, text: &str) -> EventRow {
        EventRow {
            seq,
            kind: "user".into(),
            text: text.into(),
            at: Some("2026-01-01T00:00:00Z".into()),
            role: Some("user".into()),
            ..Default::default()
        }
    }

    #[test]
    fn overlap_finds_a_prefix_anywhere_in_remote_history() {
        let local = vec![event(0, "a"), event(1, "b"), event(2, "c")];
        let remote = vec![
            event(0, "a"),
            event(1, "b"),
            event(2, "c"),
            event(3, "d"),
            event(4, "e"),
        ];
        assert_eq!(overlap_len(&remote, &local), 3);
        let remote_advanced = vec![event(0, "a"), event(1, "b"), event(2, "c"), event(3, "new")];
        assert_eq!(overlap_len(&remote_advanced, &local), 3);
        let remote_shifted = vec![event(0, "x"), event(1, "a"), event(2, "b")];
        assert_eq!(overlap_len(&remote_shifted, &local), 2);
    }
}
