//! The brain's end: handshakes, open sessions, and the API behind them.

use super::{
    HANDSHAKE, JOIN, JoinRequest, KEY_PATH, Keypair, MESSAGE, PATH, REQUEST, ReplyHead,
    RequestHead, SESSION_ID, SecureError, admit, decode, encode, framed, hosts, message, open,
    random, seal, server_key, unframed,
};
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use snow::StatelessTransportState;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tower::ServiceExt;

/// The largest request body, sealed.
const MAX_SEALED: usize = 17 * 1024 * 1024;
const MAX_REPLY: usize = 64 * 1024 * 1024;
const IDLE: Duration = Duration::from_secs(3600);
/// Anyone can open a session, so those no joined host has used yet are capped
/// apart and cannot push out the ones in use.
const MAX_UNPROVEN: usize = 64;
const MAX_PROVEN: usize = 256;
/// How far behind the newest request a late one is still taken.
const WINDOW: usize = 1024;
const REMEMBERED: usize = 4096;
const MAX_ID: usize = 64;

#[derive(Clone)]
struct Secure {
    root: Arc<PathBuf>,
    api: Router,
    sessions: Arc<Mutex<HashMap<[u8; SESSION_ID], Arc<Session>>>>,
    done: Arc<Mutex<Done>>,
}

/// Ids of the latest requests run, in any session. A host whose reply is lost to
/// a forged "no such session" sends the same request again in a new one.
#[derive(Default)]
struct Done {
    ids: HashSet<String>,
    order: VecDeque<String>,
}

impl Done {
    /// Whether `id` is new.
    fn record(&mut self, id: &str) -> bool {
        if !self.ids.insert(id.to_string()) {
            return false;
        }
        self.order.push_back(id.to_string());
        if self.order.len() > REMEMBERED
            && let Some(oldest) = self.order.pop_front()
        {
            self.ids.remove(&oldest);
        }
        true
    }
}

struct Session {
    transport: StatelessTransportState,
    peer: String,
    used: Mutex<Used>,
}

struct Used {
    last: Instant,
    proven: bool,
    /// Request numbers below this are refused.
    floor: u64,
    seen: BTreeSet<u64>,
}

impl Used {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            proven: false,
            floor: 0,
            seen: BTreeSet::new(),
        }
    }

    /// Accepts each request number once.
    fn take(&mut self, number: u64) -> bool {
        if number < self.floor || !self.seen.insert(number) {
            return false;
        }
        if self.seen.len() > WINDOW
            && let Some(oldest) = self.seen.pop_first()
        {
            self.floor = oldest + 1;
        }
        self.last = Instant::now();
        true
    }
}

/// `POST /v1/secure`, serving `api` to the hosts listed under `root`.
pub fn router(root: Arc<PathBuf>, api: Router) -> Router {
    let state = Secure {
        root,
        api,
        sessions: Arc::default(),
        done: Arc::default(),
    };
    Router::new()
        .route(KEY_PATH, get(key))
        .route(PATH, post(receive))
        .layer(DefaultBodyLimit::max(MAX_SEALED))
        .with_state(state)
}

fn refused(status: StatusCode, reason: impl Into<String>) -> Response {
    (status, Json(json!({ "error": reason.into() }))).into_response()
}

async fn key(State(state): State<Secure>) -> Response {
    match server_key(&state.root) {
        Ok(key) => Json(json!({ "key": key.public })).into_response(),
        Err(error) => refused(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
    }
}

async fn receive(State(state): State<Secure>, body: Bytes) -> Response {
    let answer = match body.split_first() {
        Some((&HANDSHAKE, handshake)) => state.handshake(handshake),
        Some((&REQUEST, request)) => return state.request(request).await,
        _ => Err(message("unknown message")),
    };
    match answer {
        Ok(bytes) => bytes.into_response(),
        Err(error) => refused(StatusCode::BAD_REQUEST, error.to_string()),
    }
}

impl Secure {
    /// Answers a handshake with a session id and the second Noise message.
    fn handshake(&self, received: &[u8]) -> Result<Vec<u8>, SecureError> {
        let private = decode(&server_key(&self.root)?.private)?;
        let mut noise = Keypair::builder(&private)?.build_responder()?;
        let mut buffer = vec![0; MESSAGE];
        noise.read_message(received, &mut buffer)?;
        let peer = encode(
            noise
                .get_remote_static()
                .ok_or_else(|| message("handshake without a key"))?,
        );
        let size = noise.write_message(&[], &mut buffer)?;
        let id: [u8; SESSION_ID] = random()?;
        let session = Session {
            transport: noise.into_stateless_transport_mode()?,
            peer,
            used: Mutex::new(Used::new()),
        };
        self.remember(id, session);
        Ok([&id[..], &buffer[..size]].concat())
    }

    fn remember(&self, id: [u8; SESSION_ID], session: Session) {
        let mut sessions = lock(&self.sessions);
        sessions.retain(|_, session| lock(&session.used).last.elapsed() < IDLE);
        for (proven, limit) in [(false, MAX_UNPROVEN - 1), (true, MAX_PROVEN)] {
            let mut ages: Vec<_> = sessions
                .iter()
                .filter_map(|(id, session)| {
                    let used = lock(&session.used);
                    (used.proven == proven).then_some((used.last, *id))
                })
                .collect();
            ages.sort_unstable();
            for (_, id) in ages.iter().take(ages.len().saturating_sub(limit)) {
                sessions.remove(id);
            }
        }
        sessions.insert(id, Arc::new(session));
    }

    /// Runs one sealed request against the API and seals what it answers.
    async fn request(&self, received: &[u8]) -> Response {
        let Some((id, rest)) = received.split_first_chunk::<SESSION_ID>() else {
            return refused(StatusCode::BAD_REQUEST, "request cut short");
        };
        let Some((number, sealed)) = rest.split_first_chunk::<8>() else {
            return refused(StatusCode::BAD_REQUEST, "request cut short");
        };
        let number = u64::from_be_bytes(*number);
        let Some(session) = lock(&self.sessions).get(id).cloned() else {
            return refused(StatusCode::UNAUTHORIZED, "no such session");
        };
        let Ok(plain) = open(&session.transport, number, sealed) else {
            return refused(StatusCode::BAD_REQUEST, "cannot decrypt the request");
        };
        if !lock(&session.used).take(number) {
            return refused(StatusCode::BAD_REQUEST, "request already received");
        }
        let (head, body) = match unframed::<RequestHead>(&plain) {
            Ok(parts) => parts,
            Err(error) => return refused(StatusCode::BAD_REQUEST, error.to_string()),
        };
        if head.id.len() > MAX_ID {
            return refused(StatusCode::BAD_REQUEST, "request id too long");
        }
        let reply = if head.path == JOIN {
            self.join(body, &session.peer).await
        } else {
            // Read each time, so that revoking a host takes effect at once.
            match hosts(&self.root) {
                Ok(hosts) if hosts.iter().any(|host| host.key == session.peer) => {
                    lock(&session.used).proven = true;
                    if lock(&self.done).record(&head.id) {
                        self.call(&head, body).await
                    } else {
                        answered(StatusCode::CONFLICT, "request already run")
                    }
                }
                // Sealed, so that the host can trust nothing was done.
                Ok(_) => answered(StatusCode::FORBIDDEN, "this host has not joined"),
                Err(error) => Err(error),
            }
        };
        match reply.and_then(|plain| seal(&session.transport, number, &plain)) {
            Ok(sealed) => sealed.into_response(),
            Err(error) => refused(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
        }
    }

    async fn join(&self, body: &[u8], peer: &str) -> Result<Vec<u8>, SecureError> {
        let request: JoinRequest = serde_json::from_slice(body)?;
        let (root, peer) = (self.root.clone(), peer.to_string());
        // Waiting for the file lock must not hold up the daemon.
        let (request, admitted) = tokio::task::spawn_blocking(move || {
            let admitted = admit(&root, &request, &peer);
            (request, admitted)
        })
        .await
        .map_err(|error| message(error.to_string()))?;
        match admitted {
            Ok(()) => {
                eprintln!("agent-brain: host {:?} joined", request.name.trim());
                answered(StatusCode::OK, "joined")
            }
            Err(error) => answered(StatusCode::FORBIDDEN, &error.to_string()),
        }
    }

    async fn call(&self, head: &RequestHead, body: &[u8]) -> Result<Vec<u8>, SecureError> {
        let request = Request::builder()
            .method(head.method.as_str())
            .uri(head.path.as_str())
            .body(Body::from(body.to_vec()))
            .map_err(|error| message(format!("invalid request: {error}")))?;
        let response = match self.api.clone().oneshot(request).await {
            Ok(response) => response,
            Err(never) => match never {},
        };
        let head = ReplyHead {
            status: response.status().as_u16(),
            content_type: response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(String::from),
        };
        let body = to_bytes(response.into_body(), MAX_REPLY)
            .await
            .map_err(|error| message(format!("reply too large: {error}")))?;
        framed(&head, &body)
    }
}

/// A reply of this module's own, to be sealed like the API's.
fn answered(status: StatusCode, text: &str) -> Result<Vec<u8>, SecureError> {
    let head = ReplyHead {
        status: status.as_u16(),
        content_type: Some("application/json".into()),
    };
    let key = if status.is_success() { "ok" } else { "error" };
    framed(&head, &serde_json::to_vec(&json!({ key: text }))?)
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_request_id_is_noticed_until_it_ages_out() {
        let mut done = Done::default();
        assert!(done.record("first"));
        assert!(!done.record("first"));
        for number in 0..REMEMBERED {
            assert!(done.record(&number.to_string()));
        }
        assert!(done.record("first"));
    }

    #[test]
    fn a_request_number_is_accepted_once() {
        let mut used = Used::new();
        assert!(used.take(5));
        assert!(!used.take(5));
        assert!(used.take(3), "requests may arrive out of order");
        for number in 10..10 + WINDOW as u64 {
            assert!(used.take(number));
        }
        assert!(!used.take(4), "too old to tell whether it was seen");
    }
}
