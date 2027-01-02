//! The joined host's end: joining, and requests over an encrypted session.

use super::{
    Code, HANDSHAKE, JOIN, JoinRequest, KEY_PATH, Keypair, MESSAGE, PATH, REQUEST, ReplyHead,
    RequestHead, SESSION_ID, SecureError, decode, encode, framed, message, open, random, read_json,
    seal, unframed, write_json,
};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use snow::StatelessTransportState;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

const JOINED: &str = "join.json";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(2);
/// Well within the hour the brain keeps an idle session.
const SESSION_LIFE: Duration = Duration::from_secs(1800);

/// What a host keeps from joining: its keypair and the brain's key.
#[derive(Clone, Serialize, Deserialize)]
pub struct Joined {
    keys: Keypair,
    brain_key: String,
    pub name: String,
}

/// The record of having joined a brain, if this host has.
pub fn joined(root: &Path) -> Result<Option<Joined>, SecureError> {
    read_json(&root.join(JOINED))
}

#[derive(Debug, thiserror::Error)]
pub enum ChannelError {
    /// The brain did not act on the request.
    #[error("{0}")]
    NotSent(String),
    /// It may have.
    #[error("{0}")]
    Failed(String),
}

pub struct Reply {
    pub status: u16,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

struct Session {
    id: [u8; SESSION_ID],
    transport: StatelessTransportState,
    next: AtomicU64,
    opened: Instant,
}

pub struct Channel {
    base: String,
    client: reqwest::Client,
    joined: Joined,
    session: Mutex<Option<Arc<Session>>>,
}

impl Channel {
    pub fn new(base: &str, joined: Joined) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(600))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base: base.trim_end_matches('/').to_string(),
            client,
            joined,
            session: Mutex::new(None),
        }
    }

    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<Reply, ChannelError> {
        let not_sent = |error: SecureError| ChannelError::NotSent(error.to_string());
        let head = RequestHead {
            id: encode(&random::<16>().map_err(not_sent)?),
            method: method.into(),
            path: path.into(),
        };
        let plain = framed(&head, body).map_err(not_sent)?;
        // Once posted, the request may have run: only a sealed reply says
        // otherwise, as anyone can forge the rest.
        let mut posted = false;
        loop {
            let unsent = |error: ChannelError| match error {
                ChannelError::NotSent(text) if posted => ChannelError::Failed(text),
                other => other,
            };
            let session = self.session().await.map_err(unsent)?;
            let number = session.next.fetch_add(1, Ordering::Relaxed);
            let sealed = seal(&session.transport, number, &plain)
                .map_err(|error| unsent(not_sent(error)))?;
            let message = [&[REQUEST][..], &session.id, &number.to_be_bytes(), &sealed].concat();
            let (status, answer) = self.post(message, timeout).await.map_err(unsent)?;
            // The brain forgets sessions when it restarts. Sending the same
            // request again is safe, whatever refused it: the brain runs it once.
            if !status.is_success() && !posted {
                posted = true;
                self.forget(&session).await;
                continue;
            }
            if !status.is_success() {
                return Err(ChannelError::Failed(refusal(status, &answer)));
            }
            let failed = |error: SecureError| ChannelError::Failed(error.to_string());
            let plain = open(&session.transport, number, &answer).map_err(failed)?;
            let (head, body) = unframed::<ReplyHead>(&plain).map_err(failed)?;
            // The API itself never answers 403 here, so this host is not listed.
            if head.status == StatusCode::FORBIDDEN.as_u16() && path != JOIN {
                return Err(ChannelError::NotSent(refusal(StatusCode::FORBIDDEN, body)));
            }
            return Ok(Reply {
                status: head.status,
                content_type: head.content_type,
                body: body.to_vec(),
            });
        }
    }

    async fn session(&self) -> Result<Arc<Session>, ChannelError> {
        let mut current = self.session.lock().await;
        if let Some(session) = current.as_ref()
            && session.opened.elapsed() < SESSION_LIFE
        {
            return Ok(session.clone());
        }
        let session = Arc::new(self.handshake().await?);
        *current = Some(session.clone());
        Ok(session)
    }

    async fn forget(&self, stale: &Arc<Session>) {
        let mut current = self.session.lock().await;
        if current
            .as_ref()
            .is_some_and(|session| Arc::ptr_eq(session, stale))
        {
            *current = None;
        }
    }

    async fn handshake(&self) -> Result<Session, ChannelError> {
        let not_sent = |error: SecureError| ChannelError::NotSent(error.to_string());
        let private = decode(&self.joined.keys.private).map_err(not_sent)?;
        let brain = decode(&self.joined.brain_key).map_err(not_sent)?;
        let mut noise = Keypair::builder(&private)
            .and_then(|builder| Ok(builder.remote_public_key(&brain)?.build_initiator()?))
            .map_err(not_sent)?;
        let mut buffer = vec![0; MESSAGE];
        let size = noise
            .write_message(&[], &mut buffer)
            .map_err(|error| not_sent(error.into()))?;
        let opening = [&[HANDSHAKE][..], &buffer[..size]].concat();
        let (status, answer) = self
            .post(opening, HANDSHAKE_TIMEOUT)
            .await
            .map_err(|error| ChannelError::NotSent(error.to_string()))?;
        if !status.is_success() {
            return Err(ChannelError::NotSent(refusal(status, &answer)));
        }
        let (id, reply) = answer
            .split_first_chunk::<SESSION_ID>()
            .ok_or_else(|| ChannelError::NotSent("handshake reply cut short".into()))?;
        noise
            .read_message(reply, &mut buffer)
            .map_err(|_| ChannelError::NotSent("the brain's key has changed".into()))?;
        Ok(Session {
            id: *id,
            transport: noise
                .into_stateless_transport_mode()
                .map_err(|error| not_sent(error.into()))?,
            next: AtomicU64::new(0),
            opened: Instant::now(),
        })
    }

    async fn post(
        &self,
        body: Vec<u8>,
        timeout: Duration,
    ) -> Result<(StatusCode, Vec<u8>), ChannelError> {
        let sent = self
            .client
            .post(format!("{}{PATH}", self.base))
            .timeout(timeout)
            .body(body)
            .send()
            .await;
        let response = match sent {
            Ok(response) => response,
            Err(error) if error.is_connect() => {
                return Err(ChannelError::NotSent(error.to_string()));
            }
            Err(error) => return Err(ChannelError::Failed(error.to_string())),
        };
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|error| ChannelError::Failed(error.to_string()))?;
        Ok((status, bytes.to_vec()))
    }
}

fn refusal(status: StatusCode, answer: &[u8]) -> String {
    let reason = serde_json::from_slice::<Value>(answer)
        .ok()
        .and_then(|value| value["error"].as_str().map(String::from))
        .unwrap_or_else(|| "refused".into());
    format!("{reason} (HTTP {})", status.as_u16())
}

/// Spends `code` at the brain at `url` and keeps what further requests need
/// under `root`. Nothing is kept unless the brain admits this host.
pub async fn join(root: &Path, url: &str, code: &str, name: &str) -> Result<(), SecureError> {
    let code = Code::parse(code)?;
    let base = url.trim_end_matches('/');
    let offered: Value = reqwest::Client::new()
        .get(format!("{base}{KEY_PATH}"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|error| message(format!("cannot reach a brain at {base}: {error}")))?
        .json()
        .await
        .map_err(|error| message(format!("{base} did not answer as a brain: {error}")))?;
    let brain_key = offered["key"].as_str().unwrap_or_default().to_string();
    if Code::fingerprint_of(&decode(&brain_key)?) != code.fingerprint {
        return Err(message(
            "the brain there does not hold the key this code was made for; nothing was sent to it",
        ));
    }
    let joined = Joined {
        keys: Keypair::generate()?,
        brain_key,
        name: name.trim().to_string(),
    };
    let request = serde_json::to_vec(&JoinRequest {
        secret: encode(&code.secret),
        name: joined.name.clone(),
    })?;
    let reply = Channel::new(base, joined.clone())
        .request("POST", JOIN, &request, Duration::from_secs(10))
        .await
        .map_err(|error| message(error.to_string()))?;
    if reply.status != StatusCode::OK.as_u16() {
        let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::BAD_REQUEST);
        return Err(message(refusal(status, &reply.body)));
    }
    write_json(&root.join(JOINED), &joined)
}
