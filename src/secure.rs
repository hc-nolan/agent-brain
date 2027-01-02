//! Joining a brain over an untrusted network without TLS.
//!
//! The brain a host joins and each joined host hold a Noise keypair. A host
//! opens a session with an `IK` handshake over `POST /v1/secure`, and its API
//! requests travel encrypted inside it. The brain accepts the keys listed in
//! `hosts.json`; a host gets on that list by presenting a single-use invite
//! code, which also tells it which key the brain must hold.

// Until the channel that uses the rest of this is added.
#![allow(dead_code)]

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use snow::{Builder, StatelessTransportState};
use std::fs::{self, File};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PATTERN: &str = "Noise_IK_25519_ChaChaPoly_BLAKE2s";
const PROLOGUE: &[u8] = b"agent-brain/1";
/// The largest Noise message, and what it holds besides its 16-byte tag.
const MESSAGE: usize = 65535;
const CHUNK: usize = MESSAGE - 16;

pub(crate) const PATH: &str = "/v1/secure";
pub(crate) const KEY_PATH: &str = "/v1/secure/key";
/// The one request a host may make before it has joined.
const JOIN: &str = "/join";
const HANDSHAKE: u8 = 1;
const REQUEST: u8 = 2;
const SESSION_ID: usize = 16;

#[derive(Debug, thiserror::Error)]
pub enum SecureError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("encryption: {0}")]
    Noise(#[from] snow::Error),
    #[error("{0}")]
    Message(String),
}

fn message(text: impl Into<String>) -> SecureError {
    SecureError::Message(text.into())
}

/// A static keypair, base64.
#[derive(Clone, Serialize, Deserialize)]
pub struct Keypair {
    private: String,
    pub public: String,
}

impl Keypair {
    fn generate() -> Result<Self, SecureError> {
        let pair = Builder::new(PATTERN.parse()?).generate_keypair()?;
        Ok(Self {
            private: encode(&pair.private),
            public: encode(&pair.public),
        })
    }

    fn builder<'a>(private: &'a [u8]) -> Result<Builder<'a>, SecureError> {
        Ok(Builder::new(PATTERN.parse()?)
            .prologue(PROLOGUE)?
            .local_private_key(private)?)
    }
}

fn encode(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn decode(text: &str) -> Result<Vec<u8>, SecureError> {
    URL_SAFE_NO_PAD
        .decode(text)
        .map_err(|_| message("not a valid base64 value"))
}

fn random<const N: usize>() -> Result<[u8; N], SecureError> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|error| message(format!("no randomness: {error}")))?;
    Ok(bytes)
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Marks a code, and keeps it from starting with a `-` the CLI would take as a flag.
const CODE_PREFIX: &str = "ab1";

/// What an invite tells the joining host: which key the brain holds, and the
/// secret that admits one host.
struct Code {
    fingerprint: [u8; 16],
    secret: [u8; 16],
}

impl Code {
    fn fingerprint_of(key: &[u8]) -> [u8; 16] {
        let mut fingerprint = [0; 16];
        fingerprint.copy_from_slice(&digest(key)[..16]);
        fingerprint
    }

    fn encode(&self) -> String {
        format!(
            "{CODE_PREFIX}{}",
            encode(&[self.fingerprint, self.secret].concat())
        )
    }

    fn parse(text: &str) -> Result<Self, SecureError> {
        let bytes = text
            .trim()
            .strip_prefix(CODE_PREFIX)
            .and_then(|text| decode(text).ok())
            .unwrap_or_default();
        let (Some(fingerprint), Some(secret)) = (bytes.get(..16), bytes.get(16..)) else {
            return Err(message("that is not an invite code"));
        };
        Ok(Self {
            fingerprint: fingerprint.try_into().expect("16 bytes"),
            secret: secret
                .try_into()
                .map_err(|_| message("that is not an invite code"))?,
        })
    }
}

/// Encrypts `plain` as request or reply `number`, in as many Noise messages as
/// it takes. The total length leads, so a message cut short is noticed.
fn seal(
    transport: &StatelessTransportState,
    number: u64,
    plain: &[u8],
) -> Result<Vec<u8>, SecureError> {
    let length = u32::try_from(plain.len()).map_err(|_| message("message too large"))?;
    let whole = [&length.to_be_bytes()[..], plain].concat();
    let mut sealed = Vec::new();
    let mut buffer = vec![0; MESSAGE];
    for (index, chunk) in whole.chunks(CHUNK).enumerate() {
        let written = transport.write_message(nonce(number, index)?, chunk, &mut buffer)?;
        sealed.extend_from_slice(&(written as u16).to_be_bytes());
        sealed.extend_from_slice(&buffer[..written]);
    }
    Ok(sealed)
}

fn open(
    transport: &StatelessTransportState,
    number: u64,
    mut sealed: &[u8],
) -> Result<Vec<u8>, SecureError> {
    let cut_short = || message("encrypted message cut short");
    let mut whole = Vec::new();
    let mut buffer = vec![0; MESSAGE];
    let mut index = 0;
    while !sealed.is_empty() {
        let (size, rest) = sealed.split_first_chunk::<2>().ok_or_else(cut_short)?;
        let size = usize::from(u16::from_be_bytes(*size));
        let chunk = rest.get(..size).ok_or_else(cut_short)?;
        let read = transport.read_message(nonce(number, index)?, chunk, &mut buffer)?;
        whole.extend_from_slice(&buffer[..read]);
        sealed = &rest[size..];
        index += 1;
    }
    let (length, plain) = whole.split_first_chunk::<4>().ok_or_else(cut_short)?;
    if u32::from_be_bytes(*length) as usize != plain.len() {
        return Err(cut_short());
    }
    Ok(plain.to_vec())
}

/// Each chunk of each message gets its own nonce; a direction has its own key.
fn nonce(number: u64, chunk: usize) -> Result<u64, SecureError> {
    if number >= 1 << 40 || chunk >= 1 << 16 {
        return Err(message("session exhausted"));
    }
    Ok(number << 16 | chunk as u64)
}

#[derive(Serialize, Deserialize)]
struct RequestHead {
    /// The same when a request is sent again.
    id: String,
    method: String,
    path: String,
}

#[derive(Serialize, Deserialize)]
struct ReplyHead {
    status: u16,
    content_type: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct JoinRequest {
    secret: String,
    name: String,
}

/// A line of JSON, then the body as it is.
fn framed(head: &impl Serialize, body: &[u8]) -> Result<Vec<u8>, SecureError> {
    let mut framed = serde_json::to_vec(head)?;
    framed.push(b'\n');
    framed.extend_from_slice(body);
    Ok(framed)
}

fn unframed<T: DeserializeOwned>(framed: &[u8]) -> Result<(T, &[u8]), SecureError> {
    let end = framed
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or_else(|| message("message without a head"))?;
    Ok((serde_json::from_slice(&framed[..end])?, &framed[end + 1..]))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Host {
    pub name: String,
    pub key: String,
    pub added: String,
}

#[derive(Serialize, Deserialize)]
struct Invite {
    secret_hash: String,
    expires: u64,
}

const LOCK: &str = "secure.lock";
const SERVER_KEY: &str = "server-key.json";
const HOSTS: &str = "hosts.json";
const INVITES: &str = "invites.json";

/// The files here are read, changed and replaced whole, by the daemon and by the
/// CLI; whoever does so holds this lock until it drops the returned file.
fn lock_files(root: &Path) -> Result<File, SecureError> {
    fs::create_dir_all(root)?;
    let mut options = File::options();
    options.create(true).truncate(false).write(true);
    // Whoever can open the file can lock it.
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let file = options.open(root.join(LOCK))?;
    file.lock()?;
    Ok(file)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, SecureError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), SecureError> {
    let text = serde_json::to_string_pretty(value)?;
    crate::setup::write_file(path, &(text + "\n"), 0o600)
        .map_err(|error| message(format!("cannot write {}: {error}", path.display())))
}

/// This brain's own keypair, made the first time it is needed.
fn server_key(root: &Path) -> Result<Keypair, SecureError> {
    let path = root.join(SERVER_KEY);
    // Read without the lock: anyone can make the daemon come here, and the file
    // is only ever replaced whole.
    if let Some(key) = read_json(&path)? {
        return Ok(key);
    }
    let _files = lock_files(root)?;
    if let Some(key) = read_json(&path)? {
        return Ok(key);
    }
    let key = Keypair::generate()?;
    write_json(&path, &key)?;
    Ok(key)
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// A code that admits one host, once, within `lifetime`.
pub fn invite(root: &Path, lifetime: Duration) -> Result<String, SecureError> {
    let key = decode(&server_key(root)?.public)?;
    let code = Code {
        fingerprint: Code::fingerprint_of(&key),
        secret: random()?,
    };
    let _files = lock_files(root)?;
    let path = root.join(INVITES);
    let mut invites: Vec<Invite> = read_json(&path)?.unwrap_or_default();
    invites.retain(|invite| invite.expires > now());
    invites.push(Invite {
        secret_hash: encode(&digest(&code.secret)),
        expires: now().saturating_add(lifetime.as_secs()),
    });
    write_json(&path, &invites)?;
    Ok(code.encode())
}

/// Spends an invite on `key`. A host joining under a name already listed
/// replaces it, as after a reinstall.
fn admit(root: &Path, request: &JoinRequest, key: &str) -> Result<(), SecureError> {
    let name = request.name.trim();
    if name.is_empty() || name.len() > 64 || name.chars().any(char::is_control) {
        return Err(message("a host needs a name of up to 64 characters"));
    }
    let hash = encode(&digest(&decode(&request.secret)?));
    let _files = lock_files(root)?;
    let path = root.join(INVITES);
    let mut invites: Vec<Invite> = read_json(&path)?.unwrap_or_default();
    let found = invites
        .iter()
        .position(|invite| invite.secret_hash == hash && invite.expires > now())
        .ok_or_else(|| message("the invite code has been used or has expired"))?;
    invites.remove(found);
    write_json(&path, &invites)?;
    let path = root.join(HOSTS);
    let mut hosts: Vec<Host> = read_json(&path)?.unwrap_or_default();
    hosts.retain(|host| host.name != name && host.key != key);
    hosts.push(Host {
        name: name.to_string(),
        key: key.to_string(),
        added: crate::util::iso_ago(chrono::Duration::zero()),
    });
    write_json(&path, &hosts)
}

pub fn hosts(root: &Path) -> Result<Vec<Host>, SecureError> {
    Ok(read_json(&root.join(HOSTS))?.unwrap_or_default())
}

/// Takes a host off the list; its open sessions stop with its next request.
pub fn revoke(root: &Path, name: &str) -> Result<bool, SecureError> {
    let _files = lock_files(root)?;
    let mut listed = hosts(root)?;
    let before = listed.len();
    listed.retain(|host| host.name != name);
    if listed.len() == before {
        return Ok(false);
    }
    write_json(&root.join(HOSTS), &listed)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (StatelessTransportState, StatelessTransportState) {
        let (host, brain) = (Keypair::generate().unwrap(), Keypair::generate().unwrap());
        let host_private = decode(&host.private).unwrap();
        let brain_private = decode(&brain.private).unwrap();
        let brain_public = decode(&brain.public).unwrap();
        let mut initiator = Keypair::builder(&host_private)
            .unwrap()
            .remote_public_key(&brain_public)
            .unwrap()
            .build_initiator()
            .unwrap();
        let mut responder = Keypair::builder(&brain_private)
            .unwrap()
            .build_responder()
            .unwrap();
        let (mut sent, mut read) = (vec![0; MESSAGE], vec![0; MESSAGE]);
        let size = initiator.write_message(&[], &mut sent).unwrap();
        responder.read_message(&sent[..size], &mut read).unwrap();
        let size = responder.write_message(&[], &mut sent).unwrap();
        initiator.read_message(&sent[..size], &mut read).unwrap();
        (
            initiator.into_stateless_transport_mode().unwrap(),
            responder.into_stateless_transport_mode().unwrap(),
        )
    }

    #[test]
    fn a_large_message_survives_and_a_cut_or_renumbered_one_does_not() {
        let (host, brain) = pair();
        let plain: Vec<u8> = (0..3 * CHUNK).map(|index| index as u8).collect();
        let sealed = seal(&host, 7, &plain).unwrap();
        assert_eq!(open(&brain, 7, &sealed).unwrap(), plain);
        assert!(open(&brain, 8, &sealed).is_err());
        let first = 2 + usize::from(u16::from_be_bytes([sealed[0], sealed[1]]));
        assert!(open(&brain, 7, &sealed[..first]).is_err());
        let mut altered = sealed.clone();
        altered[10] ^= 1;
        assert!(open(&brain, 7, &altered).is_err());
    }

    #[test]
    fn an_invite_admits_one_host_once() {
        let dir = crate::test_util::TempDir::new("invite");
        let code = Code::parse(&invite(dir.path(), Duration::from_secs(60)).unwrap()).unwrap();
        let request = JoinRequest {
            secret: encode(&code.secret),
            name: "laptop".into(),
        };
        admit(dir.path(), &request, "first").unwrap();
        assert!(admit(dir.path(), &request, "second").is_err());
        assert_eq!(hosts(dir.path()).unwrap()[0].key, "first");
        assert!(revoke(dir.path(), "laptop").unwrap());
        assert!(!revoke(dir.path(), "laptop").unwrap());
    }

    #[test]
    fn invites_made_at_once_all_work() {
        let dir = crate::test_util::TempDir::new("invites");
        let codes: Vec<String> = std::thread::scope(|scope| {
            let making: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| invite(dir.path(), Duration::from_secs(60)).unwrap()))
                .collect();
            making
                .into_iter()
                .map(|made| made.join().unwrap())
                .collect()
        });
        for (index, code) in codes.iter().enumerate() {
            let code = Code::parse(code).unwrap();
            let request = JoinRequest {
                secret: encode(&code.secret),
                name: format!("host-{index}"),
            };
            admit(dir.path(), &request, &index.to_string()).unwrap();
        }
    }

    #[test]
    fn an_expired_invite_admits_nobody() {
        let dir = crate::test_util::TempDir::new("expired");
        let code = Code::parse(&invite(dir.path(), Duration::ZERO).unwrap()).unwrap();
        let request = JoinRequest {
            secret: encode(&code.secret),
            name: "laptop".into(),
        };
        assert!(admit(dir.path(), &request, "key").is_err());
        assert!(Code::parse("too-short").is_err());
    }
}
