//! The HTTP API: the same brain the CLI and MCP server use, for a harness in
//! any language.
//!
//! Binds to 127.0.0.1 by default: this serves one person's memory, not the
//! world. Set `AGENT_BRAIN_HOST=0.0.0.0` deliberately when a container needs it.

use crate::brain::{
    Brain, BrainError, BrainOptions, EndSession, NoteInput, RecallInput, ReflectInput, Relation,
    StartSession, WriteEpisodeInput,
};
use crate::config::{ConfigError, embedder_from_env, llm_from_env};
use crate::embed::{Embedder, Vector};
use crate::hook::{self, HookRequest};
use crate::llm::Llm;
use crate::secure;
use crate::transcripts::{EventRow, SearchOptions, TranscriptError};
use crate::util::{MAX_SEQ, iso_ago};
use crate::workspace::default_root;
use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, Query, Request, State};
use axum::http::uri::Authority;
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex as AsyncMutex, OnceCell};

#[derive(Clone)]
pub struct AppState {
    pub root: Arc<PathBuf>,
    pub embedder: Option<Arc<dyn Embedder>>,
    pub llm: Option<Arc<dyn Llm>>,
    pub brain: Arc<OnceCell<Arc<AsyncMutex<Brain>>>>,
    pub gateway: Option<Arc<crate::gateway::Gateway>>,
    pub log_requests: bool,
}

impl AppState {
    pub fn new(
        root: impl Into<PathBuf>,
        embedder: Option<Arc<dyn Embedder>>,
        llm: Option<Arc<dyn Llm>>,
    ) -> Self {
        Self {
            root: Arc::new(root.into()),
            embedder,
            llm,
            brain: Arc::new(OnceCell::new()),
            gateway: None,
            log_requests: std::env::var("AGENT_BRAIN_LOG_REQUESTS")
                .map(|value| value == "1")
                .unwrap_or(false),
        }
    }

    pub fn with_remote(mut self, remote: &str) -> Self {
        let remote = remote.trim();
        if !remote.is_empty() {
            self.gateway = Some(Arc::new(crate::gateway::Gateway::new(remote)));
        }
        self
    }

    pub fn with_joined(mut self, joined: secure::client::Joined) -> Self {
        if let Some(gateway) = self.gateway.take() {
            let gateway = crate::gateway::Gateway::new(gateway.base()).with_joined(joined);
            self.gateway = Some(Arc::new(gateway));
        }
        self
    }

    pub fn from_env() -> Result<Self, ServerError> {
        let embedder = embedder_from_env()?;
        let llm = llm_from_env()?;
        let mut state = Self::new(default_root(), embedder, llm);
        if let Ok(remote) = std::env::var("AGENT_BRAIN_REMOTE_URL") {
            state = state.with_remote(&remote);
            // Without having joined, the gateway records locally only.
            if let Some(joined) = secure::client::joined(state.root_path())? {
                state = state.with_joined(joined);
            }
        }
        Ok(state)
    }

    pub fn root_path(&self) -> &FsPath {
        self.root.as_path()
    }
}

pub fn router(state: AppState) -> Router {
    let api = Router::new()
        .route("/health", get(health))
        .route("/v1/projects", get(projects))
        .route("/v1/projects/merge", post(merge_projects))
        .route("/v1/projects/link", post(link_projects))
        .route("/v1/projects/unlink", post(unlink_projects))
        .route("/v1/:action", get(get_action).post(post_action))
        .fallback(fallback)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            crate::gateway::middleware,
        ))
        .with_state(state.clone());
    let secure = crate::secure::server::router(state.root.clone(), api.clone());
    api.merge(secure)
        .layer(middleware::from_fn(guard))
        .layer(middleware::from_fn_with_state(state, log_requests))
}

#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Brain(#[from] BrainError),
    #[error(transparent)]
    Secure(#[from] secure::SecureError),
}

pub async fn serve(host: &str, port: u16) -> Result<(), ServerError> {
    let state = AppState::from_env()?;
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    let embedder = state
        .embedder
        .as_ref()
        .map(|embedder| embedder.id().to_string())
        .unwrap_or_else(|| "none".into());
    let llm = state
        .llm
        .as_ref()
        .map(|llm| llm.id().to_string())
        .unwrap_or_else(|| "none".into());
    println!(
        "agent-brain listening on http://{host}:{port} (root {}, embedder {embedder}, llm {llm})",
        state.root_path().display()
    );
    if let Some(gateway) = &state.gateway
        && !gateway.is_joined()
    {
        eprintln!(
            "agent-brain gateway: this host has not joined {}, so sessions stay here; run `agent-brain invite` there and `agent-brain join` here, then restart",
            gateway.base()
        );
    }
    crate::gateway::sync_tick(&state).await;
    let worker_state = state.clone();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(3));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut embedding = Backfill::default();
        let mut idle = IdleSweep::default();
        loop {
            ticker.tick().await;
            idle.tick(&worker_state).await;
            worker_tick(&worker_state).await;
            embedding.tick(&worker_state).await;
        }
    });
    let app = router(state).into_make_service_with_connect_info::<SocketAddr>();
    axum::serve(listener, app).await?;
    Ok(())
}

#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    pub(crate) message: String,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    /// A curation request the brain refused is the caller's mistake; a failing store is not.
    fn rejected(error: BrainError) -> Self {
        match error {
            BrainError::Message(message) => Self::bad(message),
            other => other.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

impl From<BrainError> for ApiError {
    fn from(error: BrainError) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        }
    }
}

impl From<serde_json::Error> for ApiError {
    fn from(error: serde_json::Error) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        }
    }
}

impl From<TranscriptError> for ApiError {
    fn from(error: TranscriptError) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        }
    }
}

pub(crate) async fn brain_for(state: &AppState) -> Result<Arc<AsyncMutex<Brain>>, ApiError> {
    state
        .brain
        .get_or_try_init(|| async {
            let mut options = BrainOptions::new(state.root_path().to_path_buf());
            if let Some(embedder) = &state.embedder {
                options = options.embedder(embedder.clone());
            }
            if let Some(llm) = &state.llm {
                options = options.llm(llm.clone());
            }
            Ok::<_, ApiError>(Arc::new(AsyncMutex::new(Brain::open(options)?)))
        })
        .await
        .map(Arc::clone)
}

/// How long a session is quiet before it is reflected on without having ended.
const IDLE_MINUTES: i64 = 30;
/// How far back a quiet session is still picked up, as after an upgrade.
const IDLE_LOOKBACK_DAYS: i64 = 14;

/// Queues sessions whose end never arrived: closing a terminal window kills the
/// agent before its end hook runs.
#[derive(Default)]
struct IdleSweep {
    next_at: Option<Instant>,
}

impl IdleSweep {
    async fn tick(&mut self, state: &AppState) {
        if state.llm.is_none() || self.next_at.is_some_and(|at| Instant::now() < at) {
            return;
        }
        self.next_at = Some(Instant::now() + Duration::from_secs(60));
        let Ok(handle) = brain_for(state).await else {
            return;
        };
        let queued = handle.lock().await.enqueue_idle(
            &iso_ago(chrono::Duration::minutes(IDLE_MINUTES)),
            &iso_ago(chrono::Duration::days(IDLE_LOOKBACK_DAYS)),
            8,
        );
        match queued {
            Ok(0) => {}
            Ok(queued) => eprintln!("agent-brain worker: queued {queued} idle session(s)"),
            Err(error) => eprintln!("agent-brain worker: idle sweep failed: {error}"),
        }
    }
}

/// Gives vectors to knowledge written without them, a batch per tick. After a
/// failure it waits: the embedder is likely down, and every tick would fail alike.
#[derive(Default)]
struct Backfill {
    retry_at: Option<Instant>,
}

impl Backfill {
    async fn tick(&mut self, state: &AppState) {
        let Some(embedder) = &state.embedder else {
            return;
        };
        if self.retry_at.is_some_and(|at| Instant::now() < at) {
            return;
        }
        self.retry_at = None;
        if let Err(error) = backfill_embeddings(state, embedder.as_ref()).await {
            eprintln!("agent-brain worker: embedding backfill failed: {error}");
            self.retry_at = Some(Instant::now() + Duration::from_secs(300));
        }
    }
}

async fn backfill_embeddings(state: &AppState, embedder: &dyn Embedder) -> Result<(), BrainError> {
    let handle = brain_for(state)
        .await
        .map_err(|error| BrainError::Message(error.message))?;
    let entries = handle.lock().await.unembedded(32)?;
    if entries.is_empty() {
        return Ok(());
    }
    let texts: Vec<String> = entries.iter().map(|entry| entry.text.clone()).collect();
    let vectors = embedder.embed(&texts).await?;
    handle.lock().await.store_embeddings(&entries, &vectors)
}

async fn worker_tick(state: &AppState) {
    let handle = match brain_for(state).await {
        Ok(handle) => handle,
        Err(error) => {
            eprintln!("agent-brain worker: cannot open brain: {}", error.message);
            return;
        }
    };
    {
        let mut brain = handle.lock().await;
        let drained = hook::drain_spool(&mut brain, state.root_path()).await;
        if drained > 0 {
            if let Some(gateway) = &state.gateway {
                gateway.mark_pending();
            }
            eprintln!("agent-brain worker: drained {drained} spooled hook request(s)");
        }
    }
    crate::gateway::sync_tick(state).await;
    if state.llm.is_none() {
        return;
    }
    let jobs = {
        let brain = handle.lock().await;
        brain.transcripts.encode_jobs(4).unwrap_or_default()
    };
    let mut seeds = Vec::new();
    for job in jobs {
        let input = ReflectInput {
            session_id: job.session_id.clone(),
            at: None,
            max_chars: None,
        };
        // Digest and prompt under the store lock, call the model and embeddings
        // without it, then commit the result. Hook requests never wait on an LLM.
        let prepared = {
            let mut brain = handle.lock().await;
            match brain.has_new_primary_events(&job.session_id) {
                Ok(true) => brain.prepare_reflection(&input),
                Ok(false) => {
                    let _ = brain
                        .transcripts
                        .complete_encode(&job.session_id, &job.requested_at);
                    continue;
                }
                Err(error) => Err(error),
            }
        };
        match prepared {
            Ok(Some(seed)) => seeds.push((job.session_id.clone(), job.requested_at.clone(), seed)),
            Ok(None) => {
                let brain = handle.lock().await;
                let _ = brain
                    .transcripts
                    .complete_encode(&job.session_id, &job.requested_at);
            }
            Err(error) => {
                let brain = handle.lock().await;
                let _ = brain.transcripts.fail_encode(
                    &job.session_id,
                    &job.requested_at,
                    &error.to_string(),
                );
            }
        }
    }
    let mut pending = tokio::task::JoinSet::new();
    for (session_id, requested_at, seed) in seeds {
        pending.spawn(async move {
            let material = seed.extract().await;
            (session_id, requested_at, material)
        });
    }
    while let Some(joined) = pending.join_next().await {
        let (session_id, requested_at, material) = match joined {
            Ok(result) => result,
            Err(error) => {
                eprintln!("agent-brain worker: reflection task failed: {error}");
                continue;
            }
        };
        let mut brain = handle.lock().await;
        match material {
            Ok(material) => match brain.finish_reflection(material) {
                Ok(_) => {
                    let _ = brain
                        .transcripts
                        .complete_encode(&session_id, &requested_at);
                }
                Err(error) => {
                    let _ = brain.transcripts.fail_encode(
                        &session_id,
                        &requested_at,
                        &error.to_string(),
                    );
                }
            },
            Err(error) => {
                let _ =
                    brain
                        .transcripts
                        .fail_encode(&session_id, &requested_at, &error.to_string());
            }
        }
    }
}

/// The plain API asks for no credentials, so it is for this machine only;
/// other machines use the encrypted endpoint. It also keeps web pages out: a
/// page from another site gives itself away by its `Origin`, or, having pointed
/// its own domain at this machine (DNS rebinding), by the `Host` it asks for.
async fn guard(request: Request, next: Next) -> Response {
    // Without a known peer, assume it is local and check what it asks for.
    let local_peer = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .is_none_or(|ConnectInfo(peer)| peer.ip().to_canonical().is_loopback());
    let path = request.uri().path();
    let reason = browser_refusal(local_peer, &request).or_else(|| {
        (!local_peer && !["/health", secure::PATH, secure::KEY_PATH].contains(&path))
            .then_some("only this machine may use the plain API; join the brain from others")
    });
    match reason {
        Some(reason) => ApiError {
            status: StatusCode::FORBIDDEN,
            message: reason.into(),
        }
        .into_response(),
        // Others learn that a brain is up, and nothing about it.
        None if !local_peer && path == "/health" => Json(json!({ "ok": true })).into_response(),
        None => next.run(request).await,
    }
}

fn browser_refusal(local_peer: bool, request: &Request) -> Option<&'static str> {
    let text = |name| {
        request
            .headers()
            .get(name)
            .map(|value| value.to_str().unwrap_or_default())
    };
    refusal(local_peer, text(header::HOST), text(header::ORIGIN))
}

fn refusal(local_peer: bool, host: Option<&str>, origin: Option<&str>) -> Option<&'static str> {
    if local_peer && !host.is_some_and(names_this_machine) {
        return Some("over loopback, address the brain as localhost or 127.0.0.1");
    }
    let origin = origin?;
    let authority = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    match (authority, host) {
        (Some(authority), Some(host)) if authority.eq_ignore_ascii_case(host) => None,
        _ => Some("requests from other web origins are refused"),
    }
}

/// Whether a `Host` header is a name no other site can claim. `0.0.0.0` counts:
/// it is what a daemon bound to every interface is health checked as.
fn names_this_machine(host: &str) -> bool {
    let Ok(authority) = host.parse::<Authority>() else {
        return false;
    };
    let name = authority.host();
    let address = name.trim_start_matches('[').trim_end_matches(']');
    name.eq_ignore_ascii_case("localhost")
        || address
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback() || ip.is_unspecified())
}

async fn log_requests(State(state): State<AppState>, request: Request, next: Next) -> Response {
    if !state.log_requests {
        return next.run(request).await;
    }
    let started = Instant::now();
    let method = request.method().clone();
    let uri = request.uri().clone();
    let response = next.run(request).await;
    eprintln!(
        "agent-brain {method} {uri} {} {}ms",
        response.status().as_u16(),
        started.elapsed().as_millis()
    );
    response
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let mut body = json!({
        "ok": true,
        "root": state.root_path().to_string_lossy(),
        "embedder": state.embedder.as_ref().map(|embedder| embedder.id().to_string()),
        "llm": state.llm.as_ref().map(|llm| llm.id().to_string()),
    });
    if let Some(gateway) = &state.gateway
        && let Value::Object(map) = &mut body
    {
        map.insert("gateway".into(), json!(true));
        map.insert("remote".into(), json!(gateway.base()));
        map.insert("joined".into(), json!(gateway.is_joined()));
        map.insert("pendingSync".into(), json!(gateway.is_pending()));
        map.insert("remoteReachable".into(), json!(gateway.last_reachable()));
    }
    Json(body)
}

async fn projects(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let handle = brain_for(&state).await?;
    let mut brain = handle.lock().await;
    let projects = brain.projects()?;
    let links = brain.project_links()?;
    Ok(Json(json!({ "projects": projects, "links": links })))
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PairBody {
    from: String,
    to: String,
    /// Only for a link.
    relation: String,
}

impl PairBody {
    fn parse(bytes: &Bytes, action: &str) -> Result<Self, ApiError> {
        let input: Self = parse_body(&json_body(bytes), action)?;
        if input.from.trim().is_empty() || input.to.trim().is_empty() {
            return Err(ApiError::bad("from and to are required"));
        }
        Ok(input)
    }
}

async fn merge_projects(
    State(state): State<AppState>,
    bytes: Bytes,
) -> Result<Json<Value>, ApiError> {
    let input = PairBody::parse(&bytes, "merge")?;
    let handle = brain_for(&state).await?;
    let mut brain = handle.lock().await;
    let merged = brain
        .merge_projects(input.from.trim(), input.to.trim())
        .map_err(ApiError::rejected)?;
    Ok(Json(serde_json::to_value(merged)?))
}

async fn link_projects(
    State(state): State<AppState>,
    bytes: Bytes,
) -> Result<Json<Value>, ApiError> {
    let input = PairBody::parse(&bytes, "link")?;
    let relation: Relation = input.relation.parse().map_err(ApiError::bad)?;
    let handle = brain_for(&state).await?;
    let mut brain = handle.lock().await;
    let link = brain
        .link_projects(input.from.trim(), relation, input.to.trim())
        .map_err(ApiError::rejected)?;
    Ok(Json(serde_json::to_value(link)?))
}

async fn unlink_projects(
    State(state): State<AppState>,
    bytes: Bytes,
) -> Result<Json<Value>, ApiError> {
    let input = PairBody::parse(&bytes, "unlink")?;
    let handle = brain_for(&state).await?;
    let mut brain = handle.lock().await;
    let link = brain
        .unlink_projects(input.from.trim(), input.to.trim())
        .map_err(ApiError::rejected)?;
    Ok(Json(serde_json::to_value(link)?))
}

async fn fallback() -> Response {
    (StatusCode::NOT_FOUND, Json(json!({ "error": "not found" }))).into_response()
}

fn json_body(bytes: &Bytes) -> Value {
    if bytes.is_empty() {
        return json!({});
    }
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) if value.is_object() => value,
        _ => json!({}),
    }
}

fn parse_body<T: serde::de::DeserializeOwned>(body: &Value, action: &str) -> Result<T, ApiError> {
    serde_json::from_value(body.clone())
        .map_err(|error| ApiError::bad(format!("invalid {action}: {error}")))
}

async fn embed_one(state: &AppState, text: &str) -> Result<Option<Vector>, ApiError> {
    let Some(embedder) = &state.embedder else {
        return Ok(None);
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    let mut vectors = embedder
        .embed(&[text.to_string()])
        .await
        .map_err(|error| ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        })?;
    Ok(vectors.drain(..).next())
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct SearchBody {
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    query: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_option_i64")]
    limit: Option<i64>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    session: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    project: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct StandingBody {
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    id: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    project: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    cwd: Option<String>,
    standing: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RetireBody {
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    id: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    reason: Option<String>,
    #[serde(deserialize_with = "crate::json::deserialize_nonempty_option_string")]
    replacement: Option<String>,
}

fn required_session<'a>(body: &'a Value, message: &str) -> Result<&'a str, ApiError> {
    body.get("session")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::bad(message))
}

async fn post_action(
    State(state): State<AppState>,
    Path(action): Path<String>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let body = json_body(&body);
    match action.as_str() {
        "session" => {
            let input: StartSession = parse_body(&body, "session")?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let session = brain.start_session(input)?;
            Ok(Json(json!({ "session": session })).into_response())
        }
        "events" => {
            let session = required_session(&body, "session is required")?;
            let events: Vec<EventRow> =
                match body.get("events") {
                    Some(Value::Array(items)) => {
                        let mut rows = Vec::with_capacity(items.len());
                        for item in items {
                            rows.push(serde_json::from_value(item.clone()).map_err(|error| {
                                ApiError::bad(format!("invalid event: {error}"))
                            })?);
                        }
                        rows
                    }
                    _ => Vec::new(),
                };
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let written = brain.append_events(session, &events)?;
            Ok(Json(json!({ "written": written })).into_response())
        }
        "episode" => {
            let mut input: WriteEpisodeInput = parse_body(&body, "episode")?;
            if input.session_id.is_empty() || input.text.is_empty() {
                return Err(ApiError::bad("session and text are required"));
            }
            let embed_text = crate::brain::episode_text(&input.text);
            input.embedding = embed_one(&state, &embed_text).await.ok().flatten();
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let episode = brain.write_episode(input)?;
            Ok(Json(episode).into_response())
        }
        "recall" => {
            let input: RecallInput = parse_body(&body, "recall")?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let recall = brain.recall(input).await?;
            Ok(Json(recall).into_response())
        }
        "note" => {
            let mut input: NoteInput = parse_body(&body, "note")?;
            if input.session_id.is_empty() || input.text.is_empty() {
                return Err(ApiError::bad("session and text are required"));
            }
            let embed_text = crate::text::embedded_text(&input.text, &input.steps);
            input.embedding = embed_one(&state, &embed_text).await?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let note = brain.note(input).await.map_err(ApiError::rejected)?;
            Ok(Json(note).into_response())
        }
        "standing" => {
            let input: StandingBody = parse_body(&body, "standing")?;
            let id = input.id.ok_or_else(|| ApiError::bad("id is required"))?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let standing = brain
                .set_standing(
                    &id,
                    input.project.as_deref(),
                    input.cwd.as_deref(),
                    input.standing.unwrap_or(true),
                )
                .map_err(ApiError::rejected)?;
            Ok(Json(standing).into_response())
        }
        "retire" => {
            let input: RetireBody = parse_body(&body, "retire")?;
            let id = input.id.ok_or_else(|| ApiError::bad("id is required"))?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let retired = brain
                .retire(
                    &id,
                    input.reason.as_deref(),
                    input.replacement.as_deref(),
                    None,
                )
                .map_err(ApiError::rejected)?;
            Ok(Json(retired).into_response())
        }
        "reflect" => {
            let input: ReflectInput = parse_body(&body, "reflect")?;
            if input.session_id.is_empty() {
                return Err(ApiError::bad("session is required"));
            }
            let handle = brain_for(&state).await?;
            let seed = {
                let mut brain = handle.lock().await;
                brain.prepare_reflection(&input)?
            };
            let reflection = match seed {
                Some(seed) => {
                    let material = seed.extract().await?;
                    let mut brain = handle.lock().await;
                    brain.finish_reflection(material)?
                }
                None => {
                    let mut brain = handle.lock().await;
                    brain.reflect(input).await?
                }
            };
            Ok(Json(reflection).into_response())
        }
        "end" => {
            let session = required_session(&body, "session is required")?.to_string();
            let input: EndSession = parse_body(&body, "end")?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            brain.end_session(&session, input)?;
            let queued = brain.enqueue_encode(&session)?;
            Ok(Json(json!({ "ok": true, "queued": queued })).into_response())
        }
        "search" => {
            let input: SearchBody = parse_body(&body, "search")?;
            let limit = input.limit.map(|value| value.max(0) as usize).unwrap_or(8);
            let handle = brain_for(&state).await?;
            let brain = handle.lock().await;
            let hits = brain.transcripts.search(
                &input.query.unwrap_or_default(),
                &SearchOptions {
                    limit: Some(limit),
                    session: input.session,
                    project: input.project,
                    ..Default::default()
                },
            )?;
            let text = if hits.is_empty() {
                "No matches.".to_string()
            } else {
                hits.iter()
                    .map(|hit| {
                        format!("{}#{} [{}] {}", hit.session, hit.seq, hit.kind, hit.snippet)
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok(Json(json!({ "hits": hits, "text": text })).into_response())
        }
        "hook" => {
            let request: HookRequest = parse_body(&body, "hook request")?;
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let response = hook::process(&mut brain, request).await?;
            Ok(Json(response).into_response())
        }
        _ => Err(ApiError::not_found(format!(
            "no route for POST /v1/{action}"
        ))),
    }
}

async fn get_action(
    State(state): State<AppState>,
    Path(action): Path<String>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<Response, ApiError> {
    match action.as_str() {
        "graph" => {
            let limit = params
                .get("limit")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(250);
            let focus = if params.get("focus").map(String::as_str) == Some("all") {
                "all"
            } else {
                "knowledge"
            };
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let project = params
                .get("project")
                .map(String::as_str)
                .filter(|value| !value.is_empty());
            let graph = brain.graph(limit, focus, project)?;
            Ok(Json(graph).into_response())
        }
        "stats" => {
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let stats = brain.stats()?;
            drop(brain);
            let mut value = serde_json::to_value(stats)?;
            if let Value::Object(map) = &mut value {
                let usage = match &state.llm {
                    Some(llm) => serde_json::to_value(llm.usage())?,
                    None => Value::Null,
                };
                map.insert("llmUsage".into(), usage);
            }
            Ok(Json(value).into_response())
        }
        "read" => {
            let session = params.get("session").cloned().unwrap_or_default();
            let from = params
                .get("from")
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(0);
            let to = params
                .get("to")
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(MAX_SEQ)
                .min(10_000);
            let handle = brain_for(&state).await?;
            let brain = handle.lock().await;
            let events = brain.transcripts.read(&session, from, to)?;
            Ok(Json(events).into_response())
        }
        "standing" => {
            let param = |key: &str| {
                params
                    .get(key)
                    .map(String::as_str)
                    .filter(|value| !value.is_empty())
            };
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            let standing = brain.standing(param("project"), param("cwd"))?;
            Ok(Json(standing).into_response())
        }
        "sessions" => {
            let handle = brain_for(&state).await?;
            let brain = handle.lock().await;
            let sessions = brain.transcripts.sessions()?;
            Ok(Json(json!({ "sessions": sessions })).into_response())
        }
        "maxseq" => {
            let session = params.get("session").cloned().unwrap_or_default();
            let handle = brain_for(&state).await?;
            let brain = handle.lock().await;
            let max_seq = brain.transcripts.max_seq(&session)?;
            Ok(Json(json!({ "maxSeq": max_seq })).into_response())
        }
        "node" => {
            let id = params.get("id").cloned().unwrap_or_default();
            let handle = brain_for(&state).await?;
            let mut brain = handle.lock().await;
            match brain.source_events(&id, 2)? {
                Some(node) => Ok(Json(node).into_response()),
                None => Err(ApiError::not_found("no such node")),
            }
        }
        _ => Err(ApiError::not_found(format!(
            "no route for GET /v1/{action}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_requests_must_name_this_machine() {
        for host in [
            "127.0.0.1:4319",
            "localhost:4320",
            "LocalHost",
            "[::1]:4319",
            "0.0.0.0:4319",
        ] {
            assert_eq!(refusal(true, Some(host), None), None, "{host}");
        }
        for host in [
            "attacker.example:4319",
            "localhost.attacker.example",
            "127.0.0.1.attacker.example",
            "192.168.1.5:4319",
            "",
        ] {
            assert!(refusal(true, Some(host), None).is_some(), "{host}");
        }
        assert!(refusal(true, None, None).is_some());
        assert_eq!(refusal(false, Some("brain.lan:4319"), None), None);
    }

    #[test]
    fn only_a_page_the_daemon_served_may_send_an_origin() {
        let host = Some("127.0.0.1:4319");
        assert_eq!(refusal(true, host, Some("http://127.0.0.1:4319")), None);
        for origin in [
            "http://attacker.example",
            "http://127.0.0.1:3000",
            "http://localhost:4319",
            "null",
        ] {
            assert!(refusal(true, host, Some(origin)).is_some(), "{origin}");
            assert!(refusal(false, host, Some(origin)).is_some(), "{origin}");
        }
    }
}
