mod common;
use common::TempDir;

use agent_brain::gateway::sync_tick;
use agent_brain::secure;
use agent_brain::secure::client::{join, joined};
use agent_brain::server::{AppState, router};
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;

#[derive(Clone)]
struct FakeRemote {
    available: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<(String, Value)>>>,
    remote_events: Arc<Mutex<Vec<Value>>>,
}

impl FakeRemote {
    fn new(available: bool, remote_events: Vec<Value>) -> Self {
        Self {
            available: Arc::new(AtomicBool::new(available)),
            requests: Arc::new(Mutex::new(Vec::new())),
            remote_events: Arc::new(Mutex::new(remote_events)),
        }
    }

    fn set_available(&self, available: bool) {
        self.available.store(available, Ordering::Release);
    }

    fn recorded(&self) -> Vec<(String, Value)> {
        self.requests.lock().unwrap().clone()
    }
}

async fn fake_health(State(fake): State<FakeRemote>) -> Response {
    if fake.available.load(Ordering::Acquire) {
        Json(json!({ "ok": true, "root": "/fake-remote" })).into_response()
    } else {
        StatusCode::SERVICE_UNAVAILABLE.into_response()
    }
}

async fn fake_read(
    State(fake): State<FakeRemote>,
    Query(params): Query<HashMap<String, String>>,
) -> Json<Value> {
    if params.get("session").map(String::as_str) == Some("fallback-1") {
        Json(Value::Array(fake.remote_events.lock().unwrap().clone()))
    } else {
        Json(json!([]))
    }
}

async fn fake_get(State(fake): State<FakeRemote>, Path(action): Path<String>) -> Json<Value> {
    fake.requests.lock().unwrap().push((action, Value::Null));
    Json(json!({ "root": "/fake-remote", "nodes": 99 }))
}

async fn fake_post(
    State(fake): State<FakeRemote>,
    Path(action): Path<String>,
    body: Bytes,
) -> Json<Value> {
    let value: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    fake.requests.lock().unwrap().push((action, value));
    Json(json!({ "ok": true }))
}

async fn start_fake_remote(fake: FakeRemote) -> (String, Arc<TempDir>) {
    let app = Router::new()
        .route("/health", get(fake_health))
        .route("/v1/read", get(fake_read))
        .route("/v1/:action", get(fake_get).post(fake_post))
        .with_state(fake);
    let keys = Arc::new(TempDir::new("gateway-remote"));
    let secure = agent_brain::secure::server::router(Arc::new(keys.path().into()), app.clone());
    let url = serve(app.merge(secure)).await;
    (url, keys)
}

async fn serve(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

/// A gateway on `root` that has joined the brain at `remote`, whose keys are in
/// `keys`.
async fn start_gateway(root: &std::path::Path, remote: &str, keys: &TempDir) -> (String, AppState) {
    let code = secure::invite(keys.path(), Duration::from_secs(60)).unwrap();
    join(root, remote, &code, "gateway").await.unwrap();
    let state = AppState::new(root, None, None)
        .with_remote(remote)
        .with_joined(joined(root).unwrap().unwrap());
    (serve(router(state.clone())).await, state)
}

#[tokio::test]
async fn a_gateway_that_has_not_joined_sends_nothing() {
    let fake = FakeRemote::new(true, Vec::new());
    let (remote, _keys) = start_fake_remote(fake.clone()).await;
    let local = TempDir::new("gateway-unjoined");
    let state = AppState::new(local.path(), None, None).with_remote(&remote);
    let gateway = serve(router(state.clone())).await;
    let client = reqwest::Client::new();

    let noted = client
        .post(format!("{gateway}/v1/note"))
        .json(&json!({ "session": "s1", "text": "stays here" }))
        .send()
        .await
        .unwrap();
    assert!(noted.status().is_success());
    sync_tick(&state).await;
    assert!(fake.recorded().is_empty());
    let health: Value = reqwest::get(format!("{gateway}/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["joined"], false);
}

#[tokio::test]
async fn forwards_requests_when_remote_is_reachable() {
    let fake = FakeRemote::new(true, Vec::new());
    let (remote, keys) = start_fake_remote(fake.clone()).await;
    let local = TempDir::new("gateway-forward");
    let local_root = local.path().to_path_buf();
    let (gateway, state) = start_gateway(&local_root, &remote, &keys).await;

    // The startup gate is cleared once the local store has nothing to sync.
    sync_tick(&state).await;
    let response = reqwest::get(format!("{gateway}/v1/stats"))
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(response["root"], "/fake-remote");
    let actions: Vec<String> = fake
        .recorded()
        .into_iter()
        .map(|(action, _)| action)
        .collect();
    assert!(actions.contains(&"stats".to_string()));
    let health = reqwest::get(format!("{gateway}/health"))
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(health["gateway"], true);
    assert_eq!(health["root"], local_root.to_string_lossy().as_ref());
}

#[tokio::test]
async fn falls_back_locally_and_syncs_when_remote_returns() {
    let fake = FakeRemote::new(
        false,
        vec![json!({
            "seq": 1,
            "kind": "user",
            "text": "online earlier",
            "at": "2026-01-01T00:00:00Z",
            "role": "user"
        })],
    );
    let (remote, keys) = start_fake_remote(fake.clone()).await;
    let local = TempDir::new("gateway-fallback");
    let local_root = local.path().to_path_buf();
    let (gateway, state) = start_gateway(&local_root, &remote, &keys).await;
    let client = reqwest::Client::new();

    let hook = client
        .post(format!("{gateway}/v1/hook"))
        .json(&json!({
            "agent": "test",
            "event": "events",
            "session": "fallback-1",
            "cwd": "/tmp/fallback-project",
            "events": [{
                "kind": "user",
                "role": "user",
                "text": "offline alpha",
                "at": "2026-01-02T00:00:00Z"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert!(hook.status().is_success());
    let written = hook.json::<Value>().await.unwrap();
    assert_eq!(written["captured"], 1);
    let ended = client
        .post(format!("{gateway}/v1/hook"))
        .json(&json!({
            "agent": "test",
            "event": "end",
            "session": "fallback-1",
            "cwd": "/tmp/fallback-project"
        }))
        .send()
        .await
        .unwrap();
    assert!(ended.status().is_success());
    assert!(fake.recorded().is_empty());

    let local_stats = client
        .get(format!("{gateway}/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(local_stats["events"], 1);

    fake.set_available(true);
    sync_tick(&state).await;
    let forwarded = client
        .get(format!("{gateway}/v1/stats"))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(forwarded["root"], "/fake-remote");
    let recorded = fake.recorded();

    let session = recorded
        .iter()
        .find(|(action, _)| action == "session")
        .expect("session was synced");
    assert_eq!(session.1["id"], "fallback-1");

    let events = recorded
        .iter()
        .find(|(action, _)| action == "events")
        .expect("events were synced");
    assert_eq!(events.1["session"], "fallback-1");
    assert_eq!(events.1["events"][0]["seq"], 2);
    assert_eq!(events.1["events"][0]["text"], "offline alpha");
    let end = recorded
        .iter()
        .find(|(action, _)| action == "end")
        .expect("offline session end was synced");
    assert_eq!(end.1["session"], "fallback-1");
    assert!(end.1.get("turns").is_none());
    assert!(
        !recorded.iter().any(|(action, _)| action == "hook"),
        "offline hook must not be replayed to the remote"
    );
}

#[tokio::test]
async fn a_pending_encode_is_replayed_as_encode_not_stop() {
    let fake = FakeRemote::new(false, Vec::new());
    let (remote, keys) = start_fake_remote(fake.clone()).await;
    let local = TempDir::new("gateway-encode");
    let (gateway, state) = start_gateway(local.path(), &remote, &keys).await;
    let client = reqwest::Client::new();

    let hook = client
        .post(format!("{gateway}/v1/hook"))
        .json(&json!({
            "agent": "test",
            "event": "events",
            "session": "encode-1",
            "cwd": "/tmp/encode-project",
            "events": [{
                "kind": "user",
                "role": "user",
                "text": "offline turn",
                "at": "2026-01-02T00:00:00Z"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert!(hook.status().is_success());
    let encode = client
        .post(format!("{gateway}/v1/hook"))
        .json(&json!({
            "agent": "test",
            "event": "encode",
            "session": "encode-1",
            "cwd": "/tmp/encode-project"
        }))
        .send()
        .await
        .unwrap();
    assert!(encode.status().is_success());
    assert!(fake.recorded().is_empty());

    fake.set_available(true);
    sync_tick(&state).await;
    let recorded = fake.recorded();
    let hook_request = recorded
        .iter()
        .find(|(action, _)| action == "hook")
        .expect("pending encode was replayed");
    assert_eq!(
        hook_request.1["event"], "encode",
        "replay must request encoding explicitly, not send the turn-end stop"
    );
}
