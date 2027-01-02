mod common;
use agent_brain::brain::NoteInput;
use agent_brain::client::HttpClient;
use agent_brain::secure;
use agent_brain::secure::client::{Channel, ChannelError, join, joined};
use agent_brain::server::{AppState, router};
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{ConnectInfo, Request};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use common::TempDir;
use serde_json::Value;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tower::ServiceExt;

const WAIT: Duration = Duration::from_secs(10);

async fn start(state: AppState) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = router(state);
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

async fn brain(root: &Path) -> String {
    start(AppState::new(root, None, None)).await
}

fn code(root: &Path) -> String {
    secure::invite(root, Duration::from_secs(60)).unwrap()
}

#[tokio::test]
async fn a_joined_host_uses_the_brain_until_revoked() {
    let (home, host) = (TempDir::new("join-brain"), TempDir::new("join-host"));
    let url = brain(home.path()).await;
    join(host.path(), &url, &code(home.path()), "laptop")
        .await
        .unwrap();
    assert_eq!(secure::hosts(home.path()).unwrap()[0].name, "laptop");

    let channel = Channel::new(&url, joined(host.path()).unwrap().unwrap());
    // Larger than one Noise message, both ways.
    let text = "x".repeat(200_000);
    let body = serde_json::json!({ "session": "s1", "text": text }).to_string();
    let noted = channel
        .request("POST", "/v1/note", body.as_bytes(), WAIT)
        .await
        .unwrap();
    assert_eq!(noted.status, 200);
    let graph = channel
        .request("GET", "/v1/graph?focus=all", &[], WAIT)
        .await
        .unwrap();
    assert!(graph.body.len() > text.len());

    assert!(secure::revoke(home.path(), "laptop").unwrap());
    let refused = channel.request("GET", "/v1/stats", &[], WAIT).await;
    assert!(matches!(refused, Err(ChannelError::NotSent(_))));
}

#[tokio::test]
async fn a_used_code_or_another_brain_s_code_admits_nobody() {
    let (home, other) = (TempDir::new("code-brain"), TempDir::new("code-other"));
    let (first, second) = (TempDir::new("code-a"), TempDir::new("code-b"));
    let url = brain(home.path()).await;

    let stranger = join(first.path(), &url, &code(other.path()), "a").await;
    assert!(stranger.unwrap_err().to_string().contains("does not hold"));

    let once = code(home.path());
    join(first.path(), &url, &once, "a").await.unwrap();
    assert!(join(second.path(), &url, &once, "b").await.is_err());
    assert!(joined(second.path()).unwrap().is_none());
    assert_eq!(secure::hosts(home.path()).unwrap().len(), 1);
}

#[tokio::test]
async fn a_joined_gateway_forwards_encrypted() {
    let (home, host) = (TempDir::new("via-brain"), TempDir::new("via-host"));
    let url = brain(home.path()).await;
    join(host.path(), &url, &code(home.path()), "laptop")
        .await
        .unwrap();
    let state = AppState::new(host.path(), None, None)
        .with_remote(&url)
        .with_joined(joined(host.path()).unwrap().unwrap());
    let gateway = start(state.clone()).await;
    agent_brain::gateway::sync_tick(&state).await;

    HttpClient::new(&gateway)
        .note(NoteInput {
            session_id: "s1".into(),
            text: "Written through the gateway.".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    let stats: Value = HttpClient::new(&gateway).stats().await.unwrap();
    assert_eq!(stats, HttpClient::new(&url).stats().await.unwrap());
}

#[tokio::test]
async fn other_machines_get_only_the_encrypted_endpoint() {
    let home = TempDir::new("lan");
    let app = router(AppState::new(home.path(), None, None));
    let ask = async |method: &str, path: &str| {
        let peer: SocketAddr = "192.168.1.50:50000".parse().unwrap();
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, "brain.lan:4319")
            .extension(ConnectInfo(peer))
            .body(Body::from(r#"{"session":"s1","text":"from outside"}"#))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    };
    for (method, path) in [
        ("GET", "/v1/stats"),
        ("GET", "/v1/projects"),
        ("POST", "/v1/note"),
        ("GET", "/health/"),
    ] {
        assert_eq!(ask(method, path).await.0, StatusCode::FORBIDDEN, "{path}");
    }
    assert_eq!(
        ask("GET", "/health").await,
        (StatusCode::OK, r#"{"ok":true}"#.into())
    );
    assert_eq!(ask("GET", "/v1/secure/key").await.0, StatusCode::OK);
}

/// Stands between a host and its brain, keeping what is sent. While `forging`,
/// it delivers each request and then answers with that status itself.
struct Meddler {
    url: String,
    seen: Arc<Mutex<Vec<Bytes>>>,
    forging: Arc<Mutex<Option<StatusCode>>>,
    forged: Arc<AtomicBool>,
}

async fn meddle(brain: String) -> Meddler {
    let seen: Arc<Mutex<Vec<Bytes>>> = Arc::default();
    let forging: Arc<Mutex<Option<StatusCode>>> = Arc::default();
    let forged: Arc<AtomicBool> = Arc::default();
    let (kept, status, done) = (seen.clone(), forging.clone(), forged.clone());
    let app = axum::Router::new().fallback(move |request: Request| {
        let (brain, kept, status, done) =
            (brain.clone(), kept.clone(), status.clone(), done.clone());
        async move {
            let (parts, body) = request.into_parts();
            let body = to_bytes(body, 1 << 20).await.unwrap();
            kept.lock().unwrap().push(body.clone());
            // A request message, as opposed to a handshake.
            let is_request = body.first() == Some(&2);
            let reply = reqwest::Client::new()
                .request(parts.method, format!("{brain}{}", parts.uri.path()))
                .body(body)
                .send()
                .await
                .unwrap();
            let real = reply.status();
            let bytes = reply.bytes().await.unwrap();
            match *status.lock().unwrap() {
                Some(forged) if is_request && !done.swap(true, Ordering::SeqCst) => {
                    forged.into_response()
                }
                _ => (real, bytes).into_response(),
            }
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    Meddler {
        url,
        seen,
        forging,
        forged,
    }
}

#[tokio::test]
async fn replayed_requests_and_forged_refusals_change_nothing() {
    let (home, host) = (TempDir::new("meddle-brain"), TempDir::new("meddle-host"));
    let url = brain(home.path()).await;
    join(host.path(), &url, &code(home.path()), "laptop")
        .await
        .unwrap();
    let meddler = meddle(url.clone()).await;
    let channel = Channel::new(&meddler.url, joined(host.path()).unwrap().unwrap());
    let note = async |text: &str| {
        let body = serde_json::json!({ "session": "s1", "text": text }).to_string();
        channel
            .request("POST", "/v1/note", body.as_bytes(), WAIT)
            .await
    };
    let facts = async || HttpClient::new(&url).stats().await.unwrap()["facts"].clone();

    assert_eq!(note("The first thing.").await.unwrap().status, 200);
    let sent = meddler.seen.lock().unwrap().last().unwrap().clone();
    let replayed = reqwest::Client::new()
        .post(format!("{url}/v1/secure"))
        .body(sent)
        .send()
        .await
        .unwrap();
    assert_eq!(replayed.status(), 400);
    assert_eq!(facts().await, 1);

    // "No such session" makes the host send again; the brain runs it once.
    *meddler.forging.lock().unwrap() = Some(StatusCode::UNAUTHORIZED);
    assert_eq!(
        note("An unrelated second matter.").await.unwrap().status,
        409
    );
    assert_eq!(facts().await, 2);

    // So does any other refusal nothing vouches for.
    meddler.forged.store(false, Ordering::SeqCst);
    *meddler.forging.lock().unwrap() = Some(StatusCode::FORBIDDEN);
    let resent = note("Third, about something else entirely.").await;
    assert_eq!(resent.unwrap().status, 409);
    assert_eq!(facts().await, 3);
}

#[tokio::test]
async fn a_hook_whose_reply_is_forged_is_recorded_once() {
    let (home, host) = (TempDir::new("hook-brain"), TempDir::new("hook-host"));
    let url = brain(home.path()).await;
    join(host.path(), &url, &code(home.path()), "laptop")
        .await
        .unwrap();
    let meddler = meddle(url.clone()).await;
    let state = AppState::new(host.path(), None, None)
        .with_remote(&meddler.url)
        .with_joined(joined(host.path()).unwrap().unwrap());
    let gateway = start(state.clone()).await;
    agent_brain::gateway::sync_tick(&state).await;

    *meddler.forging.lock().unwrap() = Some(StatusCode::UNAUTHORIZED);
    let hook = reqwest::Client::new()
        .post(format!("{gateway}/v1/hook"))
        .json(&serde_json::json!({
            "agent": "test",
            "event": "events",
            "session": "s1",
            "events": [{ "kind": "user", "role": "user", "text": "only once" }]
        }))
        .send()
        .await
        .unwrap();
    assert!(hook.status().is_success());
    assert!(meddler.forged.load(Ordering::SeqCst));
    let stats = HttpClient::new(&url).stats().await.unwrap();
    assert_eq!(stats["events"], 1);
}
