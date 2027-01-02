mod common;
use agent_brain::brain::NoteInput;
use agent_brain::client::HttpClient;
use agent_brain::secure;
use agent_brain::secure::client::{Channel, ChannelError, join, joined};
use agent_brain::server::{AppState, router};
use common::TempDir;
use serde_json::Value;
use std::path::Path;
use std::time::Duration;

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
