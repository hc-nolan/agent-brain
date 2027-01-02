mod common;
use agent_brain::server::{AppState, router};
use common::TempDir;
use reqwest::header::{HOST, ORIGIN};

#[tokio::test]
async fn a_web_page_cannot_reach_the_api() {
    let dir = TempDir::new("guard");
    let app = router(AppState::new(dir.path().to_path_buf(), None, None));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let client = reqwest::Client::new();
    let url = format!("http://{address}/v1/note");
    let note = || {
        client
            .post(&url)
            .body(r#"{"session":"s1","text":"planted by a web page"}"#)
    };

    let cross_site = note().header(ORIGIN, "http://attacker.example");
    assert_eq!(cross_site.send().await.unwrap().status(), 403);
    let rebound = note().header(HOST, "attacker.example");
    assert_eq!(rebound.send().await.unwrap().status(), 403);
    assert_eq!(note().send().await.unwrap().status(), 200);
}
