mod common;
use agent_brain::brain::{NoteInput, RecallInput, Relation};
use agent_brain::client::HttpClient;
use agent_brain::server::{AppState, router};
use common::TempDir;
use serde_json::{Value, json};
use std::path::PathBuf;

async fn start_server(root: PathBuf) -> (String, tokio::task::JoinHandle<()>) {
    let state = AppState::new(root, None, None);
    let app = router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn a_client_can_write_recall_and_read_through_the_daemon() {
    let dir = TempDir::new("roundtrip");
    let (base, server) = start_server(dir.path().to_path_buf()).await;
    let client = HttpClient::new(&base);

    let first = client
        .note(NoteInput {
            session_id: "s1".into(),
            text: "Fuel evaporates at 6 percent a week.".into(),
            slot: Some("fuel-evaporation-rate".into()),
            entities: vec!["unit/5th-light".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(first.id.starts_with("fact/s1/"));

    let corrected = client
        .note(NoteInput {
            session_id: "s1".into(),
            text: "Commonwealth fuel evaporates at 9 percent a week.".into(),
            slot: Some("fuel-evaporation-rate".into()),
            entities: vec!["unit/5th-light".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        corrected.superseded,
        Some(first.id),
        "the correction closes the first claim"
    );

    let recall = client
        .recall(RecallInput {
            query: Some("how fast does fuel evaporate".into()),
            limit: Some(4),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        recall.block.contains("9 percent"),
        "block: {}",
        recall.block
    );
    assert!(
        !recall.block.contains("6 percent"),
        "block: {}",
        recall.block
    );
    assert!(recall.approx_tokens > 0);

    let hits = client
        .search("evaporates", Some(5), None, None)
        .await
        .unwrap();
    assert!(!hits.is_empty(), "the log still holds both notes");

    let window = client.read("s1", 0, 10).await.unwrap();
    assert_eq!(window.len(), 2, "both notes are in the transcript");

    let sessions = client.sessions().await.unwrap();
    assert_eq!(sessions[0].id, "s1");

    let graph = client.graph(50, "knowledge", None).await.unwrap();
    assert!(graph.nodes.iter().any(|node| node.label == "Fact"));
    assert!(graph.edges.iter().any(|edge| edge.r#type == "SUPERSEDES"));

    let stats: Value = client.stats().await.unwrap();
    assert_eq!(stats["facts"].as_u64(), Some(2));
    server.abort();
}

/// An episode written through the daemon must keep its turn. The route dropped it
/// for every live game, so "what happened in week 19" fell back to cosine and the
/// nearest week won - a bug the import path could never show, because the CLI
/// passes the field itself.
#[tokio::test]
async fn an_episode_keeps_the_turn_it_was_written_for() {
    let dir = TempDir::new("turn");
    let (base, server) = start_server(dir.path().to_path_buf()).await;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{base}/v1/episode"))
        .json(&json!({
            "session": "live-session",
            "id": "live-session/t19",
            "kind": "turn",
            "turn": 19,
            "text": "Turn 19: the release pipeline migrated to the new runner",
            "entities": [],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);

    let response = client
        .post(format!("{base}/v1/recall"))
        .json(&json!({
            "query": "what happened in turn 19",
            "session": "live-session",
            "limit": 3,
        }))
        .send()
        .await
        .unwrap();
    let body: Value = response.json().await.unwrap();
    assert!(
        body["block"].as_str().unwrap_or("").contains("new runner"),
        "the turn is found by its number, not by nearest meaning: {body}"
    );
    server.abort();
}

#[tokio::test]
async fn a_client_can_mark_a_standing_rule_and_retire_it() {
    let dir = TempDir::new("curate");
    let (base, server) = start_server(dir.path().to_path_buf()).await;
    let client = HttpClient::new(&base);
    let project = Some("/work/cfna");

    let note = client
        .note(NoteInput {
            session_id: "s1".into(),
            project: project.map(Into::into),
            text: "Run just check before opening a pull request.".into(),
            ..Default::default()
        })
        .await
        .unwrap();

    client
        .set_standing(&note.id, project, None, true)
        .await
        .unwrap();
    let marked = client.standing(project, None).await.unwrap();
    assert_eq!(marked.rules.len(), 1);
    assert!(marked.block.contains("Run just check"));

    client
        .set_standing(&note.id, project, None, false)
        .await
        .unwrap();
    assert!(
        client
            .standing(project, None)
            .await
            .unwrap()
            .rules
            .is_empty()
    );

    client
        .retire(&note.id, Some("obsolete"), None)
        .await
        .unwrap();
    let recall = client
        .recall(RecallInput {
            query: Some("just check pull request".into()),
            project: project.map(Into::into),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        recall
            .pointers
            .iter()
            .all(|p| p.id.as_ref() != Some(&note.id))
    );

    let again = reqwest::Client::new()
        .post(format!("{base}/v1/retire"))
        .json(&json!({ "id": note.id }))
        .send()
        .await
        .unwrap();
    assert_eq!(again.status().as_u16(), 400, "retiring twice is refused");
    server.abort();
}

#[tokio::test]
async fn projects_merge_through_the_daemon() {
    let dir = TempDir::new("merge");
    let (base, server) = start_server(dir.path().to_path_buf()).await;
    let client = HttpClient::new(&base);
    for (session, project) in [("s1", "old"), ("s2", "new")] {
        client
            .note(NoteInput {
                session_id: session.into(),
                text: format!("A note in {project}."),
                project: Some(project.into()),
                ..Default::default()
            })
            .await
            .unwrap();
    }

    assert!(client.merge_projects("nowhere", "new").await.is_err());
    let merged = client.merge_projects("old", "new").await.unwrap();
    assert_eq!(merged.sessions, 1);
    let projects = client.projects().await.unwrap();
    assert!(projects.iter().all(|project| project.id != "old"));
    server.abort();
}

#[tokio::test]
async fn projects_link_through_the_daemon() {
    let dir = TempDir::new("link");
    let (base, server) = start_server(dir.path().to_path_buf()).await;
    let client = HttpClient::new(&base);
    for project in ["v1", "v2"] {
        client
            .note(NoteInput {
                session_id: project.into(),
                text: format!("A note in {project}."),
                project: Some(project.into()),
                ..Default::default()
            })
            .await
            .unwrap();
    }

    let link = client
        .link_projects("v2", Relation::PartOf, "v1")
        .await
        .unwrap();
    assert_eq!(client.project_links().await.unwrap(), [link]);
    let bad = reqwest::Client::new()
        .post(format!("{base}/v1/projects/link"))
        .json(&json!({ "from": "v2", "relation": "begat", "to": "v1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status().as_u16(), 400);
    client.unlink_projects("v1", "v2").await.unwrap();
    assert!(client.project_links().await.unwrap().is_empty());
    server.abort();
}

#[test]
fn only_loopback_may_be_spoken_to_in_the_clear() {
    use agent_brain::client::is_plaintext_off_machine as off_machine;
    for url in [
        "http://127.0.0.1:4319",
        "http://localhost:4319",
        "http://[::1]:4319",
        "http://0.0.0.0:4319",
        "https://brain.example",
    ] {
        assert!(!off_machine(url), "{url}");
    }
    assert!(off_machine("http://192.168.1.10:4319"));
    assert!(off_machine("http://brain.lan:4319"));
}
