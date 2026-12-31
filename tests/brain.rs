mod common;
use agent_brain::brain::{
    Brain, BrainOptions, EndSession, NoteInput, RecallInput, RecallMode, ReflectInput,
    StartSession, WriteEpisodeInput,
};
use agent_brain::embed::{EmbedError, Embedder, hashing_embedder};
use agent_brain::llm::{Llm, fake_llm};
use agent_brain::store::Store;
use agent_brain::transcripts::{EventRow, SearchOptions};
use async_trait::async_trait;
use common::TempDir;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::sync::Arc;

fn open_brain(
    root: &Path,
    embedder: Option<Arc<dyn Embedder>>,
    llm: Option<Arc<dyn Llm>>,
) -> Brain {
    let mut options = BrainOptions::new(root);
    if let Some(embedder) = embedder {
        options = options.embedder(embedder);
    }
    if let Some(llm) = llm {
        options = options.llm(llm);
    }
    Brain::open(options).unwrap()
}

fn event(seq: i64, kind: &str, text: &str, turn: Option<i64>) -> EventRow {
    EventRow {
        seq,
        kind: kind.into(),
        text: text.into(),
        turn,
        ..Default::default()
    }
}

fn note(session: &str, text: &str, entities: &[&str], slot: Option<&str>) -> NoteInput {
    NoteInput {
        session_id: session.into(),
        text: text.into(),
        entities: entities.iter().map(|value| value.to_string()).collect(),
        slot: slot.map(String::from),
        ..Default::default()
    }
}

#[test]
fn schema_install_is_idempotent() {
    let dir = TempDir::new("schema");
    let path = dir.path().join("graph.rl");
    Store::open(&path, None).unwrap();
    let mut reopened = Store::open(&path, None).unwrap();
    assert_eq!(reopened.stats().unwrap().facts, 0);
}

#[tokio::test]
async fn a_note_is_recalled_by_the_entity_it_is_about_with_a_citation() {
    let dir = TempDir::new("note-entity");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("game-42".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &session,
            &[
                event(0, "turn", "Axis begins Game-Turn 3", Some(3)),
                event(
                    1,
                    "refusal",
                    "move rejected: out of supply beyond C4023",
                    Some(3),
                ),
            ],
        )
        .unwrap();
    let written = brain
        .note(note(
            &session,
            "7th Armoured cannot outrun its supply line past C4023: it loses a strength point per turn out of supply.",
            &["unit/cw/7th-armoured", "hex/C4023"],
            Some("unit/cw/7th-armoured/supply-range"),
        ))
        .await
        .unwrap();
    assert!(written.id.starts_with("fact/"));

    let recall = brain
        .recall(RecallInput {
            entities: vec!["unit/cw/7th-armoured".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!recall.pointers.is_empty(), "the note is recalled");
    let fact = recall
        .pointers
        .iter()
        .find(|pointer| pointer.text.contains("supply line"))
        .expect("the fact is among the pointers");
    assert!(
        fact.citation.starts_with("game-42#"),
        "citation: {}",
        fact.citation
    );
    assert!(
        fact.citation["game-42#".len()..]
            .chars()
            .all(|c| c.is_ascii_digit())
    );
    assert!(recall.block.starts_with("[MEMORY]"));
    assert!(recall.approx_tokens < 600, "a recall block stays small");

    let unlinked = brain
        .recall(RecallInput {
            entities: vec!["unit/cw/7th-armoured".into()],
            mode: Some(RecallMode::Vector),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        unlinked.pointers.is_empty(),
        "vector mode follows no entity links"
    );
}

#[tokio::test]
async fn a_corrected_note_closes_its_predecessor_instead_of_overwriting_it() {
    let dir = TempDir::new("supersede");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("game-42".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .note(note(
            &session,
            "supply range is 4 hexes",
            &["unit/x"],
            Some("unit/x/range"),
        ))
        .await
        .unwrap();
    let second = brain
        .note(note(
            &session,
            "supply range is 3 hexes in rough",
            &["unit/x"],
            Some("unit/x/range"),
        ))
        .await
        .unwrap();
    assert!(second.superseded.is_some(), "the first fact was superseded");

    let open = brain
        .recall(RecallInput {
            entities: vec!["unit/x".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        open.pointers
            .iter()
            .filter(|pointer| pointer.kind == "fact")
            .count(),
        1,
        "only the current fact is recalled"
    );
    assert!(open.pointers[0].text.contains("3 hexes"));

    // The superseded fact is still in the graph: nothing is deleted.
    let chain = brain
        .store
        .all(
            "MATCH (new:Fact)-[:SUPERSEDES]->(old:Fact) RETURN old.text AS old",
            &json!({}),
        )
        .unwrap();
    assert_eq!(chain.len(), 1);
    assert!(chain[0]["old"].as_str().unwrap().contains("4 hexes"));
}

#[tokio::test]
async fn transcript_search_finds_a_past_session_without_any_graph_node() {
    let dir = TempDir::new("transcript-search");
    let mut brain = open_brain(dir.path(), None, None);
    let first = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &first,
            &[event(
                0,
                "turn",
                "the Axis convoy reached Benghazi with 400 tons of fuel",
                None,
            )],
        )
        .unwrap();
    let second = brain
        .start_session(StartSession {
            id: Some("game-2".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(&second, &[event(0, "turn", "nothing happened", None)])
        .unwrap();

    let recall = brain
        .recall(RecallInput {
            query: Some("convoy Benghazi fuel".into()),
            limit: Some(4),
            ..Default::default()
        })
        .await
        .unwrap();
    let hit = recall
        .pointers
        .iter()
        .find(|pointer| pointer.kind == "transcript")
        .expect("the earlier session is found by text alone");
    assert_eq!(hit.citation, "game-1#0");
}

#[tokio::test]
async fn reflect_is_gated_and_a_session_that_taught_nothing_writes_nothing() {
    let dir = TempDir::new("reflect-gated");
    let llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": false,
        "why": "routine moves, nothing generalizable"
    })]));
    let mut brain = open_brain(dir.path(), None, Some(llm));
    let session = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(&session, &[event(0, "turn", "moved some units", None)])
        .unwrap();
    let reflection = brain
        .reflect(ReflectInput {
            session_id: session,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(!reflection.reusable);
    assert_eq!(reflection.written.procedures, 0);
    assert_eq!(reflection.written.doctrines, 0);
    assert_eq!(reflection.written.facts, 0);
    assert_eq!(brain.store.stats().unwrap().procedures, 0);
}

#[tokio::test]
async fn reflect_writes_a_procedure_that_a_later_session_can_recall() {
    let dir = TempDir::new("reflect-procedure");
    let llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "it worked out how to measure whether a formation is outrunning supply",
        "procedures": [{
            "title": "Measure whether a formation outruns supply",
            "steps": [
                "take the hex distance from the formation to its nearest stocked depot",
                "trace the road network; a rough-ground hexside costs one hex of reach",
                "compare with the fuel draw per Game-Turn"
            ],
            "caveats": ["truck delivery extends reach by 12 hexes but consumes a truck point"],
            "about": ["unit/cw/7th-armoured", "concept/supply-range"]
        }],
        "doctrines": [{
            "text": "hold armour within reach of a stocked depot",
            "about": ["concept/supply-range"]
        }]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(llm));
    let session = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &session,
            &[event(0, "refusal", "move rejected: out of supply", None)],
        )
        .unwrap();
    let reflection = brain
        .reflect(ReflectInput {
            session_id: session,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(reflection.reusable);
    assert_eq!(reflection.written.procedures, 1);
    assert_eq!(reflection.written.doctrines, 1);

    let recall = brain
        .recall(RecallInput {
            query: Some("how do I measure supply reach".into()),
            entities: vec!["concept/supply-range".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    let procedure = recall
        .pointers
        .iter()
        .find(|pointer| pointer.kind == "procedure")
        .expect("the procedure surfaces");
    assert!(procedure.text.contains("outruns supply"));
    assert_eq!(
        procedure.steps.as_ref().map(Vec::len),
        Some(3),
        "steps are carried, not just a title"
    );
    assert!(
        recall.block.contains("caveats:"),
        "the block shows caveats, which is the point of storing a method"
    );
}

#[tokio::test]
async fn the_graph_is_readable_for_an_inspector() {
    let dir = TempDir::new("graph");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .note(note(
            &session,
            "the pasta rule costs water",
            &["concept/pasta"],
            None,
        ))
        .await
        .unwrap();
    let graph = brain.graph(250, "knowledge", None).unwrap();
    assert!(
        graph.nodes.len() >= 3,
        "project, session, episode, entity, fact"
    );
    assert!(graph.edges.iter().any(|edge| edge.r#type == "MENTIONS"));
    assert!(graph.edges.iter().any(|edge| edge.r#type == "FROM"));
    for label in ["Fact", "Episode", "Session"] {
        let node = graph.nodes.iter().find(|node| node.label == label).unwrap();
        let at = node.at.as_deref().unwrap_or_default();
        assert!(at.starts_with("20") && at.contains('T'), "{label}: {at:?}");
    }
}

#[tokio::test]
async fn a_note_on_a_session_nobody_started_still_links_the_entities_it_is_about() {
    let dir = TempDir::new("adhoc");
    let mut brain = open_brain(dir.path(), None, None);
    // The MCP client's default session is "adhoc"; before this, WRITE_EPISODE's
    // MATCH on a missing Session silently dropped every entity link after it.
    brain
        .note(note(
            "never-started",
            "The 5th Light cannot move without fuel, and fuel evaporates.",
            &["unit/5th-light"],
            None,
        ))
        .await
        .unwrap();

    let graph = brain.graph(50, "knowledge", None).unwrap();
    let entity = graph.nodes.iter().find(|node| node.id == "unit/5th-light");
    assert!(entity.is_some(), "entity node should exist");
    assert!(
        graph.edges.iter().any(|edge| {
            edge.source == "never-started/note/0" && edge.target == "unit/5th-light"
        }),
        "episode should mention the entity"
    );

    let recall = brain
        .recall(RecallInput {
            entities: vec!["unit/5th-light".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        recall.block.contains("5th Light") || recall.block.contains("cannot move"),
        "block: {}",
        recall.block
    );
}

#[tokio::test]
async fn a_superseded_note_does_not_come_back_through_the_log() {
    let dir = TempDir::new("log-supersede");
    let mut brain = open_brain(dir.path(), None, None);
    // The log is immutable, but "what do I currently believe" must stop serving the
    // event that taught the old value. Otherwise recall contradicts itself.
    brain
        .note(note(
            "gt1",
            "Fuel evaporates at 6 percent a week; carry a small margin.",
            &["unit/5th-light"],
            Some("fuel-evaporation-rate"),
        ))
        .await
        .unwrap();
    let corrected = brain
        .note(note(
            "gt3",
            "Commonwealth fuel evaporates at 9 percent a week; plan a 10 percent margin.",
            &["unit/5th-light"],
            Some("fuel-evaporation-rate"),
        ))
        .await
        .unwrap();
    assert!(
        corrected.superseded.is_some(),
        "the second note should close the first"
    );

    let recall = brain
        .recall(RecallInput {
            query: Some("how fast does fuel evaporate".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        recall.block.contains("9 percent"),
        "the open belief is served"
    );
    assert!(
        !recall.block.contains("6 percent"),
        "the closed belief is not: {}",
        recall.block
    );

    // The history is still readable on purpose: an explicit search finds it.
    let history = brain
        .transcripts
        .search(
            "small margin",
            &SearchOptions {
                open_only: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(history.len(), 1, "a closed event remains in the log");
    let open = brain
        .transcripts
        .search(
            "small margin",
            &SearchOptions {
                open_only: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(open.len(), 0, "but it is not an open belief");
}

struct FloorEmbedder;

#[async_trait]
impl Embedder for FloorEmbedder {
    fn id(&self) -> &str {
        "test:floor"
    }

    fn dim(&self) -> usize {
        4
    }

    fn relevance_floor(&self) -> f64 {
        0.76
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f64>>, EmbedError> {
        // Axis 0 for fuel, axis 1 for anything else: similarity is 1 or 0, so the
        // test measures the floor rather than a model's mood.
        Ok(texts
            .iter()
            .map(|text| {
                let mut vector = vec![0.0; 4];
                vector[if text.to_lowercase().contains("fuel") {
                    0
                } else {
                    1
                }] = 1.0;
                vector
            })
            .collect())
    }
}

#[tokio::test]
async fn a_neighbour_below_the_embedder_floor_is_not_about_the_query() {
    let dir = TempDir::new("floor");
    let embedder: Arc<dyn Embedder> = Arc::new(FloorEmbedder);
    let mut brain = open_brain(dir.path(), Some(embedder), None);
    brain
        .note(note(
            "test-session",
            "Fuel evaporates at 9 percent a week",
            &["fuel"],
            Some("fuel"),
        ))
        .await
        .unwrap();
    let near = brain
        .recall(RecallInput {
            query: Some("how fast does fuel go off".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        near.pointers
            .iter()
            .any(|pointer| pointer.via.as_deref() == Some("vector")),
        "the fact about fuel should come back"
    );
    let far = brain
        .recall(RecallInput {
            query: Some("which garrison held Tobruk".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        far.block, "",
        "an unrelated question returns nothing, not the nearest lie"
    );
}

#[test]
fn opening_a_store_does_not_rewrite_it() {
    let dir = TempDir::new("no-rewrite");
    let path = dir.path().join("graph.rl");
    let stamp = || {
        let mut store = Store::open(&path, None).unwrap();
        store
            .one(
                "MATCH (m:Meta {key: 'schema'}) RETURN toString(m.updatedAt) AS updatedAt",
                &json!({}),
            )
            .unwrap()
            .and_then(|row| row["updatedAt"].as_str().map(String::from))
    };
    let first = stamp();
    assert!(first.is_some(), "a new store stamps itself");
    assert_eq!(
        stamp(),
        first,
        "reopening an unchanged store leaves it untouched"
    );
}

#[tokio::test]
async fn projects_are_separate_scopes_in_one_local_brain() {
    let dir = TempDir::new("projects");
    let mut brain = open_brain(dir.path(), None, None);
    let alpha = brain
        .start_session(StartSession {
            id: Some("alpha-1".into()),
            agent: Some("pi".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    let beta = brain
        .start_session(StartSession {
            id: Some("beta-1".into()),
            agent: Some("claude".into()),
            project: Some("beta".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .note(NoteInput {
            project: Some("alpha".into()),
            ..note(
                &alpha,
                "The alpha deploy uses just deploy-alpha.",
                &["project/alpha"],
                Some("alpha/deploy"),
            )
        })
        .await
        .unwrap();
    brain
        .append_events(&beta, &[event(0, "turn", "nothing reusable in beta", None)])
        .unwrap();

    assert!(
        dir.path().join("graph.rl").exists(),
        "one store at the root"
    );
    let alpha_recall = brain
        .recall(RecallInput {
            query: Some("deploy alpha".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        alpha_recall.block.contains("uses just"),
        "block={:?}",
        alpha_recall.block
    );
    let beta_recall = brain
        .recall(RecallInput {
            query: Some("deploy alpha".into()),
            project: Some("beta".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(beta_recall.block, "", "beta does not see alpha's facts");

    let graph = brain.graph(80, "knowledge", Some("alpha")).unwrap();
    assert!(graph.nodes.iter().any(|node| node.label == "Project"));
    assert!(graph.edges.iter().any(|edge| edge.r#type == "IN_PROJECT"));
    assert!(brain.projects().unwrap().iter().any(|p| p.id == "alpha"));
}

#[tokio::test]
async fn a_named_turn_outranks_the_episodes_entity_traversal_prefers() {
    let dir = TempDir::new("named-turn");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("long-game".into()),
            ..Default::default()
        })
        .unwrap();
    for turn in [1, 2, 50, 111] {
        brain
            .write_episode_embedded(WriteEpisodeInput {
                session_id: session.clone(),
                id: Some(format!("{session}/t{turn}")),
                kind: Some("turn".into()),
                turn: Some(turn),
                text: format!(
                    "Game-Turn {turn}: convoy {} t; unit 4 in supply",
                    turn * 100
                ),
                entities: vec!["unit/4".into()],
                ..Default::default()
            })
            .await
            .unwrap();
    }
    let recall = brain
        .recall(RecallInput {
            query: Some("turn 50 Axis".into()),
            entities: vec!["unit/4".into()],
            session: Some(session.clone()),
            limit: Some(4),
            ..Default::default()
        })
        .await
        .unwrap();
    let first = &recall.pointers[0];
    assert!(
        first.text.starts_with("Game-Turn 50:"),
        "expected week 50 first, got {}",
        first.text
    );
    assert!(
        recall.pointers.len() > 1,
        "the other hits still answer around it"
    );
}

#[tokio::test]
async fn derived_nodes_are_linked_to_the_session_they_were_learned_in() {
    let dir = TempDir::new("derived-links");
    let llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "a refusal named the cost",
        "doctrines": [{
            "text": "a refusal is information about the map, not an accident"
        }]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(llm));
    let session = brain
        .start_session(StartSession {
            id: Some("camp-9".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &session,
            &[event(0, "refusal", "move rejected: impassable hex", None)],
        )
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session.clone(),
            ..Default::default()
        })
        .await
        .unwrap();

    let graph = brain.graph(80, "knowledge", None).unwrap();
    let edges: Vec<_> = graph
        .edges
        .iter()
        .filter(|edge| edge.r#type == "IN_SESSION")
        .collect();
    assert!(
        edges
            .iter()
            .any(|edge| edge.target == session && edge.source.starts_with("doc/")),
        "the doctrine points at its game, edges: {:?}",
        edges
    );
    assert_eq!(
        brain.link_derived_to_sessions().unwrap(),
        0,
        "linking twice changes nothing"
    );
}

#[tokio::test]
async fn hashing_embedder_works_inside_a_brain() {
    let dir = TempDir::new("hash-brain");
    let embedder: Arc<dyn Embedder> = Arc::new(hashing_embedder(64).unwrap());
    let mut brain = open_brain(dir.path(), Some(embedder), None);
    let session = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .end_session(
            &session,
            EndSession {
                turns: Some(3),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(brain.store.stats().unwrap().sessions, 1);
}

#[tokio::test]
async fn an_episode_without_a_seq_does_not_claim_a_transcript_position() {
    let dir = TempDir::new("episode-seq");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("live".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .write_episode_embedded(WriteEpisodeInput {
            session_id: session.clone(),
            id: Some("live/t1".into()),
            kind: Some("turn".into()),
            turn: Some(1),
            text: "Game-Turn 1: a quiet week".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    let row = brain
        .store
        .one(
            "MATCH (e:Episode {id: $id}) RETURN e.seq AS seq",
            &json!({ "id": "live/t1" }),
        )
        .unwrap()
        .unwrap();
    assert!(
        row["seq"].is_null(),
        "no invented seq on the episode: {row}"
    );
}

#[tokio::test]
async fn a_note_after_events_gets_a_seq_after_the_transcript_tail() {
    let dir = TempDir::new("note-seq");
    let mut brain = open_brain(dir.path(), None, None);
    let session = brain
        .start_session(StartSession {
            id: Some("game-1".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &session,
            &[
                event(0, "turn", "first turn", None),
                event(1, "turn", "second turn", None),
            ],
        )
        .unwrap();
    let written = brain
        .note(note(
            &session,
            "the supply range is four hexes",
            &["unit/x"],
            None,
        ))
        .await
        .unwrap();
    assert_eq!(written.id, "fact/game-1/2");
    assert_eq!(written.episode_id, "game-1/note/2");
    let rows = brain.transcripts.read(&session, 0, 10).unwrap();
    assert_eq!(
        rows.len(),
        3,
        "the note row must not collide with event seq 0"
    );
    assert_eq!(rows[2].kind, "note");
    assert_eq!(rows[2].r#ref.as_deref(), Some(written.id.as_str()));
}

struct BrokenEmbedder;

#[async_trait]
impl Embedder for BrokenEmbedder {
    fn id(&self) -> &str {
        "broken"
    }
    fn dim(&self) -> usize {
        8
    }
    fn relevance_floor(&self) -> f64 {
        0.0
    }
    async fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f64>>, EmbedError> {
        Err(EmbedError::Request("down".into()))
    }
}

#[tokio::test]
async fn reembed_moves_a_store_to_another_dimension() {
    let dir = TempDir::new("reembed");
    let text = "deploy homelab with just";
    {
        let mut brain = open_brain(
            dir.path(),
            Some(Arc::new(hashing_embedder(16).unwrap())),
            None,
        );
        brain
            .note(NoteInput {
                session_id: "s1".into(),
                text: text.into(),
                ..Default::default()
            })
            .await
            .unwrap();
        brain.store.checkpoint().unwrap();
    }

    // A failing embedder changes nothing and leaves no backup behind.
    assert!(
        agent_brain::brain::reembed(dir.path(), Arc::new(BrokenEmbedder))
            .await
            .is_err()
    );
    let backups = || {
        fs::read_dir(dir.path())
            .unwrap()
            .filter(|entry| {
                let name = entry.as_ref().unwrap().file_name();
                name.to_string_lossy().starts_with("graph.rl.bak-")
            })
            .count()
    };
    assert_eq!(backups(), 0);

    let embedder: Arc<dyn Embedder> = Arc::new(hashing_embedder(64).unwrap());
    let report = agent_brain::brain::reembed(dir.path(), embedder.clone())
        .await
        .unwrap();
    assert_eq!((report.facts, report.dim), (1, 64));
    assert!(report.backup.is_file());
    assert_eq!(backups(), 1);

    let mut brain = open_brain(dir.path(), Some(embedder.clone()), None);
    let vector = embedder.embed(&[text.to_string()]).await.unwrap().remove(0);
    let hit = brain
        .store
        .one(
            "MATCH (f:Fact) SEARCH f IN (VECTOR INDEX fact_embedding FOR $vector
             WHERE f.closedAt IS NULL LIMIT 1) SCORE AS score
             RETURN f.text AS text, score",
            &json!({ "vector": vector }),
        )
        .unwrap()
        .expect("the rebuilt index answers a 64-dimension query");
    assert_eq!(hit["text"], text);
    assert!(hit["score"].as_f64().unwrap() > 0.99);
}

#[tokio::test]
async fn extracted_claims_cite_the_supporting_event_and_fall_back_to_reflection() {
    let dir = TempDir::new("citation-seq");
    let llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "learned parser location",
        "facts": [
            { "text": "The parser lives in crates/parser.", "seq": 5 },
            { "text": "Cargo builds are cached in target.", "seq": 999 }
        ]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(llm));
    let session = brain
        .start_session(StartSession {
            id: Some("s1".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    let events: Vec<EventRow> = (0..6)
        .map(|seq| {
            if seq == 5 {
                event(seq, "user", "the parser lives in crates/parser", Some(1))
            } else {
                event(seq, "tool", "tool output", Some(1))
            }
        })
        .collect();
    brain.append_events(&session, &events).unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session,
            ..Default::default()
        })
        .await
        .unwrap();
    let rows = brain
        .store
        .all(
            "MATCH (f:Fact) WHERE f.closedAt IS NULL RETURN f.id AS id, f.text AS text",
            &json!({}),
        )
        .unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        let id = row["id"].as_str().unwrap();
        let text = row["text"].as_str().unwrap();
        let source = brain.source_events(id, 0).unwrap().unwrap();
        assert_eq!(source.events.len(), 1);
        if text.contains("parser") {
            assert_eq!(
                source.events[0].seq, 5,
                "citation resolves to the source turn"
            );
            assert_eq!(source.events[0].kind, "user");
        } else {
            assert_eq!(
                source.events[0].kind, "reflection",
                "an unknown supporting seq falls back to the reflection row"
            );
        }
    }
}

#[tokio::test]
async fn transient_session_snapshots_are_filtered_from_extraction() {
    let dir = TempDir::new("transient");
    let llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "w",
        "facts": [
            { "text": "At the end of this session PR #2 on branch feat/standing-rules was open and unmerged, main was at commit 1518755" },
            { "text": "A 30-minute keep-warm check runs while the session is open" },
            { "text": "JSON helpers live in src/json.rs." }
        ]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(llm));
    let session = brain
        .start_session(StartSession {
            id: Some("s1".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(&session, &[event(0, "user", "moved helpers", Some(1))])
        .unwrap();
    let reflection = brain
        .reflect(ReflectInput {
            session_id: session,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(reflection.written.facts, 1);
    let texts = brain
        .store
        .all("MATCH (f:Fact) RETURN f.text AS text", &json!({}))
        .unwrap();
    assert_eq!(texts.len(), 1);
    assert!(texts[0]["text"].as_str().unwrap().contains("src/json.rs"));
}

#[tokio::test]
async fn a_later_reflection_can_retire_an_earlier_session_claim() {
    let dir = TempDir::new("retire-session");
    let first_llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "old observation",
        "facts": [{ "text": "JSON helpers live in brain.rs." }]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(first_llm));
    let session = brain
        .start_session(StartSession {
            id: Some("s1".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &session,
            &[event(0, "user", "helpers are in brain.rs", Some(1))],
        )
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    let old_id = brain
        .store
        .one(
            "MATCH (f:Fact) WHERE f.closedAt IS NULL RETURN f.id AS id",
            &json!({}),
        )
        .unwrap()
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    brain.close().unwrap();
    drop(brain);

    let second_llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "helpers were consolidated",
        "retires": [old_id],
        "facts": [{ "text": "JSON helpers live in src/json.rs and time helpers in src/util.rs." }]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(second_llm));
    brain
        .append_events(
            &session,
            &[event(2, "user", "consolidated helpers", Some(2))],
        )
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session,
            ..Default::default()
        })
        .await
        .unwrap();
    let closed = brain
        .store
        .one(
            "MATCH (f:Fact {id: $id}) RETURN f.closedAt IS NOT NULL AS closed",
            &json!({ "id": old_id }),
        )
        .unwrap()
        .unwrap();
    assert_eq!(closed["closed"], true, "the earlier claim was retired");
}

#[tokio::test]
async fn reflection_cannot_retire_a_standing_rule_or_another_session_claim() {
    let dir = TempDir::new("retire-guard");
    let first_llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "w",
        "facts": [
            { "text": "Run just check before a PR." },
            { "text": "The deploy script lives in scripts/deploy.sh." }
        ]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(first_llm));
    let session = brain
        .start_session(StartSession {
            id: Some("s1".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(&session, &[event(0, "user", "run checks", Some(1))])
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
    let facts = brain
        .store
        .all(
            "MATCH (f:Fact) WHERE f.closedAt IS NULL RETURN f.id AS id, f.text AS text ORDER BY f.text",
            &json!({}),
        )
        .unwrap();
    let standing = facts
        .iter()
        .find(|row| row["text"].as_str().unwrap().contains("just check"))
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let other = facts
        .iter()
        .find(|row| row["text"].as_str().unwrap().contains("deploy script"))
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    brain.set_standing(&standing, None, None, true).unwrap();
    brain.close().unwrap();
    drop(brain);

    let second_llm: Arc<dyn Llm> = Arc::new(fake_llm(vec![json!({
        "reusable": true,
        "why": "w",
        "retires": [standing, other],
        "facts": [{ "text": "The run script is scripts/check.sh." }]
    })]));
    let mut brain = open_brain(dir.path(), None, Some(second_llm));
    let other_session = brain
        .start_session(StartSession {
            id: Some("s2".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .append_events(
            &other_session,
            &[event(0, "user", "changed the run script", Some(1))],
        )
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: other_session,
            ..Default::default()
        })
        .await
        .unwrap();
    for id in [standing, other] {
        let row = brain
            .store
            .one(
                "MATCH (f:Fact {id: $id}) RETURN f.closedAt IS NULL AS open",
                &json!({ "id": id }),
            )
            .unwrap()
            .unwrap();
        assert_eq!(row["open"], true, "{id} must stay open");
    }
}
