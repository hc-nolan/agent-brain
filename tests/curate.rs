//! Standing rules, retiring, duplicates and process recall.

use agent_brain::brain::{
    Brain, BrainOptions, NoteInput, Recall, RecallInput, ReflectInput, Relation,
};
use agent_brain::embed::{EmbedError, Embedder, hashing_embedder};
use agent_brain::hook::{HookRequest, drain_spool, process, spool_request};
use agent_brain::llm::fake_llm;
use agent_brain::transcripts::EventRow;
use async_trait::async_trait;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "agent-brain-curate-{tag}-{}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open(root: &Path, answers: Vec<Value>) -> Brain {
    let embedder: Arc<dyn Embedder> = Arc::new(hashing_embedder(256).unwrap());
    open_with_embedder(root, answers, embedder)
}

fn open_with_embedder(root: &Path, answers: Vec<Value>, embedder: Arc<dyn Embedder>) -> Brain {
    Brain::open(
        BrainOptions::new(root)
            .embedder(embedder)
            .llm(Arc::new(fake_llm(answers))),
    )
    .unwrap()
}

/// Every text lands at similarity 1.0, so these tests exercise the identifier
/// compatibility rule in `overlap()` rather than the embedder's score.
struct SameEmbedder;

#[async_trait]
impl Embedder for SameEmbedder {
    fn id(&self) -> &str {
        "same"
    }
    fn dim(&self) -> usize {
        16
    }
    fn relevance_floor(&self) -> f64 {
        0.0
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f64>>, EmbedError> {
        Ok(vec![vec![1.0; 16]; texts.len()])
    }
}

async fn note(brain: &mut Brain, session: &str, project: &str, text: &str) -> String {
    slotted(brain, session, project, text, None).await
}

async fn slotted(
    brain: &mut Brain,
    session: &str,
    project: &str,
    text: &str,
    slot: Option<&str>,
) -> String {
    brain
        .note(NoteInput {
            session_id: session.into(),
            text: text.into(),
            project: Some(project.into()),
            slot: slot.map(String::from),
            ..Default::default()
        })
        .await
        .unwrap()
        .id
}

async fn recall<'a>(brain: &mut Brain, project: impl Into<Option<&'a str>>, query: &str) -> Recall {
    brain
        .recall(RecallInput {
            query: Some(query.into()),
            project: project.into().map(String::from),
            limit: Some(6),
            ..Default::default()
        })
        .await
        .unwrap()
}

/// Reflect on a session that has something in its log.
async fn reflect(brain: &mut Brain, session: &str) -> agent_brain::brain::Reflection {
    let seq = brain
        .transcripts
        .max_seq(session)
        .unwrap()
        .map_or(0, |n| n + 1);
    brain
        .append_events(
            session,
            &[EventRow {
                seq,
                kind: "user".into(),
                text: "go on".into(),
                ..Default::default()
            }],
        )
        .unwrap();
    brain
        .reflect(ReflectInput {
            session_id: session.into(),
            ..Default::default()
        })
        .await
        .unwrap()
}

fn prompt(session: &str, project: &str, text: &str) -> HookRequest {
    HookRequest {
        event: "prompt".into(),
        session: Some(session.into()),
        project: Some(project.into()),
        prompt: Some(text.into()),
        ..Default::default()
    }
}

fn start(session: &str, project: &str) -> HookRequest {
    HookRequest {
        event: "session".into(),
        session: Some(session.into()),
        project: Some(project.into()),
        ..Default::default()
    }
}

#[tokio::test]
async fn a_session_gets_the_rules_once_and_recall_does_not_repeat_them() {
    let dir = TempDir::new("rules");
    let mut brain = open(dir.path(), vec![]);
    let rule = note(&mut brain, "s0", "alpha", "Run `just check` before a PR.").await;
    note(
        &mut brain,
        "s0",
        "alpha",
        "The PR template asks for a check list.",
    )
    .await;
    let marked = brain.set_standing(&rule, None, None, true).unwrap();
    assert_eq!(
        marked.project.id, "alpha",
        "defaults to where it was learned"
    );

    let started = process(&mut brain, start("s1", "alpha")).await.unwrap();
    assert!(started.rules.unwrap().contains("just check"));

    let answer = process(&mut brain, prompt("s1", "alpha", "check before a PR"))
        .await
        .unwrap();
    assert_eq!(answer.rules, None, "the session already has them");
    let recalled = answer.recall.unwrap();
    assert!(recalled.contains("template"), "{recalled}");
    assert!(!recalled.contains("just check"), "{recalled}");

    // A prompt from a session whose start was missed brings the rules itself.
    let late = process(&mut brain, prompt("s2", "alpha", "hello"))
        .await
        .unwrap();
    assert!(late.rules.unwrap().contains("just check"));

    // A compaction starts the session again: the rules are needed again.
    let again = process(&mut brain, start("s1", "alpha")).await.unwrap();
    assert!(again.rules.is_some());

    let other = process(&mut brain, start("s3", "beta")).await.unwrap();
    assert_eq!(other.rules, None);

    brain
        .set_standing(&rule, Some("alpha"), None, false)
        .unwrap();
    let unmarked = process(&mut brain, start("s4", "alpha")).await.unwrap();
    assert_eq!(unmarked.rules, None);
}

#[tokio::test]
async fn a_spooled_start_does_not_count_as_delivering_the_rules() {
    let dir = TempDir::new("spool");
    let mut brain = open(dir.path(), vec![]);
    let rule = note(&mut brain, "s0", "alpha", "Run `just check` before a PR.").await;
    brain.set_standing(&rule, None, None, true).unwrap();
    spool_request(dir.path(), &start("s1", "alpha")).unwrap();
    assert_eq!(drain_spool(&mut brain, dir.path()).await, 1);
    let answer = process(&mut brain, prompt("s1", "alpha", "hello"))
        .await
        .unwrap();
    assert!(answer.rules.is_some());
}

#[tokio::test]
async fn a_retired_entry_is_never_recalled_and_hands_over_its_standing() {
    let dir = TempDir::new("retire");
    let mut brain = open(dir.path(), vec![]);
    let old = note(&mut brain, "s0", "alpha", "The dev server is on port 4319.").await;
    let new = note(&mut brain, "s0", "alpha", "The dev server is on port 5173.").await;
    brain.set_standing(&old, None, None, true).unwrap();

    assert!(brain.retire("fact/none/1", None, None, None).is_err());
    assert!(brain.retire(&old, None, Some(&old), None).is_err());
    brain.retire(&old, Some("moved"), Some(&new), None).unwrap();
    assert!(brain.retire(&old, None, None, None).is_err(), "twice");
    assert!(brain.set_standing(&old, None, None, true).is_err());

    for project in [Some("alpha"), None] {
        let found = recall(&mut brain, project, "which port is the dev server on 4319").await;
        assert!(found.block.contains("5173"), "{}", found.block);
        assert!(!found.block.contains("port 4319"), "{}", found.block);
    }
    let rules = brain.standing(Some("alpha"), None).unwrap();
    assert_eq!(rules.shown(), [new]);
    assert!(
        brain.source_events(&old, 0).unwrap().is_some(),
        "history is kept"
    );
}

#[tokio::test]
async fn a_slot_closes_its_predecessor_only_in_the_same_project() {
    let dir = TempDir::new("slots");
    let mut brain = open(dir.path(), vec![]);
    let slot = Some("dev/port");
    slotted(&mut brain, "a", "alpha", "Alpha dev port is 1111.", slot).await;
    slotted(&mut brain, "b", "beta", "Beta dev port is 2222.", slot).await;
    slotted(&mut brain, "a", "alpha", "Alpha dev port is 3333.", slot).await;
    let alpha = recall(&mut brain, "alpha", "dev port").await.block;
    assert!(alpha.contains("3333") && !alpha.contains("1111"), "{alpha}");
    let beta = recall(&mut brain, "beta", "dev port").await.block;
    assert!(beta.contains("2222"), "{beta}");
}

#[tokio::test]
async fn reflection_adds_what_is_new_and_nothing_else() {
    let dir = TempDir::new("dedupe");
    let doctrine = "Engram stays frozen: do not add features to it.";
    let answer = |doctrine: &str| {
        json!({
            "reusable": true,
            "why": "w",
            "procedures": [],
            "doctrines": [{ "text": doctrine }, { "text": doctrine }],
            "facts": [
                { "text": "The parser lives in crates/parser.", "repository": null },
                { "text": "There is a crates/play crate.", "repository": "acme/other-engine" },
            ],
        })
    };
    let mut brain = open(
        dir.path(),
        vec![
            answer(doctrine),
            answer("Engram stays frozen; do not add features to it"),
        ],
    );
    for session in ["s1", "s2"] {
        brain
            .ensure_session(session, Some("alpha"), None, None, None)
            .unwrap();
    }
    let first = reflect(&mut brain, "s1").await.written;
    assert_eq!((first.doctrines, first.facts, first.known), (1, 1, 1));
    let second = reflect(&mut brain, "s2").await.written;
    assert_eq!((second.doctrines, second.facts, second.known), (0, 0, 3));
    let found = recall(&mut brain, "alpha", "crates play crate").await;
    assert!(!found.block.contains("crates/play"), "{}", found.block);
}

#[tokio::test]
async fn reflection_replaces_a_restated_entry_but_not_a_standing_one() {
    let dir = TempDir::new("restate");
    let old = "Always run the whole test suite and the linter on every crate before you open a pull request for review by the team";
    let new = format!("{old} today");
    let answer =
        |text: &str| json!({ "reusable": true, "why": "w", "doctrines": [{ "text": text }] });
    let mut brain = open(
        dir.path(),
        vec![answer(old), answer(&new), answer(&format!("{old} now"))],
    );
    brain
        .ensure_session("s1", Some("alpha"), None, None, None)
        .unwrap();
    reflect(&mut brain, "s1").await;
    assert_eq!(reflect(&mut brain, "s1").await.written.doctrines, 1);
    let query = "run the test suite before a pull request";
    let doctrines: Vec<_> = recall(&mut brain, "alpha", query)
        .await
        .pointers
        .into_iter()
        .filter(|pointer| pointer.kind == "doctrine")
        .collect();
    assert_eq!(doctrines.len(), 1);
    assert_eq!(doctrines[0].text, new);

    brain
        .set_standing(doctrines[0].id.as_deref().unwrap(), None, None, true)
        .unwrap();
    let third = reflect(&mut brain, "s1").await.written;
    assert_eq!((third.doctrines, third.known), (0, 1));
}

/// Three process questions. Before, each got raw log lines: the nearest
/// vectors all belonged to other projects, doctrines had no vectors, and procedures
/// ranked behind every fact.
#[tokio::test]
async fn process_questions_get_procedures_and_doctrines_before_log_lines() {
    let dir = TempDir::new("process");
    let queries = [
        ("run the tests and lint before a PR", "Run tests and lint"),
        (
            "rebuild before running scenario balance",
            "Run the scenario balance",
        ),
        ("pick up a ticket and work on it", "Pick up a ticket"),
    ];
    let mut brain = open(
        dir.path(),
        vec![json!({
            "reusable": true,
            "why": "w",
            "procedures": [
                { "title": "Run tests and lint before a PR", "steps": ["just check"] },
                { "title": "Run the scenario balance after a rebuild", "steps": ["just balance"] },
            ],
            "doctrines": [{ "text": "Pick up a ticket only when it is not in progress, then work on it" }],
            "facts": [{ "text": "The lint step runs in CI for every PR" }],
        })],
    );
    for n in 0..12 {
        for (query, _) in queries {
            // Another project says it word for word, and this one's log repeats it.
            note(&mut brain, "other", "beta", &format!("{query} {n}")).await;
        }
    }
    let log: Vec<EventRow> = (0..12)
        .flat_map(|n| queries.map(|(query, _)| (n, query)))
        .enumerate()
        .map(|(seq, (n, query))| EventRow {
            seq: seq as i64,
            kind: "tool".into(),
            text: format!("bash (ok): {query} attempt {n}"),
            ..Default::default()
        })
        .collect();
    brain
        .ensure_session("s1", Some("alpha"), None, None, None)
        .unwrap();
    brain.append_events("s1", &log).unwrap();
    reflect(&mut brain, "s1").await;

    for (query, expected) in queries {
        let found = recall(&mut brain, "alpha", query).await;
        let first = &found.pointers[0];
        assert!(
            first.text.starts_with(expected) && first.kind != "fact",
            "{query}: {}",
            found.block
        );
    }
}

#[tokio::test]
async fn knowledge_written_without_an_embedder_gets_vectors_later() {
    let dir = TempDir::new("backfill");
    let mut plain = Brain::open(BrainOptions::new(dir.path())).unwrap();
    note(
        &mut plain,
        "s0",
        "alpha",
        "Deploys go through the staging host.",
    )
    .await;
    drop(plain);
    let mut brain = open(dir.path(), vec![]);
    let missing = brain.unembedded(10).unwrap();
    assert_eq!(missing.len(), 1);
    let texts = [missing[0].text.clone()];
    let vectors = hashing_embedder(256).unwrap().embed(&texts).await.unwrap();
    brain.store_embeddings(&missing, &vectors).unwrap();
    assert!(brain.unembedded(10).unwrap().is_empty());
}

#[tokio::test]
async fn high_similarity_paraphrases_without_conflicting_identifiers_are_deduplicated() {
    let dir = TempDir::new("paraphrase");
    let old = "Configure `AGENT_BRAIN_EMBED_*` before starting the service.";
    let new = "Keep the store under `~/.local/share/agent-brain` before starting the service.";
    let answer =
        |text: &str| json!({ "reusable": true, "why": "w", "doctrines": [{ "text": text }] });
    let mut brain = open_with_embedder(
        dir.path(),
        vec![answer(old), answer(new)],
        Arc::new(SameEmbedder),
    );
    for session in ["s1", "s2"] {
        brain
            .ensure_session(session, Some("alpha"), None, None, None)
            .unwrap();
    }
    reflect(&mut brain, "s1").await;
    let second = reflect(&mut brain, "s2").await.written;
    assert_eq!(
        second.doctrines, 1,
        "the paraphrase replaces the earlier statement"
    );
    let open = brain
        .store
        .all(
            "MATCH (d:Doctrine) WHERE d.closedAt IS NULL RETURN d.text AS text",
            &json!({}),
        )
        .unwrap();
    assert_eq!(open.len(), 1);
    assert_eq!(open[0]["text"].as_str().unwrap(), new);
}

#[tokio::test]
async fn high_similarity_paraphrases_with_conflicting_ports_stay_separate() {
    let dir = TempDir::new("conflict");
    let old = "The dev server listens on port 4319.";
    let new = "The dev server listens on port 5173.";
    let answer =
        |text: &str| json!({ "reusable": true, "why": "w", "doctrines": [{ "text": text }] });
    let mut brain = open_with_embedder(
        dir.path(),
        vec![answer(old), answer(new)],
        Arc::new(SameEmbedder),
    );
    for session in ["s1", "s2"] {
        brain
            .ensure_session(session, Some("alpha"), None, None, None)
            .unwrap();
    }
    reflect(&mut brain, "s1").await;
    let second = reflect(&mut brain, "s2").await.written;
    assert_eq!(
        second.doctrines, 1,
        "the port conflict is a different claim"
    );
    let open = brain
        .store
        .all(
            "MATCH (d:Doctrine) WHERE d.closedAt IS NULL RETURN d.text AS text",
            &json!({}),
        )
        .unwrap();
    assert_eq!(open.len(), 2);
}

#[tokio::test]
async fn a_note_belongs_to_the_project_it_names_not_the_sessions() {
    let dir = TempDir::new("owner");
    let mut brain = open(dir.path(), vec![]);
    note(&mut brain, "s0", "alpha", "Alpha builds with cargo.").await;
    let id = slotted(
        &mut brain,
        "s0",
        "beta",
        "Beta deploys with ansible.",
        Some("beta.deploy"),
    )
    .await;

    let there = recall(&mut brain, "beta", "Beta deploys with ansible").await;
    assert!(format!("{there:?}").contains("ansible"), "{there:?}");
    let here = recall(&mut brain, "alpha", "Beta deploys with ansible").await;
    assert!(!format!("{here:?}").contains("ansible"), "{here:?}");

    let marked = brain.set_standing(&id, None, None, true).unwrap();
    assert_eq!(marked.project.id, "beta");

    // The slot is beta's, whichever session corrects it.
    let next = brain
        .note(NoteInput {
            session_id: "s1".into(),
            text: "Beta deploys with just.".into(),
            project: Some("beta".into()),
            slot: Some("beta.deploy".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(next.superseded.as_deref(), Some(id.as_str()));

    let graph = brain.graph(50, "all", Some("beta")).unwrap();
    assert!(format!("{graph:?}").contains("Beta deploys"), "{graph:?}");
    let graph = brain.graph(50, "all", Some("alpha")).unwrap();
    assert!(
        !graph
            .nodes
            .iter()
            .any(|node| node.label == "Fact" && node.text.contains("Beta deploys")),
        "{graph:?}"
    );
}

#[tokio::test]
async fn merging_moves_sessions_knowledge_and_rules() {
    let dir = TempDir::new("merge");
    let mut brain = open(dir.path(), vec![]);
    let rule = note(&mut brain, "s0", "old", "Run `just check` before a PR.").await;
    note(&mut brain, "s1", "new", "New has its own notes.").await;
    brain.set_standing(&rule, None, None, true).unwrap();

    assert!(brain.merge_projects("nowhere", "new").is_err());
    assert!(brain.merge_projects("old", "old").is_err());
    assert!(brain.merge_projects("old", "nowhere").is_err());
    let merged = brain.merge_projects("old", "new").unwrap();
    assert_eq!((merged.to.id.as_str(), merged.sessions), ("new", 1));

    let started = process(&mut brain, start("s2", "new")).await.unwrap();
    assert!(started.rules.unwrap().contains("just check"));
    let found = recall(&mut brain, "new", "just check before a PR").await;
    assert!(format!("{found:?}").contains("just check"), "{found:?}");
    assert!(brain.merge_projects("old", "new").is_err(), "old is gone");
}

/// Two checkouts called `repo`: the one still on disk is the one meant.
#[tokio::test]
async fn a_shared_name_means_the_project_that_is_still_there() {
    let dir = TempDir::new("namesakes");
    let kept = dir.path().join("kept/repo");
    let gone = dir.path().join("gone/repo");
    for repo in [&kept, &gone] {
        fs::create_dir_all(repo.join(".git")).unwrap();
    }
    let mut brain = open(&dir.path().join("brain"), vec![]);
    note(&mut brain, "s0", gone.to_str().unwrap(), "Gone.").await;
    note(&mut brain, "s1", kept.to_str().unwrap(), "Kept.").await;
    fs::remove_dir_all(&gone).unwrap();

    let id = note(&mut brain, "s2", "repo", "Which one is this?").await;
    let marked = brain.set_standing(&id, None, None, true).unwrap();
    // Project ids drop Windows' `\\?\` verbatim prefix.
    let expected = kept.canonicalize().unwrap();
    let expected = expected.to_string_lossy();
    let expected = expected.strip_prefix(r"\\?\").unwrap_or(&expected);
    assert_eq!(marked.project.id, expected);
}

#[tokio::test]
async fn reflection_drops_every_kind_of_knowledge_about_another_repository() {
    let dir = TempDir::new("external");
    let mut brain = open(
        dir.path(),
        vec![json!({
            "reusable": true,
            "procedures": [{"title": "Release the other", "steps": ["tag"], "repository": "other"}],
            "doctrines": [
                {"text": "The other prefers squashing", "repository": "other"},
                {"text": "Alpha prefers rebasing", "repository": "alpha"}
            ],
            "facts": [{"text": "The other builds with make", "repository": "other"}]
        })],
    );
    note(&mut brain, "s0", "alpha", "Start.").await;
    reflect(&mut brain, "s0").await;
    let graph = format!("{:?}", brain.graph(50, "all", Some("alpha")).unwrap());
    assert!(graph.contains("Alpha prefers rebasing"), "{graph}");
    for foreign in ["Release the other", "squashing", "builds with make"] {
        assert!(!graph.contains(foreign), "{foreign}: {graph}");
    }
}

#[tokio::test]
async fn opening_backfills_owners_and_rehomes_a_deleted_worktree() {
    let dir = TempDir::new("backfill");
    let gone = dir.path().join("repo.wt/hl-5");
    let repo = dir.path().join("repo");
    let root = dir.path().join("brain");
    let id = {
        let mut brain = open(&root, vec![]);
        // Recorded while nothing said the path was a worktree of anything.
        let id = note(&mut brain, "s0", gone.to_str().unwrap(), "Use pnpm.").await;
        brain
            .store
            .write(&["MATCH (:Fact)-[r:IN_PROJECT]->() DELETE r"], &json!({}))
            .unwrap();
        id
    };
    fs::create_dir_all(repo.join(".git")).unwrap();

    let mut brain = open(&root, vec![]);
    let marked = brain.set_standing(&id, None, None, true).unwrap();
    assert_eq!(marked.project.name, "repo");
    let found = recall(&mut brain, repo.to_str().unwrap(), "pnpm").await;
    assert!(format!("{found:?}").contains("pnpm"), "{found:?}");
}

fn texts(report: &agent_brain::brain::Compaction) -> Vec<(&str, &str)> {
    report
        .duplicates
        .iter()
        .map(|pair| (pair.retired_text.as_str(), pair.kept_text.as_str()))
        .collect()
}

#[tokio::test]
async fn compaction_retires_restatements_only_when_applied() {
    let dir = TempDir::new("compact");
    let project = dir.0.to_string_lossy().to_string();
    let other = "other";
    let (rule, kept) = {
        let mut brain = open(&dir.0, Vec::new());
        let rule = note(&mut brain, "s1", &project, "Run just check before a PR.").await;
        brain
            .set_standing(&rule, Some(&project), None, true)
            .unwrap();
        note(&mut brain, "s2", &project, "run `just check` before a PR").await;
        let kept = note(&mut brain, "s3", &project, "The dev server uses port 4319.").await;
        note(&mut brain, "s4", &project, "the dev server uses port 4319").await;
        note(&mut brain, "s5", other, "The dev server uses port 4319.").await;
        brain.close().unwrap();
        (rule, kept)
    };

    let dry = agent_brain::brain::compact(&dir.0, None, false).unwrap();
    assert_eq!(dry.duplicates.len(), 2, "{:?}", texts(&dry));
    assert!(dry.backup.is_none());

    let applied = agent_brain::brain::compact(&dir.0, None, true).unwrap();
    assert_eq!(texts(&applied), texts(&dry));
    assert!(applied.backup.unwrap().is_file());
    assert!(applied.duplicates.iter().any(|pair| pair.kept == rule));
    assert!(applied.duplicates.iter().any(|pair| pair.kept == kept));

    let again = agent_brain::brain::compact(&dir.0, None, false).unwrap();
    assert!(again.duplicates.is_empty(), "{:?}", texts(&again));
}

#[tokio::test]
async fn compaction_compares_stored_vectors() {
    let dir = TempDir::new("compact-vectors");
    let project = dir.0.to_string_lossy().to_string();
    let embedder: Arc<dyn Embedder> = Arc::new(SameEmbedder);
    {
        let mut brain = open_with_embedder(&dir.0, Vec::new(), embedder.clone());
        note(
            &mut brain,
            "s1",
            &project,
            "Deploys go through just deploy.",
        )
        .await;
        note(
            &mut brain,
            "s2",
            &project,
            "Shipping is done with the deploy recipe.",
        )
        .await;
        brain.close().unwrap();
    }
    let report = agent_brain::brain::compact(&dir.0, Some(embedder), false).unwrap();
    assert_eq!(report.duplicates.len(), 1, "{:?}", texts(&report));
}

#[tokio::test]
async fn an_entry_can_be_rehomed_and_only_unlearned_sessions_removed() {
    let dir = TempDir::new("rehome");
    let project = dir.0.to_string_lossy().to_string();
    let mut brain = open(&dir.0, Vec::new());
    let id = note(&mut brain, "s1", "here", "Use just balance.").await;
    note(&mut brain, "s2", &project, "Anything.").await;
    brain.rehome(&id, &project).unwrap();
    assert!(
        recall(&mut brain, "here", "just balance")
            .await
            .pointers
            .is_empty()
    );
    assert!(brain.rehome(&id, "nowhere").is_err());

    assert!(brain.remove_session("s1").is_err());
    assert!(brain.remove_session("never-was").is_err());
    brain
        .start_session(agent_brain::brain::StartSession {
            id: Some("smoke".into()),
            project: Some(project.clone()),
            ..Default::default()
        })
        .unwrap();
    brain.remove_session("smoke").unwrap();
    assert!(brain.remove_session("smoke").is_err());
}

fn linked(brain: &mut Brain) -> Vec<String> {
    brain
        .project_links()
        .unwrap()
        .iter()
        .map(|link| format!("{} {} {}", link.from.id, link.relation.as_str(), link.to.id))
        .collect()
}

#[tokio::test]
async fn two_projects_have_one_relation_and_a_merge_keeps_it() {
    let dir = TempDir::new("links");
    let mut brain = open(dir.path(), vec![]);
    for project in ["v1", "v2", "lib", "moved"] {
        note(&mut brain, project, project, &format!("About {project}.")).await;
    }
    assert!(brain.link_projects("v2", Relation::Succeeds, "v2").is_err());
    assert!(
        brain
            .link_projects("v2", Relation::Succeeds, "nowhere")
            .is_err()
    );
    assert!(brain.unlink_projects("v2", "v1").is_err());

    brain.link_projects("v1", Relation::Related, "v2").unwrap();
    brain.link_projects("v2", Relation::Succeeds, "v1").unwrap();
    brain.link_projects("lib", Relation::PartOf, "v2").unwrap();
    assert_eq!(linked(&mut brain), ["lib part_of v2", "v2 succeeds v1"]);
    let graph = brain.graph(50, "knowledge", None).unwrap();
    assert!(
        graph
            .edges
            .iter()
            .any(|edge| edge.r#type == "SUCCEEDS" && edge.source == "v2" && edge.target == "v1"),
        "{graph:?}"
    );

    // Links in both directions follow the project.
    brain.merge_projects("v2", "moved").unwrap();
    assert_eq!(
        linked(&mut brain),
        ["lib part_of moved", "moved succeeds v1"]
    );
    // The target's own link stands, and one between the two merged projects goes.
    brain.link_projects("lib", Relation::Related, "v1").unwrap();
    brain.merge_projects("moved", "v1").unwrap();
    assert_eq!(linked(&mut brain), ["lib related v1"]);

    brain.unlink_projects("v1", "lib").unwrap();
    assert!(linked(&mut brain).is_empty());
}

#[tokio::test]
async fn recall_draws_on_linked_projects_and_says_so() {
    let dir = TempDir::new("linked-recall");
    let mut brain = open(dir.path(), vec![]);
    let query = "which port does the hub listen on";
    note(
        &mut brain,
        "s1",
        "v1",
        "In v1 the hub listens on port 4000.",
    )
    .await;
    note(&mut brain, "s2", "v2", "The hub listens on port 5000.").await;
    note(&mut brain, "s3", "other", "The hub listens on port 6000.").await;

    let before = recall(&mut brain, "v2", query).await;
    assert!(!before.block.contains("4000"), "{}", before.block);

    brain.link_projects("v2", Relation::Succeeds, "v1").unwrap();
    let after = recall(&mut brain, "v2", query).await;
    let facts: Vec<&str> = after
        .pointers
        .iter()
        .filter(|pointer| pointer.kind == "fact")
        .map(|pointer| pointer.text.as_str())
        .collect();
    assert_eq!(
        facts,
        [
            "The hub listens on port 5000.",
            "In v1 the hub listens on port 4000."
        ],
        "the project's own answer comes first"
    );
    assert!(
        after.block.contains(
            "- fact [predecessor v1, may be outdated]: In v1 the hub listens on port 4000."
        ),
        "{}",
        after.block
    );
    // The same claim with another number is the old one: only the project's own is shown.
    note(&mut brain, "s4", "v1", "Retries stop after 3 tries.").await;
    note(&mut brain, "s5", "v2", "Retries stop after 8 tries.").await;
    let retries = recall(&mut brain, "v2", "retries stop after 3 tries").await;
    assert!(retries.block.contains("after 8"), "{}", retries.block);
    assert!(!retries.block.contains("after 3"), "{}", retries.block);
    // Its log stays behind, and so does a project nobody linked.
    assert!(
        after
            .pointers
            .iter()
            .all(|pointer| pointer.kind != "transcript" || !pointer.text.contains("4000")),
        "{:?}",
        after.pointers
    );
    assert!(!after.block.contains("6000"), "{}", after.block);

    let older = recall(&mut brain, "v1", query).await;
    assert!(!older.block.contains("5000"), "{}", older.block);
    brain.link_projects("v2", Relation::PartOf, "v1").unwrap();
    let whole = recall(&mut brain, "v1", query).await;
    assert!(whole.block.contains("[component v2]"), "{}", whole.block);
}

#[tokio::test]
async fn a_general_session_keeps_what_it_learned_about_a_repository() {
    let dir = TempDir::new("general");
    let mut brain = open(
        dir.path(),
        vec![json!({
            "reusable": true,
            "facts": [{"text": "planner serves on port 7000", "repository": "planner"}]
        })],
    );
    note(&mut brain, "s0", "general", "Start.").await;
    reflect(&mut brain, "s0").await;
    let graph = format!("{:?}", brain.graph(50, "all", Some("general")).unwrap());
    assert!(graph.contains("port 7000"), "{graph}");
}

/// Answers with a fixed reply and keeps the prompt it was given.
struct Recorder {
    reply: Value,
    prompt: std::sync::Mutex<String>,
}

#[async_trait]
impl agent_brain::llm::Llm for Recorder {
    fn id(&self) -> &str {
        "recorder"
    }
    async fn json(&self, _: &str, user: &str) -> Result<Value, agent_brain::llm::LlmError> {
        *self.prompt.lock().unwrap() = user.into();
        Ok(self.reply.clone())
    }
    async fn text(&self, _: &str, _: &str) -> Result<String, agent_brain::llm::LlmError> {
        Ok(String::new())
    }
    fn usage(&self) -> agent_brain::llm::Usage {
        Default::default()
    }
}

#[tokio::test]
async fn reflection_can_retire_what_it_was_shown_from_an_earlier_session() {
    let dir = TempDir::new("outdated");
    let llm = Arc::new(Recorder {
        reply: json!({ "reusable": false, "retires": ["K1", "K2", "K9"] }),
        prompt: Default::default(),
    });
    let mut brain = Brain::open(BrainOptions::new(dir.path()).llm(llm.clone())).unwrap();
    let old = "is_low_signal skips recall for every BOILERPLATE word.";
    let rule = "Keep is_low_signal and BOILERPLATE in src/text.rs.";
    let old_id = note(&mut brain, "s0", "alpha", old).await;
    let rule_id = note(&mut brain, "s0", "alpha", rule).await;
    let other_id = note(&mut brain, "s0", "beta", old).await;
    let apart_id = note(&mut brain, "s0", "alpha", "Deploys need the VPN.").await;
    brain.set_standing(&rule_id, None, None, true).unwrap();
    let log = EventRow {
        kind: "user".into(),
        text: "is_low_signal no longer reads BOILERPLATE; recall runs for those".into(),
        ..Default::default()
    };
    brain
        .start_session(agent_brain::brain::StartSession {
            id: Some("s1".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain.append_events("s1", &[log]).unwrap();
    reflect(&mut brain, "s1").await;

    let prompt = llm.prompt.lock().unwrap().clone();
    let shown = prompt.split("EXISTING KNOWLEDGE\n").nth(1).unwrap();
    let shown = shown.split("\nTRANSCRIPT").next().unwrap().trim();
    assert_eq!(shown, format!("- K1: {old}"), "{prompt}");
    for (id, open) in [
        (old_id, false),
        (rule_id, true),
        (other_id, true),
        (apart_id, true),
    ] {
        let query = "MATCH (f:Fact {id: $id}) RETURN f.closedAt IS NULL AS open";
        let row = brain.store.one(query, &json!({ "id": id })).unwrap();
        assert_eq!(row.unwrap()["open"], open, "{id}");
    }
}

#[tokio::test]
async fn an_automatic_recall_leaves_the_log_out_and_an_asked_one_does_not() {
    let dir = TempDir::new("no-log");
    let mut brain = open(dir.path(), vec![]);
    let log = EventRow {
        kind: "user".into(),
        text: "the sprocket calibration needs a torque wrench".into(),
        ..Default::default()
    };
    note(&mut brain, "s0", "alpha", "Start.").await;
    brain
        .append_events("s0", &[EventRow { seq: 5, ..log }])
        .unwrap();
    let query = "sprocket calibration torque";
    let asked = recall(&mut brain, "alpha", query).await;
    assert!(asked.block.contains("- log:"), "{asked:?}");
    let response = process(&mut brain, prompt("s1", "alpha", query))
        .await
        .unwrap();
    let block = response.recall.unwrap_or_default();
    assert!(!block.contains("- log:"), "{block}");
}

#[tokio::test]
async fn a_late_reflection_does_not_overrule_what_was_learned_since() {
    let dir = TempDir::new("late");
    let llm = Arc::new(Recorder {
        reply: json!({
            "reusable": true,
            "retires": ["K1"],
            "facts": [{ "text": "The dev server uses port 7000.", "slot": "dev/port" }]
        }),
        prompt: Default::default(),
    });
    let mut brain = Brain::open(BrainOptions::new(dir.path()).llm(llm.clone())).unwrap();
    let newer = "The dev server uses port 8000.";
    let id = slotted(&mut brain, "s1", "alpha", newer, Some("dev/port")).await;
    let old = EventRow {
        kind: "user".into(),
        text: "the dev server uses port 7000".into(),
        at: Some("2026-01-01T00:00:00.000Z".into()),
        ..Default::default()
    };
    brain
        .start_session(agent_brain::brain::StartSession {
            id: Some("s0".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain.append_events("s0", &[old]).unwrap();
    reflect(&mut brain, "s0").await;

    let prompt = llm.prompt.lock().unwrap().clone();
    assert!(!prompt.contains("EXISTING KNOWLEDGE"), "{prompt}");
    let query = "MATCH (f:Fact {id: $id}) RETURN f.closedAt IS NULL AS open";
    let row = brain.store.one(query, &json!({ "id": id })).unwrap();
    assert_eq!(row.unwrap()["open"], true, "the newer value stands");
}
