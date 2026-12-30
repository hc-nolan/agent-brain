mod common;
use agent_brain::brain::{Brain, BrainOptions, NoteInput, StartSession};
use agent_brain::hook::{
    HookEvent, HookRequest, HookResponse, drain_spool, parse_request, process, spool_path,
    spool_request,
};
use agent_brain::transcripts::{EventRow, SearchOptions};
use common::TempDir;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn open(root: &Path) -> Brain {
    Brain::open(BrainOptions::new(root)).unwrap()
}

async fn boundary(brain: &mut Brain, event: &str, session: &str) -> HookResponse {
    process(
        brain,
        HookRequest {
            event: event.into(),
            session: Some(session.into()),
            ..Default::default()
        },
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn a_prompt_hook_recalls_past_knowledge_then_captures_the_prompt() {
    let dir = TempDir::new("prompt");
    let mut brain = open(dir.path());
    let old = brain
        .start_session(StartSession {
            id: Some("old-1".into()),
            agent: Some("pi".into()),
            project: Some("alpha".into()),
            ..Default::default()
        })
        .unwrap();
    brain
        .note(NoteInput {
            session_id: old,
            text: "The alpha deploy uses just deploy-alpha before merging.".into(),
            project: Some("alpha".into()),
            entities: vec!["project/alpha".into()],
            ..Default::default()
        })
        .await
        .unwrap();

    let response = process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "prompt".into(),
            session: Some("new-2".into()),
            project: Some("alpha".into()),
            prompt: Some("How should I deploy the alpha service?".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(response.session, "new-2");
    assert!(
        response
            .recall
            .as_deref()
            .unwrap_or("")
            .contains("uses just"),
        "recall: {:?}",
        response.recall
    );
    assert_eq!(response.captured, 1);
    let rows = brain.transcripts.read("new-2", 0, 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].kind, "user");
    assert_eq!(rows[0].role.as_deref(), Some("user"));
    assert_eq!(rows[0].text, "How should I deploy the alpha service?");

    let project = brain.transcripts.session("new-2").unwrap().unwrap();
    assert_eq!(project.project.as_deref(), Some("alpha"));
    assert_eq!(project.agent.as_deref(), Some("pi"));
}

#[tokio::test]
async fn events_are_captured_and_boundaries_queue_encoding() {
    let dir = TempDir::new("events");
    let mut brain = open(dir.path());
    let first = process(
        &mut brain,
        HookRequest {
            agent: Some("claude".into()),
            event: "events".into(),
            session: Some("claude-1".into()),
            project: Some("homelab".into()),
            events: vec![
                HookEvent {
                    kind: Some("user".into()),
                    role: Some("user".into()),
                    text: "run just test".into(),
                    turn: Some(1),
                    ..Default::default()
                },
                HookEvent {
                    kind: Some("tool".into()),
                    role: Some("tool".into()),
                    text: "just test: 14 passed".into(),
                    turn: Some(1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(first.captured, 2);
    let stop = process(
        &mut brain,
        HookRequest {
            agent: Some("claude".into()),
            event: "stop".into(),
            session: Some("claude-1".into()),
            turns: Some(1),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(
        !stop.queued,
        "a turn-end stop must not reflect the whole session every turn"
    );
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 0);
    let encode = process(
        &mut brain,
        HookRequest {
            agent: Some("claude".into()),
            event: "encode".into(),
            session: Some("claude-1".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(
        encode.queued,
        "encode is the explicit mid-session reflection escape hatch"
    );
    let requested = brain
        .transcripts
        .encode_requested_at("claude-1")
        .unwrap()
        .unwrap();
    brain
        .transcripts
        .complete_encode("claude-1", &requested)
        .unwrap();

    // Session end is what queues reflection, and only when new primary events exist.
    let end = process(
        &mut brain,
        HookRequest {
            event: "end".into(),
            session: Some("claude-1".into()),
            summary: Some("ran the suite".into()),
            turns: Some(1),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(end.queued);
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 1);
    let jobs = brain.transcripts.encode_jobs(5).unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].session_id, "claude-1");
    let session = brain.transcripts.session("claude-1").unwrap().unwrap();
    assert_eq!(session.summary.as_deref(), Some("ran the suite"));
    assert!(session.ended_at.is_some());
}

#[tokio::test]
async fn reflection_watermark_makes_stop_and_end_idempotent() {
    let dir = TempDir::new("watermark");
    let mut brain = open(dir.path());
    process(
        &mut brain,
        HookRequest {
            event: "events".into(),
            session: Some("w-1".into()),
            events: vec![HookEvent {
                kind: Some("user".into()),
                text: "fix the digest".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(!boundary(&mut brain, "stop", "w-1").await.queued);
    let first = boundary(&mut brain, "end", "w-1").await;
    assert!(
        first.queued,
        "the first end queues because primary events exist"
    );
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 1);

    // Simulate a finished reflection at the current primary watermark.
    let through = brain.transcripts.max_primary_seq("w-1").unwrap().unwrap();
    brain
        .transcripts
        .set_last_reflected_seq("w-1", through)
        .unwrap();
    let requested = brain
        .transcripts
        .encode_requested_at("w-1")
        .unwrap()
        .unwrap();
    brain
        .transcripts
        .complete_encode("w-1", &requested)
        .unwrap();

    assert!(
        !boundary(&mut brain, "end", "w-1").await.queued,
        "a shutdown after the last reflection has nothing new to extract"
    );
    assert!(!boundary(&mut brain, "stop", "w-1").await.queued);
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 0);

    // New primary events after the watermark queue the next reflection.
    process(
        &mut brain,
        HookRequest {
            event: "events".into(),
            session: Some("w-1".into()),
            events: vec![HookEvent {
                kind: Some("assistant".into()),
                text: "updated src/brain/digest.rs".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(boundary(&mut brain, "end", "w-1").await.queued);
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 1);
}

#[tokio::test]
async fn spooled_requests_survive_and_drain_later() {
    let dir = TempDir::new("spool");
    let request = HookRequest {
        agent: Some("opencode".into()),
        event: "events".into(),
        session: Some("oc-1".into()),
        project: Some("agent-brain".into()),
        events: vec![HookEvent {
            kind: Some("assistant".into()),
            text: "captured while daemon was down".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    spool_request(dir.path(), &request).unwrap();
    assert!(spool_path(dir.path()).exists());

    let mut brain = open(dir.path());
    let drained = drain_spool(&mut brain, dir.path()).await;
    assert_eq!(drained, 1);
    assert!(!spool_path(dir.path()).exists());
    let rows = brain.transcripts.read("oc-1", 0, 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].text, "captured while daemon was down");

    let parsed = parse_request(r#"{"event":"session","agent":"pi","session":"s"}"#).unwrap();
    assert_eq!(parsed.event, "session");
    assert_eq!(parsed.session.as_deref(), Some("s"));
}

#[test]
fn the_cli_hook_entrypoint_processes_locally_when_no_daemon_is_up() {
    let dir = TempDir::new("cli");
    let mut child = Command::new(env!("CARGO_BIN_EXE_agent-brain"))
        .arg("hook")
        .env("AGENT_BRAIN_ROOT", dir.path())
        // Keep a real ~/.config/agent-brain/env on a dev machine out of the test.
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        // Force find_daemon to fail fast even when a dev daemon runs on 4319.
        .env("AGENT_BRAIN_URL", "http://127.0.0.1:9")
        .env_remove("AGENT_BRAIN_EMBED")
        .env_remove("AGENT_BRAIN_LLM_URL")
        .env_remove("AGENT_BRAIN_LLM_MODEL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            serde_json::json!({
                "agent": "pi",
                "event": "prompt",
                "session": "cli-1",
                "project": "demo",
                "prompt": "first prompt"
            })
        )
        .unwrap();
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["session"], "cli-1");
    assert_eq!(response["event"], "prompt");
    assert_eq!(response["captured"], 1);

    let brain = open(dir.path());
    let rows: Vec<EventRow> = brain.transcripts.read("cli-1", 0, 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].text, "first prompt");
}

#[tokio::test]
async fn prompt_hook_returns_the_turn_and_events_default_to_it() {
    let dir = TempDir::new("turns");
    let mut brain = open(dir.path());
    let first = process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "prompt".into(),
            session: Some("turn-1".into()),
            prompt: Some("first question".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(first.turn, Some(1));

    // Events from adapters that do not track turns (Claude, OpenCode) inherit the
    // session's current turn instead of landing with turn = NULL.
    process(
        &mut brain,
        HookRequest {
            agent: Some("claude".into()),
            event: "events".into(),
            session: Some("turn-1".into()),
            events: vec![HookEvent {
                kind: Some("tool".into()),
                role: Some("tool".into()),
                text: "bash ls (ok): README.md".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let rows = brain.transcripts.read("turn-1", 0, 10).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].turn, Some(1));

    let second = process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "prompt".into(),
            session: Some("turn-1".into()),
            prompt: Some("second question".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(second.turn, Some(2));
}

#[tokio::test]
async fn subagent_events_are_tagged_and_never_queue_reflection() {
    let dir = TempDir::new("subagent");
    let mut brain = open(dir.path());
    process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "events".into(),
            session: Some("sub-1".into()),
            side: Some("subagent".into()),
            events: vec![HookEvent {
                kind: Some("assistant".into()),
                role: Some("assistant".into()),
                text: "reviewed the diff".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let ended = process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "end".into(),
            session: Some("sub-1".into()),
            side: Some("subagent".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(!ended.queued);
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 0);
    let rows = brain.transcripts.read("sub-1", 0, 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].side.as_deref(), Some("subagent"));
    // `/v1/end`, which offline replay uses, enqueues without knowing the side.
    assert!(!brain.enqueue_encode("sub-1").unwrap());
    assert_eq!(brain.transcripts.pending_encode().unwrap(), 0);

    // A main session that also holds subagent events is still reflected.
    process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "events".into(),
            session: Some("sub-1".into()),
            events: vec![HookEvent {
                kind: Some("user".into()),
                role: Some("user".into()),
                text: "apply the review".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(brain.enqueue_encode("sub-1").unwrap());
}

#[tokio::test]
async fn multiline_event_text_indexes_words_cleanly_in_fts5() {
    let dir = TempDir::new("fts-multiline");
    let mut brain = open(dir.path());
    process(
        &mut brain,
        HookRequest {
            agent: Some("pi".into()),
            event: "events".into(),
            session: Some("fts-1".into()),
            events: vec![HookEvent {
                kind: Some("tool".into()),
                role: Some("tool".into()),
                text: "read README.md (ok): line one\nREADME\nlast line".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let hits = brain
        .transcripts
        .search("README", &SearchOptions::default())
        .unwrap();
    assert_eq!(
        hits.len(),
        1,
        "plain multiline text must match the word on its own line"
    );
    let glued = brain
        .transcripts
        .search("nREADME", &SearchOptions::default())
        .unwrap();
    assert!(
        glued.is_empty(),
        "no JSON-escaped newline should glue `n` onto the word"
    );
}

fn dated(seq: i64, at: &str, side: Option<&str>) -> EventRow {
    EventRow {
        seq,
        kind: "user".into(),
        text: "change the layout".into(),
        at: Some(at.into()),
        side: side.map(String::from),
        ..Default::default()
    }
}

#[test]
fn a_session_that_went_quiet_without_ending_is_queued_once() {
    let dir = TempDir::new("idle");
    let mut brain = open(dir.path());
    let (since, cutoff) = ("2026-01-01T00:00:00.000Z", "2026-01-10T12:00:00.000Z");
    let quiet = "2026-01-10T11:00:00.000Z";
    for (session, at, side) in [
        ("closed-window", quiet, None),
        ("still-busy", "2026-01-10T12:30:00.000Z", None),
        ("long-gone", "2025-12-01T00:00:00.000Z", None),
        ("subagent", quiet, Some("subagent")),
        ("ended", quiet, None),
        ("resumed", quiet, None),
    ] {
        brain.append_events(session, &[dated(0, at, side)]).unwrap();
    }
    for (session, at) in [
        ("ended", "2026-01-10T11:30:00.000Z"),
        ("resumed", "2026-01-10T10:00:00.000Z"),
    ] {
        let end = agent_brain::brain::EndSession {
            at: Some(at.into()),
            ..Default::default()
        };
        brain.end_session(session, end).unwrap();
    }

    assert_eq!(brain.enqueue_idle(cutoff, since, 8).unwrap(), 2);
    let mut queued: Vec<String> = brain
        .transcripts
        .encode_jobs(9)
        .unwrap()
        .into_iter()
        .map(|job| job.session_id)
        .collect();
    queued.sort();
    assert_eq!(queued, ["closed-window", "resumed"]);
    assert_eq!(
        brain.enqueue_idle(cutoff, since, 8).unwrap(),
        0,
        "a queued or failed job is not queued again"
    );

    let job = brain.transcripts.encode_requested_at("closed-window");
    let requested = job.unwrap().unwrap();
    brain
        .transcripts
        .complete_encode("closed-window", &requested)
        .unwrap();
    brain
        .transcripts
        .set_last_reflected_seq("closed-window", 0)
        .unwrap();
    assert_eq!(brain.enqueue_idle(cutoff, since, 8).unwrap(), 0);
    let later = dated(1, "2026-01-10T11:10:00.000Z", None);
    brain.append_events("closed-window", &[later]).unwrap();
    assert_eq!(
        brain.enqueue_idle(cutoff, since, 8).unwrap(),
        1,
        "new turns after a reflection count again"
    );
}

#[tokio::test]
async fn a_general_session_moves_once_its_directory_becomes_a_project() {
    let dir = TempDir::new("settle");
    // Nothing under the temp directory is ever a project, so this lives in target/.
    let project = Path::new(env!("CARGO_TARGET_TMPDIR")).join("settle-project");
    std::fs::create_dir_all(project.join(".git")).unwrap();
    let project = std::fs::canonicalize(&project).unwrap();
    let mut brain = open(dir.path());
    brain
        .start_session(StartSession {
            id: Some("s1".into()),
            agent: Some("claude".into()),
            project: Some("general".into()),
            cwd: Some(project.to_string_lossy().into()),
            ..Default::default()
        })
        .unwrap();
    for (text, owner) in [
        ("Layouts are stored as JSON.", None),
        ("Beta uses pnpm.", Some("beta")),
    ] {
        brain
            .note(NoteInput {
                session_id: "s1".into(),
                text: text.into(),
                project: owner.map(String::from),
                ..Default::default()
            })
            .await
            .unwrap();
    }
    boundary(&mut brain, "stop", "s1").await;

    let row = brain.transcripts.session("s1").unwrap().unwrap();
    let name = row.project_name.as_deref();
    assert_eq!(name, Some("settle-project"), "{row:?}");
    let id = row.project.unwrap();
    let facts = |brain: &mut Brain, project: &str| {
        let graph = brain.graph(50, "knowledge", Some(project)).unwrap();
        let facts = graph.nodes.into_iter().filter(|node| node.label == "Fact");
        facts.map(|node| node.text).collect::<Vec<_>>()
    };
    assert_eq!(facts(&mut brain, &id), ["Layouts are stored as JSON."]);
    assert_eq!(facts(&mut brain, "beta"), ["Beta uses pnpm."]);
    assert!(facts(&mut brain, "general").is_empty());
}
