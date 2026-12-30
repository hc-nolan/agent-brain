//! Automatic capture and recall for agent hooks.
//!
//! A hook is a thin JSON request: ensure a session, inject recall before a
//! prompt, append transcript events, or enqueue reflection at a turn/session
//! boundary. If no daemon is reachable, the CLI processes locally or spools the
//! request to disk; the daemon drains the spool on its next tick.

use crate::brain::{
    Brain, BrainError, EndSession, Recall, RecallInput, RecallMode, Result, StartSession,
};
use crate::text::is_low_signal;
use crate::transcripts::EventRow;
use crate::util::now_iso;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookEvent {
    #[serde(default)]
    pub seq: Option<i64>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub at: Option<String>,
    #[serde(default)]
    pub turn: Option<i64>,
    #[serde(default)]
    pub side: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default, rename = "ref")]
    pub r#ref: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookRequest {
    #[serde(default)]
    pub agent: Option<String>,
    /// session/start, prompt/user, event/events/capture, stop/turn_end/encode,
    /// end/session_end. Empty is inferred from the payload.
    #[serde(default)]
    pub event: String,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub turn: Option<i64>,
    #[serde(default)]
    pub side: Option<String>,
    #[serde(default)]
    pub at: Option<String>,
    #[serde(default)]
    pub events: Vec<HookEvent>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub turns: Option<i64>,
    #[serde(default)]
    pub max_chars: Option<usize>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub mode: Option<RecallMode>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookResponse {
    pub session: String,
    pub event: String,
    /// The project's standing rules, when this session does not have them yet: at
    /// session start, or with a prompt if the start was missed or a rule was added.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rules: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recall: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approx_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<i64>,
    #[serde(default)]
    pub captured: usize,
    #[serde(default)]
    pub queued: bool,
}

pub async fn process(brain: &mut Brain, request: HookRequest) -> Result<HookResponse> {
    process_request(brain, request, true).await
}

/// `live`: an agent is waiting for the answer. Nobody reads the answer to a spooled
/// request, so it must not count as having delivered the rules.
async fn process_request(
    brain: &mut Brain,
    request: HookRequest,
    live: bool,
) -> Result<HookResponse> {
    let event = normalized_event(&request);
    let agent = request
        .agent
        .clone()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "agent".to_string());
    let requested_id = request
        .session
        .clone()
        .filter(|value| !value.trim().is_empty());
    // A session already in SQLite needs no project walk or Relate write: an
    // `events` hook fires per tool call, so re-ensuring it there is wasted work.
    let known = match requested_id.as_deref() {
        Some(id) => brain.transcripts.session(id)?.is_some_and(|row| {
            let has_project = row
                .project
                .as_deref()
                .is_some_and(|value| !value.is_empty());
            let filled = row.agent.is_some()
                && (request.cwd.is_none() || row.cwd.is_some())
                && (request.branch.is_none() || row.branch.is_some());
            has_project && filled
        }),
        None => false,
    };
    let session = if known {
        let id = requested_id.unwrap();
        if request.project.is_none() {
            brain.settle_project(&id)?;
        }
        id
    } else {
        brain.start_session(StartSession {
            id: requested_id,
            agent: Some(agent),
            project: request.project.clone(),
            cwd: request.cwd.clone(),
            branch: request.branch.clone(),
            at: request.at.clone(),
        })?
    };
    let default_side = request.side.clone();
    let mut response = HookResponse {
        session: session.clone(),
        event: event.clone(),
        ..Default::default()
    };

    match event.as_str() {
        "session" | "start" => {
            // A start, resume, clear or compaction: whatever was injected may be gone.
            if live {
                response.rules = inject_rules(brain, &session, true)?;
            }
        }
        "prompt" | "user" => {
            let prompt = request
                .prompt
                .clone()
                .or_else(|| request.text.clone())
                .unwrap_or_default();
            if !prompt.trim().is_empty() {
                if live {
                    response.rules = inject_rules(brain, &session, false)?;
                }
                let injected = brain.transcripts.injected_rules(&session)?;
                // Log lines share words with almost any prompt and rarely its subject,
                // so what is injected unasked is knowledge only. Without an embedder
                // the log is all that a sentence can be searched in.
                let mode = request
                    .mode
                    .or_else(|| brain.embedder.is_some().then_some(RecallMode::Graph));
                let recall = if is_low_signal(&prompt) {
                    Recall::default()
                } else {
                    brain
                        .recall_excluding(
                            RecallInput {
                                query: Some(prompt.clone()),
                                entities: request.entities.clone(),
                                session: None,
                                project: request.project.clone(),
                                cwd: request.cwd.clone(),
                                limit: request.limit.or(Some(6)),
                                mode,
                            },
                            &injected,
                        )
                        .await?
                };
                response.recall = Some(recall.block);
                response.approx_tokens = Some(recall.approx_tokens);
                let turn = request.turn.or_else(|| next_turn(brain, &session).ok());
                response.turn = turn;
                let seq = brain.next_seq(&session)?;
                let event = EventRow {
                    seq,
                    kind: request.kind.clone().unwrap_or_else(|| "user".to_string()),
                    text: prompt,
                    at: request.at.clone().or_else(|| Some(now_iso())),
                    turn,
                    side: request.side.clone(),
                    role: Some(request.role.clone().unwrap_or_else(|| "user".to_string())),
                    r#ref: None,
                };
                response.captured += brain.append_events(&session, &[event])?;
            }
        }
        "event" | "events" | "capture" => {
            let mut events = request.events.clone();
            if events.is_empty()
                && let Some(text) = request.text.clone()
            {
                events.push(HookEvent {
                    kind: request.kind.clone(),
                    text,
                    at: request.at.clone(),
                    turn: request.turn,
                    side: request.side.clone(),
                    role: request.role.clone(),
                    ..Default::default()
                });
            }
            response.captured += append_events(brain, &session, &events, default_side.as_deref())?;
        }
        "stop" | "turn_end" | "encode" | "end" | "session_end" => {
            response.captured +=
                append_events(brain, &session, &request.events, default_side.as_deref())?;
            let always_end = event == "end" || event == "session_end";
            if always_end || request.summary.is_some() || request.turns.is_some() {
                brain.end_session(
                    &session,
                    EndSession {
                        summary: request.summary.clone(),
                        turns: request.turns,
                        at: request.at.clone(),
                    },
                )?;
            }
            // A `stop` fires at the end of every turn; reflecting there would
            // re-extract the whole session each time. Coalesce to the session end,
            // with `encode` as the explicit mid-session escape hatch. Disposable
            // subagent runs stay in the transcript but never queue reflection.
            if (always_end || event == "encode") && default_side.as_deref() != Some("subagent") {
                response.queued = brain.enqueue_encode(&session)?;
            }
        }
        other => {
            return Err(BrainError::Message(format!(
                "unknown hook event {other} (use session, prompt, events, stop or end)"
            )));
        }
    }
    Ok(response)
}

/// The rules block to inject, recorded so that recall does not repeat it. Unless
/// `restart`, only when the session lacks one of the rules.
fn inject_rules(brain: &mut Brain, session: &str, restart: bool) -> Result<Option<String>> {
    // The session's own project: an agent that changes directory keeps its rules.
    let project = brain
        .transcripts
        .session(session)?
        .and_then(|row| row.project);
    let standing = brain.standing(project.as_deref(), None)?;
    let shown = standing.shown();
    if !restart {
        let injected = brain.transcripts.injected_rules(session)?;
        if shown.iter().all(|id| injected.contains(id)) {
            return Ok(None);
        }
    }
    brain.transcripts.set_injected_rules(session, &shown)?;
    Ok(Some(standing.block).filter(|block| !block.is_empty()))
}

fn normalized_event(request: &HookRequest) -> String {
    let raw = request.event.trim().to_ascii_lowercase();
    if !raw.is_empty() {
        return raw;
    }
    if request.prompt.is_some() {
        "prompt".to_string()
    } else if !request.events.is_empty() || request.text.is_some() {
        "events".to_string()
    } else if request.summary.is_some() || request.turns.is_some() {
        "end".to_string()
    } else {
        "session".to_string()
    }
}

fn next_turn(brain: &mut Brain, session: &str) -> Result<i64> {
    Ok(brain
        .transcripts
        .max_turn(session)?
        .map(|turn| turn + 1)
        .unwrap_or(1))
}

fn append_events(
    brain: &mut Brain,
    session: &str,
    events: &[HookEvent],
    default_side: Option<&str>,
) -> Result<usize> {
    if events.is_empty() {
        return Ok(0);
    }
    let mut next = brain.next_seq(session)?;
    let default_turn = brain.transcripts.max_turn(session)?;
    let mut rows = Vec::with_capacity(events.len());
    for event in events {
        let seq = match event.seq {
            Some(seq) => {
                if seq >= next {
                    next = seq + 1;
                }
                seq
            }
            None => {
                let seq = next;
                next += 1;
                seq
            }
        };
        rows.push(EventRow {
            seq,
            kind: event
                .kind
                .clone()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "event".to_string()),
            text: event.text.clone(),
            at: event.at.clone().or_else(|| Some(now_iso())),
            turn: event.turn.or(default_turn),
            side: event
                .side
                .clone()
                .filter(|value| !value.is_empty())
                .or_else(|| default_side.map(String::from)),
            role: event.role.clone().filter(|value| !value.is_empty()),
            r#ref: event.r#ref.clone(),
        });
    }
    brain.append_events(session, &rows)
}

pub fn spool_path(root: &Path) -> PathBuf {
    root.join("hook-spool.jsonl")
}

/// Append a request that could not be processed to the local spool.
pub fn spool_request(root: &Path, request: &HookRequest) -> std::io::Result<()> {
    fs::create_dir_all(root)?;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(spool_path(root))?;
    let mut line = serde_json::to_string(request).map_err(std::io::Error::other)?;
    line.push('\n');
    // One write keeps concurrent failed hooks from interleaving JSON lines.
    file.write_all(line.as_bytes())?;
    file.flush()?;
    Ok(())
}

/// Drain spooled hook requests. Lines that still fail stay queued for the next
/// tick so a crashed model or busy store never loses them.
pub async fn drain_spool(brain: &mut Brain, root: &Path) -> usize {
    let path = spool_path(root);
    let Ok(content) = fs::read_to_string(&path) else {
        return 0;
    };
    let mut remaining = Vec::new();
    let mut processed = 0usize;
    for line in content.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parsed: std::result::Result<HookRequest, _> = serde_json::from_str(line);
        match parsed {
            Ok(request) => match process_request(brain, request, false).await {
                Ok(_) => processed += 1,
                Err(_) => remaining.push(line.to_string()),
            },
            Err(_) => remaining.push(line.to_string()),
        }
    }
    if remaining.is_empty() {
        let _ = fs::remove_file(&path);
    } else {
        let tmp = path.with_extension("tmp");
        if fs::write(&tmp, remaining.join("\n") + "\n").is_ok() {
            let _ = crate::util::replace_file(&tmp, &path);
        }
    }
    processed
}

/// Parse a hook envelope from stdin.
pub fn parse_request(input: &str) -> std::result::Result<HookRequest, serde_json::Error> {
    if input.trim().is_empty() {
        return Ok(HookRequest::default());
    }
    let value: Value = serde_json::from_str(input)?;
    serde_json::from_value(value)
}
