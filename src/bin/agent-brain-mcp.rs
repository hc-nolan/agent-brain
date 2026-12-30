//! agent-brain as an MCP server, so any agent (Claude Code, pi, an editor) gets
//! the local workspace memory instead of a blank prompt. One process, one local
//! brain.
//!
//! Transport is stdio with newline-delimited JSON-RPC 2.0. Nothing but protocol
//! messages may go to stdout; diagnostics go to stderr.

use agent_brain::brain::{NoteInput, RecallInput, RecallMode, ReflectInput};
use agent_brain::client::{Api, ClientError, find_daemon};
use agent_brain::json;
use agent_brain::workspace::default_root;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::LazyLock;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const INSTRUCTIONS: &str = "Agent Brain is the local memory for this machine's projects and workflow.
- Recall before planning.
- A [MEMORY] line ends with a citation, (session#seq). When the line is truncated or you need the surrounding context, read it with agent_brain_read.
- Memories can be stale. When you have checked the code and a recalled claim is false or obsolete, retire it with agent_brain_retire (pass the citation or id, a reason, and the replacement if there is one).
- Record non-obvious project rules and pitfalls with agent_brain_note; use standing: true only for rules every session in the project must follow.";

/// Longest single event `agent_brain_read` returns, and most events in one call.
const MAX_EVENT_CHARS: usize = 4000;
const MAX_EVENTS: i64 = 100;

/// Where this process was started: the project a harness launched it for.
fn here() -> Option<String> {
    let dir = std::env::current_dir().ok()?;
    Some(dir.to_string_lossy().to_string())
}

struct Mcp {
    root: PathBuf,
    session: Option<String>,
    remote: Option<String>,
    api: Option<Api>,
}

impl Mcp {
    fn new() -> Self {
        let root = default_root();
        let session = agent_brain::util::env_text("AGENT_BRAIN_SESSION");
        Self {
            root,
            session,
            remote: None,
            api: None,
        }
    }

    async fn api(&mut self) -> Result<&mut Api, ClientError> {
        if self.api.is_none() {
            let api = match &self.remote {
                Some(base) => Api::http(base),
                None => Api::open_local(&self.root)?,
            };
            self.api = Some(api);
        }
        Ok(self.api.as_mut().unwrap())
    }

    async fn shutdown(&mut self) {
        if let Some(api) = &mut self.api {
            let _ = api.close().await;
        }
    }

    async fn handle(&mut self, message: Value) -> Option<Value> {
        let id = message.get("id").cloned();
        let method = message
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let params = message.get("params").cloned().unwrap_or_else(|| json!({}));

        match method.as_str() {
            "initialize" => {
                // A client may name the session; otherwise the tools fall back to
                // AGENT_BRAIN_SESSION.
                if let Some(session) = params.get("session").and_then(Value::as_str) {
                    self.session = Some(session.to_string());
                }
                Some(reply(
                    id,
                    json!({
                        "protocolVersion": "2025-06-18",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "agent-brain", "version": env!("CARGO_PKG_VERSION") },
                        "instructions": INSTRUCTIONS,
                    }),
                ))
            }
            "notifications/initialized" | "notifications/cancelled" => None,
            "ping" => Some(reply(id, json!({}))),
            "tools/list" => Some(reply(id, json!({ "tools": tools() }))),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match self.call(&name, &args).await {
                    Ok(content) => Some(reply(id, content)),
                    Err(error) => Some(fail(id, -32603, &error.to_string())),
                }
            }
            other => {
                if id.is_some() {
                    Some(fail(id, -32601, &format!("method not found: {other}")))
                } else {
                    None
                }
            }
        }
    }

    async fn call(&mut self, name: &str, args: &Value) -> Result<Value, ClientError> {
        match name {
            "agent_brain_recall" => {
                let target = json::string(args, "session").or_else(|| self.session.clone());
                let input = RecallInput {
                    query: json::string(args, "query"),
                    entities: json::strings(args, "entities").unwrap_or_default(),
                    session: target,
                    project: json::string(args, "project"),
                    cwd: json::string(args, "cwd"),
                    limit: json::u64(args, "limit").map(|value| value as usize),
                    mode: json::string(args, "mode")
                        .map(|value| value.parse::<RecallMode>())
                        .transpose()
                        .map_err(|error| ClientError::Http(format!("invalid mode: {error}")))?,
                };
                let recall = self.api().await?.recall(input).await?;
                let body = if recall.block.is_empty() {
                    "Nothing recalled for that. This is new ground.".to_string()
                } else {
                    recall.block
                };
                Ok(tool_text(body))
            }
            "agent_brain_note" => {
                let session = json::string(args, "session").or_else(|| self.session.clone());
                let project = json::string(args, "project");
                // With no session to take a project from, the note belongs where
                // this process runs rather than to no project.
                let cwd = json::string(args, "cwd").or_else(|| {
                    (session.is_none() && project.is_none())
                        .then(here)
                        .flatten()
                });
                let session = session.unwrap_or_else(|| "adhoc".to_string());
                let written = self
                    .api()
                    .await?
                    .note(NoteInput {
                        session_id: session,
                        text: json::string(args, "text").unwrap_or_default(),
                        entities: json::strings(args, "entities").unwrap_or_default(),
                        slot: json::string(args, "slot"),
                        kind: json::string(args, "kind"),
                        at: None,
                        agent: json::string(args, "agent"),
                        project,
                        cwd,
                        branch: json::string(args, "branch"),
                        steps: json::strings(args, "steps").unwrap_or_default(),
                        caveats: json::strings(args, "caveats").unwrap_or_default(),
                        standing: json::bool(args, "standing").unwrap_or(false),
                        embedding: None,
                    })
                    .await?;
                Ok(tool_text(serde_json::to_string(&written)?))
            }
            "agent_brain_read" => {
                let mut session = json::string(args, "session").unwrap_or_default();
                let mut seq = json::u64(args, "seq").or_else(|| json::u64(args, "around"));
                // A citation pasted whole: `<session>#<seq>`.
                if let Some((name, cited)) = session.rsplit_once('#')
                    && let Ok(cited) = cited.trim_end_matches(')').parse::<u64>()
                {
                    seq = seq.or(Some(cited));
                    session = name.trim_start_matches('(').to_string();
                }
                if session.is_empty() {
                    return Err(ClientError::Http("read needs a session".to_string()));
                }
                let window = json::u64(args, "window")
                    .unwrap_or(3)
                    .min(MAX_EVENTS as u64 / 2) as i64;
                let (from, to) = match seq {
                    Some(seq) => {
                        let seq = i64::try_from(seq).unwrap_or(i64::MAX);
                        (
                            seq.saturating_sub(window).max(0),
                            seq.saturating_add(window),
                        )
                    }
                    None => {
                        let from = json::u64(args, "from").ok_or_else(|| {
                            ClientError::Http("read needs seq, or from and to".to_string())
                        })?;
                        let from = i64::try_from(from).unwrap_or(i64::MAX);
                        let last = from.saturating_add(MAX_EVENTS - 1);
                        let to = json::u64(args, "to")
                            .map_or(last, |to| i64::try_from(to).unwrap_or(i64::MAX).min(last));
                        (from, to)
                    }
                };
                let events = self.api().await?.read(&session, from, to).await?;
                let text = if events.is_empty() {
                    "No events there.".to_string()
                } else {
                    events
                        .iter()
                        .map(|event| {
                            let mut body: String =
                                event.text.chars().take(MAX_EVENT_CHARS).collect();
                            if body.len() < event.text.len() {
                                body.push_str(" [truncated]");
                            }
                            format!("#{} [{}] {body}", event.seq, event.kind)
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                Ok(tool_text(text))
            }
            "agent_brain_retire" => {
                let id = json::string(args, "id")
                    .ok_or_else(|| ClientError::Http("retire needs an id".to_string()))?;
                let reason = json::string(args, "reason");
                let replacement = json::string(args, "replacement");
                let retired = self
                    .api()
                    .await?
                    .retire(&id, reason.as_deref(), replacement.as_deref())
                    .await?;
                Ok(tool_text(serde_json::to_string(&retired)?))
            }
            "agent_brain_standing" => {
                let action = json::string(args, "action").unwrap_or_else(|| "list".to_string());
                let project = json::string(args, "project");
                let cwd = json::string(args, "cwd");
                let standing = match action.as_str() {
                    "list" => {
                        // The daemon has its own directory, so say which one this is.
                        let cwd = cwd.or_else(here);
                        self.api()
                            .await?
                            .standing(project.as_deref(), cwd.as_deref())
                            .await?
                    }
                    "add" | "remove" => {
                        let id = json::string(args, "id").ok_or_else(|| {
                            ClientError::Http(format!("standing {action} needs an id"))
                        })?;
                        self.api()
                            .await?
                            .set_standing(&id, project.as_deref(), cwd.as_deref(), action == "add")
                            .await?
                    }
                    other => {
                        return Err(ClientError::Http(format!("unknown action {other}")));
                    }
                };
                Ok(tool_text(serde_json::to_string(&standing)?))
            }
            "agent_brain_reflect" => {
                let session = json::string(args, "session")
                    .or_else(|| self.session.clone())
                    .unwrap_or_else(|| "adhoc".to_string());
                let reflection = self
                    .api()
                    .await?
                    .reflect(ReflectInput {
                        session_id: session,
                        at: None,
                        max_chars: json::u64(args, "maxChars").map(|value| value as usize),
                    })
                    .await?;
                Ok(tool_text(serde_json::to_string(&reflection)?))
            }
            "agent_brain_search" => {
                let query = json::string(args, "query").unwrap_or_default();
                let limit = json::u64(args, "limit").map(|value| value as usize);
                let hits = self
                    .api()
                    .await?
                    .search(
                        &query,
                        limit,
                        json::string(args, "session"),
                        json::string(args, "project"),
                    )
                    .await?;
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
                Ok(tool_text(text))
            }
            "agent_brain_stats" => {
                let stats = self.api().await?.stats().await?;
                Ok(tool_text(serde_json::to_string(&stats)?))
            }
            other => Err(ClientError::Http(format!("unknown tool {other}"))),
        }
    }
}

fn reply(id: Option<Value>, result: Value) -> Value {
    let mut message = json!({ "jsonrpc": "2.0", "result": result });
    if let Some(id) = id {
        message["id"] = id;
    }
    message
}

fn fail(id: Option<Value>, code: i64, message: &str) -> Value {
    let mut response = json!({
        "jsonrpc": "2.0",
        "error": { "code": code, "message": message },
    });
    if let Some(id) = id {
        response["id"] = id;
    }
    response
}

fn tool_text(body: String) -> Value {
    json!({ "content": [{ "type": "text", "text": body }] })
}

fn tools() -> Value {
    static TOOLS: LazyLock<Value> = LazyLock::new(tools_value);
    TOOLS.clone()
}

fn tools_value() -> Value {
    json!([
        {
            "name": "agent_brain_recall",
            "description": "Recall what this local brain already knows about the current situation or project. Returns a short briefing with citations; call it before planning, not after.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "The situation in a sentence." },
                    "entities": { "type": "array", "items": { "type": "string" }, "description": "Entity keys such as unit/5th-light or hex/q,r." },
                    "session": { "type": "string", "description": "Session to search within. Defaults to the one this process knows." },
                    "project": { "type": "string", "description": "Project id/name to scope recall to." },
                    "cwd": { "type": "string", "description": "Working directory used to infer the project when project is omitted." },
                    "limit": { "type": "number", "description": "Pointers to return, default 6." },
                    "mode": { "type": "string", "enum": ["both", "transcript", "graph"], "description": "Which half of the brain to use." }
                }
            }
        },
        {
            "name": "agent_brain_note",
            "description": "Keep one durable claim, linked to the entities it is about. Give a slot when the claim replaces an earlier one (a rate, a rule of thumb, a preference) so the old one is closed rather than lost.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "The claim, in one or two sentences." },
                    "entities": { "type": "array", "items": { "type": "string" } },
                    "slot": { "type": "string", "description": "Stable name for the claim or preference, e.g. release-flow." },
                    "session": { "type": "string" },
                    "project": { "type": "string" },
                    "cwd": { "type": "string" },
                    "agent": { "type": "string" },
                    "branch": { "type": "string" },
                    "kind": { "type": "string", "enum": ["fact", "procedure", "doctrine"], "description": "fact (default); procedure: a method, with steps; doctrine: a heuristic." },
                    "steps": { "type": "array", "items": { "type": "string" }, "description": "Procedure only: the steps in order. text is its title." },
                    "caveats": { "type": "array", "items": { "type": "string" }, "description": "Procedure only." },
                    "standing": { "type": "boolean", "description": "Give this to every session in the project." }
                },
                "required": ["text"]
            }
        },
        {
            "name": "agent_brain_read",
            "description": "Read the verbatim transcript around a citation. Pass the session#seq from a [MEMORY] line as session, or session with seq, or session with from and to.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "description": "Session id, or a whole session#seq citation." },
                    "seq": { "type": "number", "description": "Event to read around." },
                    "around": { "type": "number", "description": "Same as seq." },
                    "window": { "type": "number", "description": "Events on each side of seq, default 3." },
                    "from": { "type": "number" },
                    "to": { "type": "number" }
                },
                "required": ["session"]
            }
        },
        {
            "name": "agent_brain_retire",
            "description": "Stop recalling a fact, procedure or doctrine that you have verified is false or obsolete. It keeps its history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Entry id, or the session#seq citation from a [MEMORY] line." },
                    "reason": { "type": "string", "description": "What you checked and found." },
                    "replacement": { "type": "string", "description": "Id or citation of the entry that replaces it." }
                },
                "required": ["id", "reason"]
            }
        },
        {
            "name": "agent_brain_standing",
            "description": "List the project's standing rules (given to every session), or add or remove one.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "add", "remove"], "description": "Default list." },
                    "id": { "type": "string", "description": "Entry id or session#seq citation, for add and remove." },
                    "project": { "type": "string" },
                    "cwd": { "type": "string" }
                }
            }
        },
        {
            "name": "agent_brain_reflect",
            "description": "Ask whether anything reusable came out of a session. Gated: it writes nothing unless the session actually taught something. Automatic capture runs this at session boundaries too.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string" },
                    "maxChars": { "type": "number", "description": "Transcript digest budget, default 24000." }
                }
            }
        },
        {
            "name": "agent_brain_search",
            "description": "Full-text search the verbatim transcript log, with citations as session#seq.",
            "inputSchema": {
                "type": "object",
                "properties": { "query": { "type": "string" }, "limit": { "type": "number" }, "session": { "type": "string" }, "project": { "type": "string" } },
                "required": ["query"]
            }
        },
        {
            "name": "agent_brain_stats",
            "description": "How much this local brain holds: nodes, facts, procedures, sessions, events.",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}

fn main() {
    // Before the runtime starts any threads, so setting env vars is sound.
    agent_brain::config::load_env_file();
    tokio_main();
}

#[tokio::main]
async fn tokio_main() {
    let mut mcp = Mcp::new();
    mcp.remote = find_daemon().await;

    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    let mut stdout = tokio::io::stdout();
    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(trimmed) {
            Ok(message) => message,
            Err(_) => {
                eprintln!("agent-brain: ignoring unparseable line");
                continue;
            }
        };
        if let Some(response) = mcp.handle(message).await {
            let text = serde_json::to_string(&response).unwrap_or_else(|_| "{}".to_string());
            if let Err(error) = stdout.write_all(format!("{text}\n").as_bytes()).await {
                eprintln!("agent-brain: {error}");
                break;
            }
            let _ = stdout.flush().await;
        }
    }
    mcp.shutdown().await;
}
