//! A brain: one local L0/L1 graph over its L2 transcript log.
//!
//! Three hooks, and nothing else in the hot path:
//!   `recall` — before a prompt: what do I already know that bears on this?
//!   `note`   — during: this is worth keeping.
//!   `reflect`— after: did anything reusable happen, and what should I write?
//!
//! The brain never decides *for* the agent. It returns pointers with citations
//! into the transcript, so the agent (or a reader) can always resolve a claim to
//! the events it came from.

use crate::curate::Overlap;
use crate::embed::{EmbedError, Embedder, Vector};
use crate::json::{
    bool as value_bool, deserialize_bool, deserialize_nonempty_option_string,
    deserialize_option_i64, deserialize_option_string, deserialize_option_usize,
    deserialize_string, deserialize_string_array, deserialize_string_vec, f64 as value_f64,
    i64 as value_i64, string as value_str, string_from_value, strings as value_strings,
};
use crate::llm::{Llm, LlmError};
use crate::schema::{
    END_SESSION, ENSURE_SESSION, KNOWLEDGE_LABELS, LINK_DERIVED, MOVE_PROJECT, MOVE_SESSION,
    RECALL_BY_ENTITY, WRITE_DOCTRINES, WRITE_EPISODE, WRITE_FACTS, WRITE_PROCEDURES, all_knowledge,
    backfill_owners, link_owner, project_knowledge,
};
use crate::store::{Stats, Store, StoreError};
use crate::text::{
    collapse, digit_runs_to_hash, embedded_text, is_paraphrase, knowledge_line, mentions_entity,
    slice_chars, slug,
};
use crate::transcripts::{EventRow, SearchOptions, SessionRow, TranscriptError, Transcripts};
use crate::util::{MAX_SEQ, now_iso};
use crate::workspace::{DEFAULT_PROJECT, Project, deleted_worktree, resolve_project};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

mod digest;
mod graph;
mod maintain;
mod recall;
mod reembed;
mod reflect;
mod relations;
mod write;

pub use digest::session_digest;
pub use maintain::{Compaction, Duplicate, compact};
pub use reembed::reembed;
use reflect::Extraction;
pub use relations::{ProjectLink, Relation};
pub(crate) use write::Entry;

#[derive(Debug, thiserror::Error)]
pub enum BrainError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Transcript(#[from] TranscriptError),
    #[error(transparent)]
    Embed(#[from] EmbedError),
    #[error(transparent)]
    Llm(#[from] LlmError),
    #[error("brain io: {0}")]
    Io(#[from] std::io::Error),
    #[error("brain json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Message(String),
}

pub type Result<T> = std::result::Result<T, BrainError>;

pub struct BrainOptions {
    /// Directory holding the single local brain.
    pub root: PathBuf,
    pub embedder: Option<Arc<dyn Embedder>>,
    pub llm: Option<Arc<dyn Llm>>,
}

impl BrainOptions {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            embedder: None,
            llm: None,
        }
    }

    pub fn embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    pub fn llm(mut self, llm: Arc<dyn Llm>) -> Self {
        self.llm = Some(llm);
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pointer {
    pub kind: String,
    pub text: String,
    /// Which half of the brain produced it: the arm comparison depends on this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    /// Where this came from: `<session>#<seq>`. Resolves through the transcript store.
    pub citation: String,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveats: Option<Vec<String>>,
    /// Which linked project this belongs to, when it is not the one asked about.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Recall {
    pub pointers: Vec<Pointer>,
    /// The block a harness prepends to a prompt. Empty when nothing was found.
    pub block: String,
    /// Rough token cost of `block`, so a caller can prove there is no overhead.
    pub approx_tokens: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Written {
    pub procedures: usize,
    pub doctrines: usize,
    pub facts: usize,
    /// Entries left out because the project already has them.
    #[serde(default)]
    pub known: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reflection {
    pub reusable: bool,
    pub why: String,
    pub written: Written,
    pub episode: String,
}

#[derive(Clone)]
pub struct ReflectionSeed {
    session_id: String,
    at: String,
    project: Project,
    prompt: String,
    related: HashMap<String, String>,
    through_seq: Option<i64>,
    llm: Arc<dyn Llm>,
    embedder: Option<Arc<dyn Embedder>>,
}

pub struct ReflectionMaterial {
    session_id: String,
    at: String,
    /// The keys the model was shown for earlier sessions' knowledge, and their ids.
    related: HashMap<String, String>,
    through_seq: Option<i64>,
    extraction: Extraction,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartSession {
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub agent: Option<String>,
    /// Explicit project id/name, or a path; otherwise inferred from `cwd`.
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub project: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub cwd: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub branch: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub at: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EndSession {
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub summary: Option<String>,
    #[serde(default, deserialize_with = "deserialize_option_i64")]
    pub turns: Option<i64>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub at: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RecallMode {
    #[default]
    Both,
    Transcript,
    Graph,
    /// Graph without entity links: what the benchmark compares `Graph` against.
    Vector,
}

impl std::str::FromStr for RecallMode {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "both" => Ok(Self::Both),
            "transcript" => Ok(Self::Transcript),
            "graph" => Ok(Self::Graph),
            "vector" => Ok(Self::Vector),
            other => Err(format!(
                "unknown recall mode {other} (use both, transcript, graph or vector)"
            )),
        }
    }
}

impl<'de> Deserialize<'de> for RecallMode {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Option::<String>::deserialize(deserializer)?;
        match value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            None => Ok(Self::Both),
            Some(value) => value.parse().map_err(serde::de::Error::custom),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecallInput {
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub query: Option<String>,
    #[serde(default, deserialize_with = "deserialize_string_array")]
    pub entities: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub session: Option<String>,
    /// Scope to one project id/name; otherwise search the whole local brain.
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub project: Option<String>,
    /// Resolve a project from this directory when `project` is not set.
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub cwd: Option<String>,
    #[serde(default, deserialize_with = "deserialize_option_usize")]
    pub limit: Option<usize>,
    /// Which arm to serve: the whole brain, transcripts only, or graph only.
    #[serde(default)]
    pub mode: Option<RecallMode>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteEpisodeInput {
    #[serde(rename = "session")]
    pub session_id: String,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub kind: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub at: Option<String>,
    #[serde(default, deserialize_with = "deserialize_option_i64")]
    pub seq: Option<i64>,
    /// Turn number the episode covers, when it covers one.
    #[serde(default, deserialize_with = "deserialize_option_i64")]
    pub turn: Option<i64>,
    pub text: String,
    #[serde(default, deserialize_with = "deserialize_string_array")]
    pub entities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vector>,
    /// Session context used to create the session/project link if absent.
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub agent: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub project: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub cwd: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub branch: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteEpisodeResult {
    pub id: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NoteInput {
    #[serde(rename = "session")]
    pub session_id: String,
    pub text: String,
    #[serde(default, deserialize_with = "deserialize_string_array")]
    pub entities: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub slot: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub kind: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub at: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub agent: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub project: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub cwd: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub branch: Option<String>,
    /// The method, for `kind: "procedure"`.
    #[serde(default, deserialize_with = "deserialize_string_array")]
    pub steps: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_array")]
    pub caveats: Vec<String>,
    /// Also make it a standing rule of the owning project.
    #[serde(default, deserialize_with = "deserialize_bool")]
    pub standing: bool,
    /// Precomputed embedding; callers that hold a store lock fill this first.
    #[serde(skip)]
    pub embedding: Option<Vector>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NoteResult {
    pub id: String,
    pub episode_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReflectInput {
    #[serde(rename = "session")]
    pub session_id: String,
    #[serde(default, deserialize_with = "deserialize_nonempty_option_string")]
    pub at: Option<String>,
    #[serde(default, deserialize_with = "deserialize_option_usize")]
    pub max_chars: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub label: String,
    pub text: String,
    /// A superseded belief is still shown, drawn as closed, never served by recall.
    #[serde(default)]
    pub closed: bool,
    /// When it was recorded (RFC 3339): a belief's `recordedAt`, an episode's
    /// `at`, a session's start. Projects and entities have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub source: String,
    pub target: String,
    #[serde(rename = "type")]
    pub r#type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Graph {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceEvents {
    pub id: String,
    pub label: String,
    pub text: String,
    pub closed: bool,
    pub steps: Vec<String>,
    pub caveats: Vec<String>,
    /// Where the node was taken from, which `events` surround.
    pub session: Option<String>,
    pub seq: Option<i64>,
    pub events: Vec<EventRow>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BrainStats {
    pub root: String,
    #[serde(flatten)]
    pub store: Stats,
    pub events: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Reembedded {
    pub embedder: String,
    pub dim: usize,
    pub facts: usize,
    pub procedures: usize,
    pub doctrines: usize,
    pub episodes: usize,
    /// Copy of the graph taken before anything changed.
    pub backup: PathBuf,
}

pub struct Brain {
    pub root: PathBuf,
    pub store: Store,
    pub transcripts: Transcripts,
    pub(crate) embedder: Option<Arc<dyn Embedder>>,
    llm: Option<Arc<dyn Llm>>,
}

impl Brain {
    pub fn open(options: BrainOptions) -> Result<Brain> {
        let dir = options.root;
        fs::create_dir_all(&dir)?;
        let dim = options.embedder.as_ref().map(|e| e.dim() as i64);
        let store = Store::open(dir.join("graph.rl"), dim)?;
        let transcripts = Transcripts::open(dir.join("transcripts.sqlite"))?;
        let mut brain = Brain {
            root: dir,
            store,
            transcripts,
            embedder: options.embedder,
            llm: options.llm,
        };
        // Stores written before derived nodes were linked to their session get the edge
        // on open: a fact with no edges reads as a bug, and it is one.
        brain.link_derived_to_sessions()?;
        brain.backfill_owners()?;
        brain.rehome_worktree_sessions()?;
        Ok(brain)
    }

    /// Sessions recorded before worktrees and submodules resolved to their checkout
    /// sit under a project of their own, where nothing asked from there would find
    /// them any more. Move the ones that can still say where they belong.
    fn rehome_worktree_sessions(&mut self) -> Result<()> {
        let projects: HashSet<String> = self
            .transcripts
            .sessions()?
            .into_iter()
            .filter_map(|row| row.project)
            .filter(|id| {
                let path = std::path::Path::new(id);
                path.join(".git").is_file() || deleted_worktree(path).is_some()
            })
            .collect();
        for old in projects {
            let project = resolve_project(Some(&old), None);
            if project.id == old {
                continue;
            }
            self.move_project(&old, &project)?;
        }
        Ok(())
    }

    /// Everything `old` holds, in the graph and the transcript store, goes to `to`.
    pub(crate) fn move_project(&mut self, old: &str, to: &Project) -> Result<usize> {
        self.store.write(
            MOVE_PROJECT,
            &json!({ "old": old, "project": to.id, "projectName": to.name, "root": to.root }),
        )?;
        Ok(self.transcripts.move_project(old, &to.id, &to.name)?)
    }

    fn backfill_owners(&mut self) -> Result<()> {
        for label in KNOWLEDGE_LABELS {
            self.store.write(&[&backfill_owners(label)], &json!({}))?;
        }
        Ok(())
    }

    /// Say which project a derived node belongs to.
    fn own(&mut self, label: &str, id: &str, project: &Project) -> Result<()> {
        self.store.write(
            &[&link_owner(label)],
            &json!({
                "id": id,
                "project": project.id,
                "projectName": project.name,
                "root": project.root,
            }),
        )?;
        Ok(())
    }

    /// The project a session is recorded under.
    fn session_project(&mut self, session_id: &str) -> Result<Project> {
        let row = self.transcripts.session(session_id)?.unwrap_or_default();
        let Some(id) = row.project.filter(|id| !id.is_empty()) else {
            return Ok(Project::general());
        };
        let root = if std::path::Path::new(&id).is_absolute() {
            id.clone()
        } else {
            String::new()
        };
        Ok(Project {
            name: row.project_name.unwrap_or_else(|| id.clone()),
            id,
            root,
        })
    }

    /// Attach every derived node to the session it was learned in. The session id is
    /// the second path segment of the node id (`proc/<session>/<seq>/<slug>`), so this
    /// works for stores written before the link existed.
    pub fn link_derived_to_sessions(&mut self) -> Result<usize> {
        let orphans = self.store.all(
            r#"MATCH (x) WHERE (x:Fact OR x:Procedure OR x:Doctrine)
               AND NOT EXISTS { MATCH (x)-[:IN_SESSION]->() }
             RETURN x.id AS id"#,
            &json!({}),
        )?;
        let links: Vec<Value> = orphans
            .iter()
            .filter_map(|row| {
                let id = value_str(row, "id")?;
                let session = id.split('/').nth(1).unwrap_or("").to_string();
                (!session.is_empty()).then(|| json!({ "id": id, "session": session }))
            })
            .collect();
        if links.is_empty() {
            return Ok(0);
        }
        self.store
            .write(&[LINK_DERIVED], &json!({ "links": links }))?;
        Ok(links.len())
    }

    // ---- sessions ---------------------------------------------------------

    /// Ensure a Session node exists and is linked to a Project, without
    /// overwriting context an earlier call already set.
    pub fn ensure_session(
        &mut self,
        session_id: &str,
        project: Option<&str>,
        cwd: Option<&str>,
        agent: Option<&str>,
        branch: Option<&str>,
    ) -> Result<()> {
        self.ensure_session_at(session_id, project, cwd, agent, branch, None)
    }

    fn ensure_session_at(
        &mut self,
        session_id: &str,
        project: Option<&str>,
        cwd: Option<&str>,
        agent: Option<&str>,
        branch: Option<&str>,
        at: Option<&str>,
    ) -> Result<()> {
        let existing = self.transcripts.session(session_id)?;
        // The row already names a project and nothing new is being added: the
        // Relate node and the git-root walk were paid for when the session started.
        if let Some(row) = &existing {
            let has_project = row
                .project
                .as_deref()
                .is_some_and(|value| !value.is_empty());
            let filled = (agent.is_none() || row.agent.is_some())
                && (cwd.is_none() || row.cwd.is_some())
                && (branch.is_none() || row.branch.is_some());
            if has_project && filled {
                return Ok(());
            }
        }
        let resolved = match existing
            .as_ref()
            .and_then(|row| row.project.as_deref().filter(|value| !value.is_empty()))
        {
            Some(id) => {
                let row = existing.as_ref().unwrap();
                let root = if std::path::Path::new(id).is_absolute() {
                    id.to_string()
                } else {
                    row.cwd.clone().unwrap_or_default()
                };
                Project {
                    id: id.to_string(),
                    name: row
                        .project_name
                        .clone()
                        .unwrap_or_else(|| id.rsplit('/').next().unwrap_or(id).to_string()),
                    root,
                }
            }
            None => self.find_project(project, cwd)?,
        };
        let keep = |old: Option<String>, new: Option<&str>| old.or_else(|| new.map(String::from));
        let at = existing
            .as_ref()
            .and_then(|row| row.started_at.clone())
            .or_else(|| at.map(String::from))
            .unwrap_or_else(now_iso);
        let agent = keep(existing.as_ref().and_then(|row| row.agent.clone()), agent);
        let cwd = keep(existing.as_ref().and_then(|row| row.cwd.clone()), cwd);
        let branch = keep(existing.as_ref().and_then(|row| row.branch.clone()), branch);
        self.transcripts.open_session(&SessionRow {
            id: session_id.to_string(),
            agent: agent.clone(),
            project: Some(resolved.id.clone()),
            project_name: Some(resolved.name.clone()),
            cwd: cwd.clone(),
            branch: branch.clone(),
            started_at: Some(at.clone()),
            ..Default::default()
        })?;
        self.store.write(
            &[ENSURE_SESSION],
            &json!({
                "id": session_id,
                "project": resolved.id,
                "projectName": resolved.name,
                "root": resolved.root,
                "agent": agent,
                "cwd": cwd,
                "branch": branch,
                "at": at,
            }),
        )?;
        Ok(())
    }

    pub fn start_session(&mut self, input: StartSession) -> Result<String> {
        if let Some(id) = input.id.as_deref()
            && let Some(row) = self.transcripts.session(id)?
        {
            let has_project = row
                .project
                .as_deref()
                .is_some_and(|value| !value.is_empty());
            let filled = row.agent.is_some()
                && (input.cwd.is_none() || row.cwd.is_some())
                && (input.branch.is_none() || row.branch.is_some());
            if has_project && filled {
                return Ok(id.to_string());
            }
        }
        let at = input.at.unwrap_or_else(now_iso);
        let agent = input.agent.unwrap_or_else(|| "agent".to_string());
        let project = self.find_project(input.project.as_deref(), input.cwd.as_deref())?;
        let id = input.id.unwrap_or_else(|| {
            let base = project.name.clone();
            let compact: String = at.chars().filter(|ch| *ch != ':' && *ch != '.').collect();
            let stamp: String = compact.chars().take(15).collect();
            format!("{}-{}", slug(&base), stamp)
        });
        self.ensure_session_at(
            &id,
            Some(&project.id),
            input.cwd.as_deref(),
            Some(&agent),
            input.branch.as_deref(),
            Some(&at),
        )?;
        Ok(id)
    }

    pub fn end_session(&mut self, session_id: &str, input: EndSession) -> Result<()> {
        let at = input.at.unwrap_or_else(now_iso);
        let turns = match input.turns {
            Some(turns) => Some(turns),
            None => self.transcripts.max_turn(session_id)?,
        };
        self.transcripts.open_session(&SessionRow {
            id: session_id.to_string(),
            ended_at: Some(at.clone()),
            summary: input.summary.clone(),
            turns,
            ..Default::default()
        })?;
        self.ensure_session(session_id, None, None, None, None)?;
        self.store.write(
            &[END_SESSION],
            &json!({
                "id": session_id,
                "at": at,
                "summary": input.summary,
                "turns": turns,
            }),
        )?;
        Ok(())
    }

    /// Append history. Events are the L2 record; every derived node points at an
    /// episode, which points at a seq range here.
    pub fn append_events(&mut self, session_id: &str, events: &[EventRow]) -> Result<usize> {
        // A session is created by its first event, not by a caller remembering to say
        // so: `note` from an MCP client must not leave an episode with no session,
        // which is how entity links went missing once.
        self.ensure_session(session_id, None, None, None, None)?;
        Ok(self.transcripts.append(session_id, events)?)
    }

    pub fn stats(&mut self) -> Result<BrainStats> {
        Ok(BrainStats {
            root: self.root.to_string_lossy().to_string(),
            store: self.store.stats()?,
            events: self.transcripts.count()?,
        })
    }

    /// Queue reflection for sessions that went quiet without ending. `since` bounds
    /// how far back to look. Returns how many were queued.
    pub fn enqueue_idle(&mut self, idle_before: &str, since: &str, limit: usize) -> Result<usize> {
        let mut queued = 0;
        for session in self.transcripts.idle_sessions(idle_before, since, limit)? {
            queued += usize::from(self.enqueue_encode(&session)?);
        }
        Ok(queued)
    }

    /// A session that began in a directory before it was a project (no repository
    /// or manifest yet) is `general`. Once the directory is one, the session and
    /// what it taught move there. Only where the session began counts: an agent
    /// that visits a repository is not a session of it.
    pub(crate) fn settle_project(&mut self, session_id: &str) -> Result<()> {
        let Some(row) = self.transcripts.session(session_id)? else {
            return Ok(());
        };
        if row.project.as_deref() != Some(DEFAULT_PROJECT) || row.cwd.is_none() {
            return Ok(());
        }
        let project = resolve_project(None, row.cwd.as_deref());
        if project.id == DEFAULT_PROJECT {
            return Ok(());
        }
        self.store.write(
            MOVE_SESSION,
            &json!({
                "id": session_id,
                "old": DEFAULT_PROJECT,
                "project": project.id,
                "projectName": project.name,
                "root": project.root,
            }),
        )?;
        self.transcripts.open_session(&SessionRow {
            id: session_id.to_string(),
            project: Some(project.id),
            project_name: Some(project.name),
            ..Default::default()
        })?;
        Ok(())
    }

    /// Queue automatic reflection when the session has primary events newer than
    /// its last reflection. Returns whether a job was queued.
    pub fn enqueue_encode(&mut self, session_id: &str) -> Result<bool> {
        self.ensure_session(session_id, None, None, None, None)?;
        if !self.has_new_primary_events(session_id)? {
            return Ok(false);
        }
        self.transcripts.enqueue_encode(session_id, &now_iso())?;
        Ok(true)
    }

    /// Did the session gain a `user`, `assistant` or `tool` event since its last
    /// complete reflection? A session made up only of subagent events never
    /// counts, whichever route asks: offline replay ends it through `/v1/end`.
    pub fn has_new_primary_events(&self, session_id: &str) -> Result<bool> {
        let Some(max_seq) = self.transcripts.max_primary_seq(session_id)? else {
            return Ok(false);
        };
        if !self.transcripts.has_main_primary_event(session_id)? {
            return Ok(false);
        }
        Ok(self
            .transcripts
            .last_reflected_seq(session_id)?
            .is_none_or(|last| max_seq > last))
    }

    pub fn close(&mut self) -> Result<()> {
        self.store.checkpoint()?;
        Ok(())
    }

    // ---- internals --------------------------------------------------------

    /// Entity keys the caller passed, normalised (`cargo` -> `tool/cargo` is the caller's job).
    fn entity_keys(&self, entities: &[String]) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut keys = Vec::new();
        for entity in entities {
            let key = entity.trim().to_lowercase();
            if !key.is_empty() && seen.insert(key.clone()) {
                keys.push(key);
            }
        }
        keys
    }

    fn embedding_dim(&self) -> Option<i64> {
        self.embedder.as_ref().map(|embedder| embedder.dim() as i64)
    }

    fn dim(&self) -> i64 {
        self.embedding_dim().unwrap_or(0)
    }

    fn mentions(&self, entities: &[String]) -> Vec<Value> {
        mention_rows(&self.entity_keys(entities))
    }

    pub(crate) fn next_seq(&mut self, session_id: &str) -> Result<i64> {
        let last_row = self.transcripts.read(session_id, 0, i64::MAX)?;
        let events = last_row.last().map(|row| row.seq + 1).unwrap_or(0);
        let last = self
            .store
            .one(
                "MATCH (ep:Episode {session: $session}) RETURN coalesce(max(ep.seq), -1) AS n",
                &json!({ "session": session_id }),
            )?
            .and_then(|row| value_i64(&row, "n"))
            .unwrap_or(-1);
        Ok(events.max(last + 1))
    }

    /// What a model should read about a finished session: the shape of it first
    /// (what happened, what was refused, how the logistics went), then the moments
    /// that teach something. A raw tail of the log mostly teaches arithmetic.
    fn digest(&self, session_id: &str, max_chars: usize) -> Result<String> {
        let rows = self.transcripts.read(session_id, 0, MAX_SEQ)?;
        Ok(session_digest(&rows, max_chars))
    }
}

fn mention_rows(keys: &[String]) -> Vec<Value> {
    keys.iter()
        .map(|key| json!({ "key": key, "name": key, "kind": "entity" }))
        .collect()
}

/// The episode text that is stored and embedded.
pub(crate) fn episode_text(text: &str) -> String {
    slice_chars(text, 900)
}

struct EpisodeFields<'a> {
    id: &'a str,
    session: &'a str,
    kind: &'a str,
    at: &'a str,
    text: &'a str,
    seq: Option<i64>,
    turn: Option<i64>,
    embedding: Option<&'a Vector>,
}

fn episode_payload(fields: EpisodeFields<'_>) -> Value {
    json!({
        "id": fields.id,
        "session": fields.session,
        "kind": fields.kind,
        "at": fields.at,
        "text": fields.text,
        "seq": fields.seq,
        "turn": fields.turn,
        "embedding": fields.embedding,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_mode_accepts_case_and_defaults_empty() {
        assert_eq!("GRAPH".parse::<RecallMode>().unwrap(), RecallMode::Graph);
        assert_eq!(
            serde_json::from_value::<RecallMode>(json!("Transcript")).unwrap(),
            RecallMode::Transcript
        );
        assert_eq!(
            serde_json::from_value::<RecallMode>(json!("")).unwrap(),
            RecallMode::Both
        );
        assert_eq!("vector".parse::<RecallMode>().unwrap(), RecallMode::Vector);
        assert!(serde_json::from_value::<RecallMode>(json!("bogus")).is_err());
    }

    #[test]
    fn episode_text_is_bounded_once() {
        let long = "x".repeat(1000);
        assert_eq!(episode_text(&long).chars().count(), 900);
        assert_eq!(episode_text("short"), "short");
    }
}
