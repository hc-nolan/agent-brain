//! Clients for a brain that lives in another process.
//!
//! A Relate store takes one writer, so the CLI cannot open a brain that
//! `agent-brain serve` is holding. Setting `AGENT_BRAIN_URL` makes the CLI a
//! client of the daemon instead — the same brain the harness and any MCP agent
//! are talking to.

use crate::brain::{
    Brain, BrainError, BrainOptions, Graph, NoteInput, NoteResult, ProjectLink, Recall,
    RecallInput, ReflectInput, Reflection, Relation, WriteEpisodeInput, WriteEpisodeResult,
};
use crate::config::{ConfigError, embedder_from_env, llm_from_env};
use crate::curate::{Merged, Retired, StandingRules};
use crate::hook::{HookRequest, HookResponse, process as process_hook};
use crate::transcripts::{EventRow, FoundEvent, SearchOptions, SessionRow, TranscriptError};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error(transparent)]
    Brain(#[from] BrainError),
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Transcript(#[from] TranscriptError),
    #[error(transparent)]
    Request(#[from] reqwest::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Http(String),
}

pub struct HttpClient {
    base: String,
    client: reqwest::Client,
}

impl HttpClient {
    pub fn new(base: &str) -> Self {
        Self {
            base: base.trim_end_matches('/').to_string(),
            client: reqwest::Client::new(),
        }
    }

    async fn post<T: DeserializeOwned>(
        &self,
        action: &str,
        body: &Value,
    ) -> Result<T, ClientError> {
        let url = format!("{}/v1/{}", self.base, action);
        let response = self.client.post(&url).json(body).send().await?;
        self.decode(action, response).await
    }

    async fn get<T: DeserializeOwned>(
        &self,
        action: &str,
        query: &[(&str, String)],
    ) -> Result<T, ClientError> {
        let raw = format!("{}/v1/{}", self.base, action);
        let mut url = reqwest::Url::parse(&raw)
            .map_err(|error| ClientError::Http(format!("invalid URL: {error}")))?;
        {
            let mut pairs = url.query_pairs_mut();
            for (key, value) in query {
                pairs.append_pair(key, value);
            }
        }
        let response = self.client.get(url).send().await?;
        self.decode(action, response).await
    }

    async fn decode<T: DeserializeOwned>(
        &self,
        action: &str,
        response: reqwest::Response,
    ) -> Result<T, ClientError> {
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(ClientError::Http(format!(
                "{action}: {} {text}",
                status.as_u16()
            )));
        }
        Ok(response.json().await?)
    }

    pub async fn hook(&self, request: HookRequest) -> Result<HookResponse, ClientError> {
        let body = serde_json::to_value(&request)?;
        self.post("hook", &body).await
    }

    pub async fn recall(&self, input: RecallInput) -> Result<Recall, ClientError> {
        let body = serde_json::to_value(&input)?;
        self.post("recall", &body).await
    }

    pub async fn note(&self, input: NoteInput) -> Result<NoteResult, ClientError> {
        let body = serde_json::to_value(&input)?;
        self.post("note", &body).await
    }

    pub async fn standing(
        &self,
        project: Option<&str>,
        cwd: Option<&str>,
    ) -> Result<StandingRules, ClientError> {
        self.get(
            "standing",
            &[
                ("project", project.unwrap_or_default().to_string()),
                ("cwd", cwd.unwrap_or_default().to_string()),
            ],
        )
        .await
    }

    pub async fn set_standing(
        &self,
        id: &str,
        project: Option<&str>,
        cwd: Option<&str>,
        standing: bool,
    ) -> Result<StandingRules, ClientError> {
        self.post(
            "standing",
            &json!({ "id": id, "project": project, "cwd": cwd, "standing": standing }),
        )
        .await
    }

    pub async fn retire(
        &self,
        id: &str,
        reason: Option<&str>,
        replacement: Option<&str>,
    ) -> Result<Retired, ClientError> {
        self.post(
            "retire",
            &json!({ "id": id, "reason": reason, "replacement": replacement }),
        )
        .await
    }

    pub async fn reflect(&self, input: ReflectInput) -> Result<Reflection, ClientError> {
        let body = serde_json::to_value(&input)?;
        self.post("reflect", &body).await
    }

    pub async fn write_episode(
        &self,
        input: WriteEpisodeInput,
    ) -> Result<WriteEpisodeResult, ClientError> {
        let body = serde_json::to_value(&input)?;
        self.post("episode", &body).await
    }

    pub async fn search(
        &self,
        query: &str,
        limit: Option<usize>,
        session: Option<String>,
        project: Option<String>,
    ) -> Result<Vec<FoundEvent>, ClientError> {
        #[derive(Deserialize)]
        struct SearchResponse {
            #[serde(default)]
            hits: Vec<FoundEvent>,
        }
        let response: SearchResponse = self
            .post(
                "search",
                &json!({ "query": query, "limit": limit, "session": session, "project": project }),
            )
            .await?;
        Ok(response.hits)
    }

    pub async fn read(
        &self,
        session: &str,
        from: i64,
        to: i64,
    ) -> Result<Vec<EventRow>, ClientError> {
        self.get(
            "read",
            &[
                ("session", session.to_string()),
                ("from", from.to_string()),
                ("to", to.to_string()),
            ],
        )
        .await
    }

    pub async fn sessions(&self) -> Result<Vec<SessionRow>, ClientError> {
        #[derive(Deserialize)]
        struct SessionsResponse {
            #[serde(default)]
            sessions: Vec<SessionRow>,
        }
        let response: SessionsResponse = self.get("sessions", &[]).await?;
        Ok(response.sessions)
    }

    pub async fn graph(
        &self,
        limit: usize,
        focus: &str,
        project: Option<String>,
    ) -> Result<Graph, ClientError> {
        let mut query = vec![("limit", limit.to_string()), ("focus", focus.to_string())];
        if let Some(project) = project {
            query.push(("project", project));
        }
        self.get("graph", &query).await
    }

    pub async fn stats(&self) -> Result<Value, ClientError> {
        self.get("stats", &[]).await
    }

    pub async fn projects(&self) -> Result<Vec<crate::workspace::Project>, ClientError> {
        #[derive(Deserialize)]
        struct ProjectsResponse {
            #[serde(default)]
            projects: Vec<crate::workspace::Project>,
        }
        let response: ProjectsResponse = self.get("projects", &[]).await?;
        Ok(response.projects)
    }

    pub async fn merge_projects(&self, from: &str, to: &str) -> Result<Merged, ClientError> {
        self.post("projects/merge", &json!({ "from": from, "to": to }))
            .await
    }

    pub async fn project_links(&self) -> Result<Vec<ProjectLink>, ClientError> {
        #[derive(Deserialize)]
        struct LinksResponse {
            #[serde(default)]
            links: Vec<ProjectLink>,
        }
        let response: LinksResponse = self.get("projects", &[]).await?;
        Ok(response.links)
    }

    pub async fn link_projects(
        &self,
        from: &str,
        relation: Relation,
        to: &str,
    ) -> Result<ProjectLink, ClientError> {
        self.post(
            "projects/link",
            &json!({ "from": from, "relation": relation, "to": to }),
        )
        .await
    }

    pub async fn unlink_projects(&self, a: &str, b: &str) -> Result<ProjectLink, ClientError> {
        self.post("projects/unlink", &json!({ "from": a, "to": b }))
            .await
    }
}

macro_rules! forward_async {
    ($self:ident, $brain:ident => $local:expr, $client:ident => $http:expr) => {
        match $self {
            Api::Local($brain) => Ok($local.await?),
            Api::Http($client) => $http.await,
        }
    };
}

macro_rules! forward_sync {
    ($self:ident, $brain:ident => $local:expr, $client:ident => $http:expr) => {
        match $self {
            Api::Local($brain) => Ok($local?),
            Api::Http($client) => $http.await,
        }
    };
}

/// A brain in this process or behind a daemon, behind one interface.
pub enum Api {
    Local(Box<Brain>),
    Http(HttpClient),
}

impl Api {
    /// Open the local brain under `root`, configured from the `AGENT_BRAIN_*`
    /// environment.
    pub fn open_local(root: &Path) -> Result<Api, ClientError> {
        let embedder = embedder_from_env()?;
        let llm = llm_from_env()?;
        let mut options = BrainOptions::new(root);
        if let Some(embedder) = embedder {
            options = options.embedder(embedder);
        }
        if let Some(llm) = llm {
            options = options.llm(llm);
        }
        Ok(Api::Local(Box::new(Brain::open(options)?)))
    }

    pub fn http(base: &str) -> Api {
        Api::Http(HttpClient::new(base))
    }

    pub async fn hook(&mut self, request: HookRequest) -> Result<HookResponse, ClientError> {
        match self {
            Api::Local(brain) => {
                let response = process_hook(brain, request).await?;
                let root = brain.root.clone();
                crate::hook::drain_spool(brain, &root).await;
                Ok(response)
            }
            Api::Http(client) => client.hook(request).await,
        }
    }

    pub async fn recall(&mut self, input: RecallInput) -> Result<Recall, ClientError> {
        forward_async!(self, brain => brain.recall(input), client => client.recall(input))
    }

    pub async fn note(&mut self, input: NoteInput) -> Result<NoteResult, ClientError> {
        forward_async!(self, brain => brain.note(input), client => client.note(input))
    }

    pub async fn standing(
        &mut self,
        project: Option<&str>,
        cwd: Option<&str>,
    ) -> Result<StandingRules, ClientError> {
        match self {
            Api::Local(brain) => Ok(brain.standing(project, cwd)?),
            Api::Http(client) => client.standing(project, cwd).await,
        }
    }

    pub async fn set_standing(
        &mut self,
        id: &str,
        project: Option<&str>,
        cwd: Option<&str>,
        standing: bool,
    ) -> Result<StandingRules, ClientError> {
        match self {
            Api::Local(brain) => Ok(brain.set_standing(id, project, cwd, standing)?),
            Api::Http(client) => client.set_standing(id, project, cwd, standing).await,
        }
    }

    pub async fn retire(
        &mut self,
        id: &str,
        reason: Option<&str>,
        replacement: Option<&str>,
    ) -> Result<Retired, ClientError> {
        match self {
            Api::Local(brain) => Ok(brain.retire(id, reason, replacement, None)?),
            Api::Http(client) => client.retire(id, reason, replacement).await,
        }
    }

    pub async fn reflect(&mut self, input: ReflectInput) -> Result<Reflection, ClientError> {
        forward_async!(self, brain => brain.reflect(input), client => client.reflect(input))
    }

    pub async fn write_episode_embedded(
        &mut self,
        input: WriteEpisodeInput,
    ) -> Result<WriteEpisodeResult, ClientError> {
        forward_async!(
            self,
            brain => brain.write_episode_embedded(input),
            client => client.write_episode(input)
        )
    }

    pub async fn search(
        &mut self,
        query: &str,
        limit: Option<usize>,
        session: Option<String>,
        project: Option<String>,
    ) -> Result<Vec<FoundEvent>, ClientError> {
        forward_sync!(
            self,
            brain => brain.transcripts.search(
                query,
                &SearchOptions {
                    limit,
                    session,
                    project,
                    ..Default::default()
                },
            ),
            client => client.search(query, limit, session, project)
        )
    }

    pub async fn read(
        &mut self,
        session: &str,
        from: i64,
        to: i64,
    ) -> Result<Vec<EventRow>, ClientError> {
        forward_sync!(
            self,
            brain => brain.transcripts.read(session, from, to),
            client => client.read(session, from, to)
        )
    }

    pub async fn sessions(&mut self) -> Result<Vec<SessionRow>, ClientError> {
        forward_sync!(
            self,
            brain => brain.transcripts.sessions(),
            client => client.sessions()
        )
    }

    pub async fn graph(
        &mut self,
        limit: usize,
        focus: &str,
        project: Option<&str>,
    ) -> Result<Graph, ClientError> {
        forward_sync!(
            self,
            brain => brain.graph(limit, focus, project),
            client => client.graph(limit, focus, project.map(String::from))
        )
    }

    pub async fn projects(&mut self) -> Result<Vec<crate::workspace::Project>, ClientError> {
        forward_sync!(
            self,
            brain => brain.projects(),
            client => client.projects()
        )
    }

    pub async fn merge_projects(&mut self, from: &str, to: &str) -> Result<Merged, ClientError> {
        forward_sync!(
            self,
            brain => brain.merge_projects(from, to),
            client => client.merge_projects(from, to)
        )
    }

    pub async fn project_links(&mut self) -> Result<Vec<ProjectLink>, ClientError> {
        forward_sync!(
            self,
            brain => brain.project_links(),
            client => client.project_links()
        )
    }

    pub async fn link_projects(
        &mut self,
        from: &str,
        relation: Relation,
        to: &str,
    ) -> Result<ProjectLink, ClientError> {
        forward_sync!(
            self,
            brain => brain.link_projects(from, relation, to),
            client => client.link_projects(from, relation, to)
        )
    }

    pub async fn unlink_projects(&mut self, a: &str, b: &str) -> Result<ProjectLink, ClientError> {
        forward_sync!(
            self,
            brain => brain.unlink_projects(a, b),
            client => client.unlink_projects(a, b)
        )
    }

    pub async fn stats(&mut self) -> Result<Value, ClientError> {
        forward_sync!(
            self,
            brain => serde_json::to_value(brain.stats()?),
            client => client.stats()
        )
    }

    pub async fn close(&mut self) -> Result<(), ClientError> {
        if let Api::Local(brain) = self {
            brain.close()?;
        }
        Ok(())
    }
}

/// Whether using the plain API at `url` would put it on the network. The daemon
/// refuses such a request, but only after it has arrived.
pub fn is_plaintext_off_machine(url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(url) else {
        return false;
    };
    let host = url.host_str().unwrap_or_default();
    let address = host.trim_start_matches('[').trim_end_matches(']');
    url.scheme() == "http"
        && host != "localhost"
        && !address
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback() || ip.is_unspecified())
}

/// If a daemon is up, talk to it; otherwise open the store ourselves.
pub async fn find_daemon() -> Option<String> {
    let candidate = crate::util::env_text("AGENT_BRAIN_URL")
        .unwrap_or_else(|| "http://127.0.0.1:4319".to_string());
    if is_plaintext_off_machine(&candidate) {
        return None;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(400))
        .build()
        .ok()?;
    let response = client
        .get(format!("{}/health", candidate.trim_end_matches('/')))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    // The single-brain API reports its store root; the old player-shaped
    // engram daemon reports `players` and must not swallow hooks for a 404.
    let health: serde_json::Value = response.json().await.ok()?;
    if health.get("ok").and_then(serde_json::Value::as_bool) == Some(true)
        && health
            .get("root")
            .and_then(serde_json::Value::as_str)
            .is_some()
    {
        Some(candidate)
    } else {
        None
    }
}
