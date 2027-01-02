//! agent-brain's command line: the same local brain the HTTP API serves, for a
//! human at a shell or an agent with a `bash` tool.
//!
//!   agent-brain setup [--yes] [--no-service]
//!   agent-brain init
//!   agent-brain recall "how do we deploy homelab" [--project homelab] [--entities k1,k2]
//!   agent-brain note "<text>" --session <id> [--project p] [--slot s] [--entities k1,k2] [--standing]
//!   agent-brain note "<title>" --session <id> --kind procedure --step a --step b [--caveat c]
//!   agent-brain standing [list | add <id> | remove <id>] [--project p]
//!   agent-brain retire <id> [--reason "why"] [--replacement <id>]
//!   agent-brain reflect --session <id> [--max-chars 24000]
//!   agent-brain search "deploy just"
//!   agent-brain read <session> <from> <to>
//!   agent-brain graph [--limit 200] [--focus knowledge|all] [--project p]
//!   agent-brain projects [merge <from> <to>] | stats | sessions
//!   agent-brain projects [links | link <a> succeeds|part-of|related <b> | unlink <a> <b>]
//!   agent-brain compact [--apply] [--json]
//!   agent-brain rehome <id> --project <p>
//!   agent-brain sessions [remove <id>...]
//!   agent-brain reembed
//!   agent-brain serve

use agent_brain::brain::{
    Brain, BrainOptions, NoteInput, ProjectLink, RecallInput, ReflectInput, Relation,
};
use agent_brain::client::{Api, ClientError};
use agent_brain::secure;
use agent_brain::server;
use agent_brain::setup::RemoteSettings;
use agent_brain::workspace::default_root;
use std::collections::HashMap;
use std::env;
use std::time::Duration;

fn usage(message: Option<&str>) -> ! {
    if let Some(message) = message {
        eprintln!("error: {message}");
    }
    eprintln!(
        "{}",
        [
            "agent-brain <command> [options]",
            "",
            "  setup                                choose models, install the hooks and start the service",
            "        [--yes] [--no-service]         (take the defaults; leave the background service alone)",
            "  init                                 create the local brain and print its stats",
            "  recall <query>                       recall pointers for a situation",
            "  note <text> --session <id>           keep something (--standing: as a project rule)",
            "       [--kind fact|doctrine|procedure] [--step s]... [--caveat c]...",
            "  standing [list]                      show the project's rules, given to every session",
            "  standing add|remove <id>             mark or unmark an entry as a project rule",
            "  retire <id>                          stop recalling an entry (--reason, --replacement <id>)",
            "  reflect --session <id>               ask whether anything reusable happened",
            "  search <query>                       full-text search the transcripts",
            "  read <session> <from> <to>           read a verbatim window",
            "  sessions                             list sessions",
            "  graph [--focus knowledge|all]        show the belief graph",
            "  projects                             list workspace projects",
            "  projects merge <from> <to>           move one project's sessions and knowledge into another",
            "  projects links                       list how projects relate",
            "  projects link <a> <relation> <b>     a succeeds, is part-of, or is related to b;",
            "                                       recall then draws on the linked project too",
            "  projects unlink <a> <b>              remove that relation",
            "  stats                                show store statistics",
            "  compact                              list restated entries (--apply retires them; stop the daemon)",
            "  rehome <id> --project <p>            move an entry to another project (stop the daemon)",
            "  sessions remove <id>...              delete smoke-test sessions (stop the daemon)",
            "  reembed                              rebuild all vectors with AGENT_BRAIN_EMBED (stop the daemon first)",
            "  invite [--ttl <minutes>]             print a code that lets one more host join this brain",
            "  join <url> <code> [--name n]         join the brain at <url> and use it from this machine",
            "  hosts [list]                         list the joined hosts",
            "  hosts revoke <name>                  shut a host out",
            "  hook                                 process one JSON hook request from stdin",
            "  serve                                run the HTTP API",
            "",
            "Common options: --project <id|path>, --cwd <dir>, --session <id>, --limit <n>, --json",
            "",
            "Environment: AGENT_BRAIN_ROOT, AGENT_BRAIN_URL, AGENT_BRAIN_EMBED=none|hash|openai|local,",
            "             AGENT_BRAIN_EMBED_URL, AGENT_BRAIN_EMBED_MODEL, AGENT_BRAIN_EMBED_DIM,",
            "             AGENT_BRAIN_LLM_URL, AGENT_BRAIN_LLM_MODEL",
        ]
        .join("\n")
    );
    std::process::exit(2);
}

fn parse_flags(args: &[String]) -> (Vec<String>, HashMap<String, String>) {
    let mut positional = Vec::new();
    let mut flags = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if let Some(key) = arg.strip_prefix("--") {
            if let Some(next) = args.get(index + 1)
                && !matches!(
                    key,
                    "standing" | "json" | "compact" | "apply" | "yes" | "no-service"
                )
                && !next.starts_with("--")
            {
                flags.insert(key.to_string(), next.clone());
                index += 2;
                continue;
            }
            flags.insert(key.to_string(), "true".to_string());
            index += 1;
        } else {
            positional.push(arg.clone());
            index += 1;
        }
    }
    (positional, flags)
}

fn list(value: Option<&String>) -> Vec<String> {
    value
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

/// Every value of a flag that may be given more than once.
fn repeated(args: &[String], name: &str) -> Vec<String> {
    let flag = format!("--{name}");
    args.windows(2)
        .filter(|pair| pair[0] == flag && !pair[1].starts_with("--"))
        .map(|pair| pair[1].clone())
        .collect()
}

/// The address other machines would reach this one at. Connecting a UDP socket
/// picks the outgoing interface without sending anything.
fn lan_address() -> Option<String> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    Some(socket.local_addr().ok()?.ip().to_string())
}

fn machine_name() -> Option<String> {
    let output = std::process::Command::new("hostname").output().ok()?;
    let name = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!name.is_empty()).then_some(name)
}

/// The daemon has its own working directory, so `.` is resolved here.
fn absolute(raw: &str) -> String {
    match std::fs::canonicalize(raw) {
        Ok(path) if raw.starts_with('.') => path.to_string_lossy().to_string(),
        _ => raw.to_string(),
    }
}

fn link_line(link: &ProjectLink) -> String {
    format!(
        "{} {} {}  ({} -> {})",
        link.from.name,
        link.relation.as_str(),
        link.to.name,
        link.from.id,
        link.to.id
    )
}

async fn open_api() -> Result<Api, ClientError> {
    if let Some(url) = agent_brain::util::env_text("AGENT_BRAIN_URL") {
        if agent_brain::client::is_plaintext_off_machine(&url) {
            return Err(ClientError::Http(format!(
                "AGENT_BRAIN_URL={url} would send memory over the network unencrypted; join that brain and use this machine's daemon"
            )));
        }
        return Ok(Api::http(&url));
    }
    if let Some(url) = agent_brain::client::find_daemon().await {
        return Ok(Api::http(&url));
    }
    Api::open_local(&default_root())
}

/// The store itself, for upkeep the daemon does not serve. It holds the store's
/// lock, so it has to be stopped first.
fn open_offline() -> Result<Brain, Box<dyn std::error::Error>> {
    let root = default_root();
    if !root.join("graph.rl").is_file() {
        return Err(format!("no brain at {}", root.display()).into());
    }
    Ok(Brain::open(BrainOptions::new(root))?)
}

async fn finish<T>(api: &mut Api, result: Result<T, ClientError>) -> Result<T, ClientError> {
    let closed = api.close().await;
    match (result, closed) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), _) => Err(error),
    }
}

async fn with_api<T>(
    action: impl AsyncFnOnce(&mut Api) -> Result<T, ClientError>,
) -> Result<T, Box<dyn std::error::Error>> {
    let mut api = open_api().await?;
    let result = action(&mut api).await;
    Ok(finish(&mut api, result).await?)
}

async fn run_hook(flags: &HashMap<String, String>) -> Result<(), Box<dyn std::error::Error>> {
    use agent_brain::client::find_daemon;
    use agent_brain::hook::{HookRequest, HookResponse, parse_request, spool_request};
    use tokio::io::AsyncReadExt;
    let mut input = String::new();
    tokio::io::stdin().read_to_string(&mut input).await?;
    let mut request: HookRequest = match parse_request(&input) {
        Ok(request) => request,
        Err(error) => {
            eprintln!("agent-brain hook: invalid hook request: {error}");
            std::process::exit(2);
        }
    };
    if let Some(value) = flags.get("event") {
        request.event = value.clone();
    }
    if let Some(value) = flags.get("agent") {
        request.agent = Some(value.clone());
    }
    if let Some(value) = flags.get("session") {
        request.session = Some(value.clone());
    }
    if let Some(value) = flags.get("cwd") {
        request.cwd = Some(value.clone());
    }
    if let Some(value) = flags.get("project") {
        request.project = Some(value.clone());
    }
    if let Some(value) = flags.get("prompt") {
        request.prompt = Some(value.clone());
    }
    let root = default_root();
    let mut response: Option<HookResponse> = None;
    let mut skip_local = false;
    if let Some(url) = find_daemon().await {
        let mut api = Api::http(&url);
        match api.hook(request.clone()).await {
            Ok(answer) => response = Some(answer),
            Err(agent_brain::client::ClientError::Http(message)) => {
                if message.contains("unknown hook event") {
                    return Err(agent_brain::client::ClientError::Http(message).into());
                }
                eprintln!("agent-brain hook: daemon rejected request: {message}");
                skip_local = true;
            }
            Err(_) => {}
        }
    }
    let local = if skip_local || response.is_some() {
        None
    } else {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
        loop {
            match Api::open_local(&root) {
                Ok(api) => break Some(api),
                Err(error)
                    if error.to_string().contains("storage locked")
                        && std::time::Instant::now() < deadline =>
                {
                    tokio::time::sleep(std::time::Duration::from_millis(35)).await;
                }
                Err(_) => break None,
            }
        }
    };
    if response.is_none()
        && let Some(mut api) = local
    {
        match api.hook(request.clone()).await {
            Ok(answer) => {
                let _ = api.close().await;
                response = Some(answer);
            }
            Err(error) => {
                let _ = api.close().await;
                if error.to_string().contains("unknown hook event") {
                    return Err(error.into());
                }
                eprintln!("agent-brain hook: {error}");
            }
        }
    }
    let response = match response {
        Some(response) => response,
        None => {
            let _ = spool_request(&root, &request);
            HookResponse {
                session: request.session.clone().unwrap_or_default(),
                event: request.event.clone(),
                ..Default::default()
            }
        }
    };
    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first() else {
        usage(None);
    };
    let (positional, flags) = parse_flags(&args[1..]);
    let project = flags.get("project").cloned();
    let cwd = flags.get("cwd").cloned();

    match command.as_str() {
        "invite" => {
            let minutes = match flags.get("ttl") {
                None => 10,
                Some(value) => value
                    .parse::<u64>()
                    .ok()
                    .filter(|minutes| *minutes > 0)
                    .unwrap_or_else(|| usage(Some("--ttl takes a number of minutes"))),
            };
            let lifetime = Duration::from_secs(minutes.saturating_mul(60));
            let code = secure::invite(&default_root(), lifetime)?;
            let port = env::var("AGENT_BRAIN_PORT").unwrap_or_else(|_| "4319".to_string());
            let address = lan_address().unwrap_or_else(|| "<this machine>".to_string());
            println!("On the host to add, within {minutes} minutes:\n");
            println!("  agent-brain join http://{address}:{port} {code}\n");
            let host = env::var("AGENT_BRAIN_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
            if host.starts_with("127.") || host == "localhost" || host == "::1" {
                println!(
                    "This brain only listens on {host}. Set AGENT_BRAIN_HOST=0.0.0.0 in its settings and restart it first."
                );
            }
        }
        "join" => {
            let [url, code] = positional.as_slice() else {
                usage(Some("join needs <url> <code>"));
            };
            let name = flags
                .get("name")
                .cloned()
                .or_else(machine_name)
                .ok_or("cannot tell this machine's name; pass --name")?;
            let root = default_root();
            // Checked first, so that a problem here does not spend the code.
            let settings = RemoteSettings::prepare(url.trim_end_matches('/'), &root)?;
            secure::client::join(&root, url, code, &name).await?;
            settings.save()?;
            println!(
                "joined as {name}; settings saved to {}",
                settings.env_file.display()
            );
            println!("Run `agent-brain setup` to start, or restart, this machine's daemon.");
        }
        "hosts" if positional.first().is_some_and(|action| action == "revoke") => {
            let [_, name] = positional.as_slice() else {
                usage(Some("hosts revoke needs <name>"));
            };
            if !secure::revoke(&default_root(), name)? {
                return Err(format!("no host named {name}").into());
            }
            println!("revoked {name}");
        }
        "hosts" if positional.first().is_none_or(|action| action == "list") => {
            for host in secure::hosts(&default_root())? {
                println!("{}  joined {}", host.name, host.added);
            }
        }
        "hosts" => usage(Some("hosts takes list or revoke <name>")),
        "serve" => {
            let port = env::var("AGENT_BRAIN_PORT")
                .ok()
                .and_then(|value| value.parse::<u16>().ok())
                .unwrap_or(4319);
            let host = env::var("AGENT_BRAIN_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
            server::serve(&host, port).await?;
        }
        "hook" => run_hook(&flags).await?,
        "setup" => {
            agent_brain::setup::run(agent_brain::setup::SetupOptions {
                yes: flags.contains_key("yes"),
                no_service: flags.contains_key("no-service"),
            })
            .await?;
        }
        "init" => {
            let stats = with_api(async |api| api.stats().await).await?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        "projects" if positional.first().is_some_and(|action| action == "merge") => {
            let [_, from, to] = positional.as_slice() else {
                usage(Some("projects merge needs <from> <to>"));
            };
            let (from, to) = (absolute(from), absolute(to));
            let merged = with_api(async |api| api.merge_projects(&from, &to).await).await?;
            println!("{}", serde_json::to_string_pretty(&merged)?);
        }
        "projects" if positional.first().is_some_and(|action| action == "links") => {
            for link in with_api(async |api| api.project_links().await).await? {
                println!("{}", link_line(&link));
            }
        }
        "projects" if positional.first().is_some_and(|action| action == "link") => {
            let [_, from, relation, to] = positional.as_slice() else {
                usage(Some("projects link needs <a> succeeds|part-of|related <b>"));
            };
            let relation: Relation = relation.parse()?;
            let (from, to) = (absolute(from), absolute(to));
            let link = with_api(async |api| api.link_projects(&from, relation, &to).await).await?;
            println!("{}", link_line(&link));
        }
        "projects" if positional.first().is_some_and(|action| action == "unlink") => {
            let [_, a, b] = positional.as_slice() else {
                usage(Some("projects unlink needs <a> <b>"));
            };
            let (a, b) = (absolute(a), absolute(b));
            let link = with_api(async |api| api.unlink_projects(&a, &b).await).await?;
            println!("removed: {}", link_line(&link));
        }
        "projects" => {
            let projects = with_api(async |api| api.projects().await).await?;
            println!("{}", serde_json::to_string_pretty(&projects)?);
        }
        "recall" => {
            let query = positional.join(" ");
            let input = RecallInput {
                query: if query.is_empty() { None } else { Some(query) },
                entities: list(flags.get("entities")),
                session: flags.get("session").cloned(),
                project: project.clone(),
                cwd: cwd.clone(),
                limit: flags
                    .get("limit")
                    .and_then(|value| value.parse::<usize>().ok())
                    .or(Some(6)),
                mode: flags.get("mode").map(|value| value.parse()).transpose()?,
            };
            let recall = with_api(async move |api| api.recall(input).await).await?;
            println!(
                "{}",
                if recall.block.is_empty() {
                    "(nothing recalled)"
                } else {
                    &recall.block
                }
            );
            if flags.get("json").map(String::as_str) == Some("true") {
                println!("{}", serde_json::to_string_pretty(&recall.pointers)?);
            }
        }
        "note" => {
            let text = positional.join(" ");
            let session = flags.get("session").cloned();
            if text.is_empty() || session.is_none() {
                usage(Some("note needs <text> --session <id>"));
            }
            let input = NoteInput {
                session_id: session.unwrap(),
                text,
                entities: list(flags.get("entities")),
                slot: flags.get("slot").cloned(),
                kind: flags.get("kind").cloned(),
                at: flags.get("at").cloned(),
                agent: flags.get("agent").cloned(),
                project: project.clone(),
                cwd: cwd.clone(),
                branch: flags.get("branch").cloned(),
                steps: repeated(&args[1..], "step"),
                caveats: repeated(&args[1..], "caveat"),
                standing: flags.contains_key("standing"),
                embedding: None,
            };
            let note = with_api(async |api| api.note(input).await).await?;
            println!("{}", serde_json::to_string_pretty(&note)?);
        }
        "standing" => {
            // Rules belong to a project, so default to the one this shell is in.
            let cwd = cwd.or_else(|| {
                let dir = env::current_dir().ok()?;
                Some(dir.to_string_lossy().to_string())
            });
            let action = positional.first().map_or("list", String::as_str);
            let id = positional.get(1);
            let standing = with_api(async |api| match (action, id) {
                ("list", _) => api.standing(project.as_deref(), cwd.as_deref()).await,
                ("add" | "remove", Some(id)) => {
                    api.set_standing(id, project.as_deref(), cwd.as_deref(), action == "add")
                        .await
                }
                _ => usage(Some("standing needs list, add <id> or remove <id>")),
            })
            .await?;
            if flags.contains_key("json") {
                println!("{}", serde_json::to_string_pretty(&standing)?);
            } else if standing.rules.is_empty() {
                println!("(no standing rules for {})", standing.project.name);
            } else {
                for rule in &standing.rules {
                    println!("{} [{}] {}", rule.id, rule.kind, rule.text);
                }
                if standing.omitted > 0 {
                    println!(
                        "(the last {} do not fit the session-start budget)",
                        standing.omitted
                    );
                }
            }
        }
        "retire" => {
            let id = positional
                .first()
                .unwrap_or_else(|| usage(Some("retire needs <id>")));
            let reason = flags.get("reason").map(String::as_str);
            let replacement = flags.get("replacement").map(String::as_str);
            let retired = with_api(async |api| api.retire(id, reason, replacement).await).await?;
            println!("{}", serde_json::to_string_pretty(&retired)?);
        }
        "reflect" => {
            let session = flags
                .get("session")
                .cloned()
                .unwrap_or_else(|| usage(Some("reflect needs --session <id>")));
            let input = ReflectInput {
                session_id: session,
                at: flags.get("at").cloned(),
                max_chars: flags
                    .get("max-chars")
                    .and_then(|value| value.parse::<usize>().ok()),
            };
            let reflection = with_api(async move |api| api.reflect(input).await).await?;
            println!("{}", serde_json::to_string_pretty(&reflection)?);
        }
        "search" => {
            let query = positional.join(" ");
            if query.is_empty() {
                usage(Some("search needs <query>"));
            }
            let limit = flags
                .get("limit")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(8);
            let session = flags.get("session").cloned();
            let project = project.clone();
            let hits =
                with_api(async move |api| api.search(&query, Some(limit), session, project).await)
                    .await?;
            for hit in &hits {
                println!("{}#{} [{}] {}", hit.session, hit.seq, hit.kind, hit.snippet);
            }
            if hits.is_empty() {
                println!("(no matches)");
            }
        }
        "read" => {
            let session = positional
                .first()
                .cloned()
                .unwrap_or_else(|| usage(Some("read needs <session> <from> <to>")));
            let from = positional
                .get(1)
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(0);
            let to = positional
                .get(2)
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(20);
            let events = with_api(async move |api| api.read(&session, from, to).await).await?;
            for event in &events {
                let turn = event
                    .turn
                    .filter(|turn| *turn != 0)
                    .map(|turn| format!(" t{turn}"))
                    .unwrap_or_default();
                let side = event
                    .side
                    .as_deref()
                    .filter(|side| !side.is_empty())
                    .map(|side| format!(" {side}"))
                    .unwrap_or_default();
                println!(
                    "#{} [{}{}{}] {}",
                    event.seq, event.kind, turn, side, event.text
                );
            }
        }
        "sessions" if positional.first().is_some_and(|action| action == "remove") => {
            if positional.len() < 2 {
                usage(Some("sessions remove needs <id>..."));
            }
            let mut brain = open_offline()?;
            for id in &positional[1..] {
                let events = brain.remove_session(id)?;
                println!("removed {id} ({events} events)");
            }
            brain.close()?;
        }
        "rehome" => {
            let (Some(id), Some(project)) = (positional.first(), project.as_deref()) else {
                usage(Some("rehome needs <id> --project <p>"));
            };
            let mut brain = open_offline()?;
            let target = brain.rehome(id, project)?;
            brain.close()?;
            println!("{id} now belongs to {}", target.id);
        }
        "compact" => {
            // Always local, like reembed. Stored vectors are compared, so the
            // embedder is only asked how similar a restatement is.
            let embedder = agent_brain::config::embedder_from_env()?;
            if embedder.is_none() {
                eprintln!("AGENT_BRAIN_EMBED is unset: only identical wording counts");
            }
            let apply = flags.contains_key("apply");
            let report = agent_brain::brain::compact(&default_root(), embedder, apply)?;
            if flags.contains_key("json") {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                for pair in &report.duplicates {
                    println!(
                        "[{} {} {:.3}]\n  - {} {}\n  + {} {}",
                        pair.project,
                        pair.kind,
                        pair.score.unwrap_or(f64::NAN),
                        pair.retired,
                        pair.retired_text,
                        pair.kept,
                        pair.kept_text
                    );
                }
                println!(
                    "{} restated entries {}",
                    report.duplicates.len(),
                    if apply { "retired" } else { "found (dry run)" }
                );
                if let Some(backup) = &report.backup {
                    println!("backup: {}", backup.display());
                }
            }
        }
        "sessions" => {
            let sessions = with_api(async |api| api.sessions().await).await?;
            for session in &sessions {
                let project = session
                    .project_name
                    .as_deref()
                    .or(session.project.as_deref())
                    .unwrap_or("general");
                let agent = session.agent.as_deref().unwrap_or("agent");
                let state = session
                    .summary
                    .as_deref()
                    .filter(|value| !value.is_empty())
                    .or(session
                        .ended_at
                        .as_deref()
                        .filter(|value| !value.is_empty()))
                    .unwrap_or("open");
                println!(
                    "{} · {} · {} · turns {} · {}",
                    session.id,
                    project,
                    agent,
                    session
                        .turns
                        .map(|turns| turns.to_string())
                        .unwrap_or_else(|| "?".into()),
                    state
                );
            }
        }
        "graph" => {
            let limit = flags
                .get("limit")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(200);
            let focus = flags
                .get("focus")
                .cloned()
                .unwrap_or_else(|| "knowledge".to_string());
            let project = project.clone();
            let graph =
                with_api(async move |api| api.graph(limit, &focus, project.as_deref()).await)
                    .await?;
            if flags.get("compact").map(String::as_str) == Some("true") {
                println!("{}", serde_json::to_string(&graph)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&graph)?);
            }
        }
        "stats" => {
            let stats = with_api(async |api| api.stats().await).await?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        "reembed" => {
            // Always local: this rewrites the store the daemon would be holding.
            let embedder = agent_brain::config::embedder_from_env()?
                .ok_or("reembed needs AGENT_BRAIN_EMBED set to an embedder")?;
            let report = agent_brain::brain::reembed(&default_root(), embedder).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        other => usage(Some(&format!("unknown command {other}"))),
    }
    Ok(())
}

fn main() {
    // Before the runtime starts any threads, so setting env vars is sound.
    agent_brain::config::load_env_file();
    tokio_main();
}

#[tokio::main]
async fn tokio_main() {
    if let Err(error) = run().await {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
