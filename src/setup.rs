//! `agent-brain setup`: the questions and steps between installing the binaries
//! and having a working brain. Safe to run again: settings, a service and links
//! that already exist are kept, and the hooks are brought up to this version.

use crate::embed::{
    EmbedError, Embedder, OpenAiEmbedderOptions, hashing_embedder, openai_embedder,
};
use crate::llm::{Llm, OpenAiLlmOptions, openai_llm};
use crate::store::Store;
use crate::workspace::default_root;
use std::error::Error;
use std::fs;
use std::io::{BufRead, IsTerminal, Write};
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(unix)]
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(unix)]
const SERVICE: &str = "agent-brain.service";
/// Word matching, as `AGENT_BRAIN_EMBED=hash` gives by default.
const HASH_DIM: usize = 256;

/// The adapters, carried in the binary so that setup needs no checkout.
const ADAPTERS: [(&str, &str); 4] = [
    (
        "claude/agent-brain-hook.mjs",
        include_str!("../integrations/claude/agent-brain-hook.mjs"),
    ),
    (
        "claude/install-hooks.mjs",
        include_str!("../integrations/claude/install-hooks.mjs"),
    ),
    (
        "pi/agent-brain/index.ts",
        include_str!("../integrations/pi/agent-brain/index.ts"),
    ),
    (
        "opencode/agent-brain/index.ts",
        include_str!("../integrations/opencode/agent-brain/index.ts"),
    ),
];

#[derive(Debug, Clone, Copy, Default)]
pub struct SetupOptions {
    /// Take every default instead of asking.
    pub yes: bool,
    /// Leave the systemd service alone.
    pub no_service: bool,
}

pub async fn run(options: SetupOptions) -> Result<()> {
    if !options.yes && !std::io::stdin().is_terminal() {
        return Err("setup asks questions; run it in a terminal, or pass --yes".into());
    }
    let home = crate::util::home_dir()
        .ok_or("cannot find the home directory (HOME or USERPROFILE is not set)")?;
    let bin = std::env::current_exe()?;
    let mut ask = Ask {
        input: std::io::stdin().lock(),
        yes: options.yes,
    };
    let env_file = home.join(".config").join("agent-brain").join("env");
    let mut failed = false;
    if !options.yes {
        restore_echo_on_interrupt();
    }

    println!("Model settings");
    if env_file.exists() {
        println!("  keeping {}", env_file.display());
    } else {
        let mut settings = ask_settings(&mut ask).await?;
        let root = std::path::absolute(default_root())?;
        // The service does not see this shell's AGENT_BRAIN_ROOT or XDG_DATA_HOME.
        if root != home.join(".local/share/agent-brain") {
            settings.root = Some(root.clone());
        }
        fit_store(&root, &settings, options, &mut ask).await?;
        write_settings(&env_file, &settings)?;
        println!("  saved to {}", env_file.display());
    }

    println!("\nHarnesses");
    let integrations = home
        .join(".local")
        .join("share")
        .join("agent-brain-integrations");
    write_adapters(&integrations)?;
    // A running program cannot be overwritten on Windows, so leave the installed
    // ones free for the next update and run from a copy.
    #[cfg(windows)]
    let bin = copy_binaries(&bin, &integrations.join("bin"))?;
    write_file(
        &integrations.join("binary"),
        &format!("{}\n", bin.display()),
        0o644,
    )?;
    let mut any = false;
    for harness in harnesses(&home) {
        if !harness.config.is_dir() {
            continue;
        }
        any = true;
        if !ask.confirm(&format!("Install the {} hooks?", harness.name), true)? {
            continue;
        }
        let done = match &harness.link {
            None => install_claude(&integrations, &bin),
            Some((link, target)) => install_link(link, &integrations.join(target)),
        };
        match done {
            Ok(()) => println!("  {}: installed", harness.name),
            Err(error) => {
                failed = true;
                eprintln!("  {}: {error}", harness.name);
            }
        }
    }
    if !any {
        println!(
            "  found none of Claude Code, Pi or OpenCode; run setup again after installing one"
        );
    }

    println!("\nService");
    if options.no_service {
        println!(
            "  skipped; start it yourself with:\n    {}",
            by_hand(&bin, &env_file)
        );
    } else if let Err(error) = start_service(&home, &bin, &env_file, &mut ask).await {
        failed = true;
        eprintln!("  {error}");
    }

    if let Some(advice) = client_advice(&health_url(&env_file)) {
        println!("\n{advice}");
    }

    if failed {
        return Err("setup is incomplete; fix the above and run it again".into());
    }
    println!("\nDone. Restart any open agent sessions, then work as usual.");
    Ok(())
}

/// Ctrl-C at the key prompt would otherwise leave the terminal silent.
#[cfg(unix)]
fn restore_echo_on_interrupt() {
    tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            stty("echo");
            println!();
            std::process::exit(130);
        }
    });
}

#[cfg(not(unix))]
fn restore_echo_on_interrupt() {}

#[cfg(unix)]
fn stty(mode: &str) {
    let _ = Command::new("stty")
        .arg(mode)
        .stderr(Stdio::null())
        .status();
}

struct Ask<R> {
    input: R,
    yes: bool,
}

impl<R: BufRead> Ask<R> {
    fn read(&mut self) -> Result<String> {
        std::io::stdout().flush()?;
        let mut line = String::new();
        if self.input.read_line(&mut line)? == 0 {
            return Err("setup was cancelled".into());
        }
        Ok(line.trim().to_string())
    }

    fn confirm(&mut self, question: &str, default: bool) -> Result<bool> {
        if self.yes {
            return Ok(default);
        }
        loop {
            print!("  {question} [{}] ", if default { "Y/n" } else { "y/N" });
            match self.read()?.to_lowercase().as_str() {
                "" => return Ok(default),
                "y" | "yes" => return Ok(true),
                "n" | "no" => return Ok(false),
                _ => {}
            }
        }
    }

    /// A value the environment file can hold unquoted, for both systemd and a shell.
    fn value(&mut self, question: &str) -> Result<String> {
        if self.yes {
            return Ok(String::new());
        }
        loop {
            print!("  {question}: ");
            let value = self.read()?;
            if value.chars().all(is_plain) {
                return Ok(value);
            }
            println!("  spaces, quotes and shell characters are not supported here");
        }
    }

    fn required(&mut self, question: &str) -> Result<String> {
        loop {
            let value = self.value(question)?;
            if !value.is_empty() {
                return Ok(value);
            }
        }
    }

    fn hidden(&mut self, question: &str) -> Result<String> {
        print!("  {question}: ");
        std::io::stdout().flush()?;
        #[cfg(unix)]
        {
            stty("-echo");
            let value = self.read();
            stty("echo");
            println!();
            value
        }
        #[cfg(not(unix))]
        {
            let value = rpassword::read_password()
                .map_err(|error| format!("cannot read the key: {error}"))?;
            Ok(value.trim().to_string())
        }
    }
}

fn is_plain(c: char) -> bool {
    c.is_ascii_alphanumeric() || "-._~:/?@%+=,[]".contains(c) || (cfg!(windows) && c == '\\')
}

/// Windows profile paths may contain spaces; nothing parses the env file by
/// whitespace, so an unquoted root with spaces is fine there.
fn is_root_plain(c: char) -> bool {
    is_plain(c) || (cfg!(windows) && c == ' ')
}

#[derive(Debug, Default)]
struct Settings {
    llm: Option<Endpoint>,
    embed: Option<(Endpoint, usize)>,
    /// Only when it is not the default.
    root: Option<PathBuf>,
}

impl Settings {
    fn embedder(&self) -> Result<Arc<dyn Embedder>> {
        Ok(match &self.embed {
            Some((endpoint, dim)) => Arc::new(embedder(endpoint, *dim)),
            None => Arc::new(hashing_embedder(HASH_DIM)?),
        })
    }
}

#[derive(Debug, Clone)]
struct Endpoint {
    url: String,
    model: String,
    key: String,
}

async fn ask_settings<R: BufRead>(ask: &mut Ask<R>) -> Result<Settings> {
    let mut settings = Settings::default();
    if ask.yes {
        println!("  no model endpoints; sessions are recorded but not learned from");
        return Ok(settings);
    }
    println!("  Learning from sessions needs an LLM behind an OpenAI-compatible API, hosted or");
    println!("  local. Session text is sent to it. Without one, sessions are only recorded.");
    while let Some(endpoint) = ask_endpoint(ask, "LLM", None)? {
        println!("  testing {}...", endpoint.model);
        let checked = check_llm(&endpoint).await;
        if keep(ask, &checked)? {
            settings.llm = Some(endpoint);
            break;
        }
    }
    println!("\n  An embedding model lets recall match meaning. Without one it matches wording.");
    while let Some(endpoint) = ask_endpoint(ask, "Embeddings", settings.llm.as_ref())? {
        println!("  testing {}...", endpoint.model);
        // The vector size is fixed when the store is made, so it cannot be a guess.
        match embed_dim(&endpoint).await {
            Ok(dim) => {
                println!("  ok, {dim} dimensions");
                settings.embed = Some((endpoint, dim));
                break;
            }
            Err(error) => println!("  that did not work: {error}"),
        }
    }
    Ok(settings)
}

fn ask_endpoint<R: BufRead>(
    ask: &mut Ask<R>,
    what: &str,
    known: Option<&Endpoint>,
) -> Result<Option<Endpoint>> {
    let url = ask.value(&format!(
        "{what} URL, such as http://127.0.0.1:11434/v1 (blank to skip)"
    ))?;
    if url.is_empty() {
        return Ok(None);
    }
    let model = ask.required(&format!("{what} model"))?;
    let key = match known {
        Some(known) if known.url == url => known.key.clone(),
        _ => ask.hidden(&format!("{what} API key (blank for none)"))?,
    };
    Ok(Some(Endpoint { url, model, key }))
}

fn keep<R: BufRead>(ask: &mut Ask<R>, checked: &Result<()>) -> Result<bool> {
    match checked {
        Ok(()) => {
            println!("  ok");
            Ok(true)
        }
        Err(error) => {
            println!("  that did not work: {error}");
            ask.confirm("Keep these settings anyway?", false)
        }
    }
}

fn key(endpoint: &Endpoint) -> Option<String> {
    Some(endpoint.key.clone()).filter(|key| !key.is_empty())
}

async fn check_llm(endpoint: &Endpoint) -> Result<()> {
    let llm = openai_llm(OpenAiLlmOptions {
        base_url: endpoint.url.clone(),
        api_key: key(endpoint),
        model: endpoint.model.clone(),
        headers: crate::config::gateway_headers(&endpoint.url, Default::default()),
        ..Default::default()
    });
    // Reflection asks for a JSON object, which not every server or model supports.
    let reply = llm
        .json(
            "Reply only with the JSON object {\"ok\": true}.",
            "Reply now.",
        )
        .await?;
    if !reply.is_object() {
        return Err("it did not reply with a JSON object, which reflection needs".into());
    }
    Ok(())
}

fn embedder(endpoint: &Endpoint, dim: usize) -> impl Embedder + use<> {
    openai_embedder(OpenAiEmbedderOptions {
        base_url: endpoint.url.clone(),
        api_key: key(endpoint),
        model: endpoint.model.clone(),
        dim,
        timeout_ms: Some(60_000),
        relevance_floor: None,
        query_prefix: None,
    })
}

async fn embed_dim(endpoint: &Endpoint) -> Result<usize> {
    // Asking for no dimensions makes the mismatch report the real number.
    match embedder(endpoint, 0).embed(&["hello".to_string()]).await {
        Err(EmbedError::Dim { got, .. }) if got > 0 => Ok(got),
        Err(error) => Err(error.into()),
        Ok(_) => Err("the endpoint returned no vector".into()),
    }
}

/// A store that already holds vectors only works with the embedder that made them,
/// so one that predates these settings has its vectors rebuilt.
async fn fit_store<R: BufRead>(
    root: &Path,
    settings: &Settings,
    options: SetupOptions,
    ask: &mut Ask<R>,
) -> Result<()> {
    let graph = root.join("graph.rl");
    if !graph.is_file() {
        return Ok(());
    }
    if !options.no_service {
        stop_service()?;
    }
    let dim = {
        let mut store = Store::open(&graph, None).map_err(|error| {
            format!(
                "cannot open the brain at {}; stop any running agent-brain first: {error}",
                root.display()
            )
        })?;
        store.embedding_dim()?
    };
    if dim.is_none() {
        return Ok(());
    }
    println!(
        "  {} already holds a brain with vectors from an earlier model.",
        root.display()
    );
    if options.yes {
        return Err("choose its models without --yes, or restore its settings".into());
    }
    if !ask.confirm("Rebuild them for this choice? A backup is kept.", true)? {
        return Err("nothing was saved".into());
    }
    let report = crate::brain::reembed(root, settings.embedder()?).await?;
    println!("  rebuilt; backup: {}", report.backup.display());
    Ok(())
}

fn write_settings(env_file: &Path, settings: &Settings) -> Result<()> {
    let dir = env_file.parent().ok_or("no configuration directory")?;
    fs::create_dir_all(dir)?;
    let mut lines = vec!["# agent-brain settings; docs/reference.md lists them all.".to_string()];
    let mut endpoint = |name: &str, endpoint: &Endpoint| -> Result<()> {
        lines.push(format!("AGENT_BRAIN_{name}_URL={}", endpoint.url));
        lines.push(format!("AGENT_BRAIN_{name}_MODEL={}", endpoint.model));
        if let Some(key) = key(endpoint) {
            let file = format!("{}-key", name.to_lowercase());
            write_file(&dir.join(&file), &format!("{key}\n"), 0o600)?;
            lines.push(format!(
                "AGENT_BRAIN_{name}_KEY_FILE=~/.config/agent-brain/{file}"
            ));
        }
        Ok(())
    };
    if let Some(llm) = &settings.llm {
        endpoint("LLM", llm)?;
    }
    if let Some((embed, _)) = &settings.embed {
        endpoint("EMBED", embed)?;
    }
    match &settings.embed {
        Some((_, dim)) => {
            lines.push("AGENT_BRAIN_EMBED=openai".into());
            lines.push(format!("AGENT_BRAIN_EMBED_DIM={dim}"));
        }
        None => lines.push("AGENT_BRAIN_EMBED=hash".into()),
    }
    if let Some(root) = &settings.root {
        let root = root.to_str().filter(|root| root.chars().all(is_root_plain));
        let root = root.ok_or("the brain's directory has spaces or special characters")?;
        lines.push(format!("AGENT_BRAIN_ROOT={root}"));
    }
    write_file(env_file, &(lines.join("\n") + "\n"), 0o600)
}

/// This machine's settings, changed to point its daemon at another brain.
pub struct RemoteSettings {
    pub env_file: PathBuf,
    text: String,
}

impl RemoteSettings {
    /// Other settings are kept. A new file gets the hashing embedder, so that
    /// setup asks for no models. `root` is where joining keeps its record.
    pub fn prepare(url: &str, root: &Path) -> Result<Self> {
        let home = crate::util::home_dir().ok_or("cannot find the home directory")?;
        let env_file = home.join(".config").join("agent-brain").join("env");
        let text = match fs::read_to_string(&env_file) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                "AGENT_BRAIN_EMBED=hash\n".to_string()
            }
            Err(error) => return Err(error.into()),
        };
        let root = std::path::absolute(root)?;
        let default = home.join(".local/share/agent-brain");
        Ok(Self {
            text: with_remote(&text, url, &root, &default)?,
            env_file,
        })
    }

    pub fn save(&self) -> Result<()> {
        write_file(&self.env_file, &self.text, 0o600)
    }
}

/// The service does not see a shell's `AGENT_BRAIN_ROOT` or `XDG_DATA_HOME`, so
/// a root other than the default is written down.
fn with_remote(text: &str, url: &str, root: &Path, default: &Path) -> Result<String> {
    let root_of = |line: &str| {
        line.trim()
            .strip_prefix("AGENT_BRAIN_ROOT=")
            .map(|value| value.trim().trim_matches(['"', '\'']).to_string())
    };
    // An empty value means unset, so such a line is dropped.
    let mut lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("AGENT_BRAIN_REMOTE_URL="))
        .filter(|line| root_of(line).is_none_or(|value| !value.is_empty()))
        .collect();
    let saved = lines.iter().filter_map(|line| root_of(line)).next_back();
    let root_line = match saved {
        Some(saved) if Path::new(&saved) != root => {
            return Err(format!(
                "the settings say AGENT_BRAIN_ROOT={saved}, but this shell keeps the brain in {}; make the two the same absolute path and try again",
                root.display()
            )
            .into());
        }
        // Writing it down would leave what the daemon has recorded behind.
        None if root != default && default.join("graph.rl").is_file() => {
            return Err(format!(
                "there is already a brain in {}; unset AGENT_BRAIN_ROOT and XDG_DATA_HOME and try again",
                default.display()
            )
            .into());
        }
        None if root != default => {
            let root = root.to_str().filter(|root| root.chars().all(is_root_plain));
            let root = root.ok_or("the brain's directory has spaces or special characters")?;
            Some(format!("AGENT_BRAIN_ROOT={root}"))
        }
        _ => None,
    };
    lines.extend(root_line.as_deref());
    let remote = format!("AGENT_BRAIN_REMOTE_URL={url}");
    lines.push(&remote);
    Ok(lines.join("\n") + "\n")
}

/// Replaces a file whole, so a hook firing now sees the old or the new one.
pub(crate) fn write_file(path: &Path, text: &str, mode: u32) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut name = path.as_os_str().to_owned();
    name.push(".new");
    let staged = PathBuf::from(name);
    let _ = fs::remove_file(&staged);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;
    options.open(&staged)?.write_all(text.as_bytes())?;
    crate::util::replace_file(&staged, path)?;
    Ok(())
}

fn write_adapters(integrations: &Path) -> Result<()> {
    for (name, text) in ADAPTERS {
        let path = integrations.join(name);
        if fs::read_to_string(&path).is_ok_and(|current| current == text) {
            continue;
        }
        write_file(&path, text, 0o644)?;
    }
    Ok(())
}

struct Harness {
    name: &'static str,
    /// Exists once the harness has been used on this machine.
    config: PathBuf,
    /// Where it looks for the adapter, and which one; Claude Code has an installer.
    link: Option<(PathBuf, &'static str)>,
}

fn harnesses(home: &Path) -> [Harness; 3] {
    let claude = crate::util::env_text("CLAUDE_CONFIG_DIR")
        .map_or_else(|| home.join(".claude"), PathBuf::from);
    let pi = home.join(".pi/agent");
    let opencode = crate::util::env_text("XDG_CONFIG_HOME")
        .map_or_else(|| home.join(".config"), PathBuf::from)
        .join("opencode");
    [
        Harness {
            name: "Claude Code",
            config: claude,
            link: None,
        },
        Harness {
            name: "Pi",
            link: Some((pi.join("extensions/agent-brain"), "pi/agent-brain")),
            config: pi,
        },
        Harness {
            name: "OpenCode",
            link: Some((opencode.join("plugins/agent-brain"), "opencode/agent-brain")),
            config: opencode,
        },
    ]
}

fn install_claude(integrations: &Path, bin: &Path) -> Result<()> {
    let mcp = bin.with_file_name(format!("agent-brain-mcp{}", std::env::consts::EXE_SUFFIX));
    if !mcp.is_file() {
        return Err(format!("{} is missing", mcp.display()).into());
    }
    let status = Command::new("node")
        .arg(integrations.join("claude/install-hooks.mjs"))
        .arg("--mcp-bin")
        .arg(mcp)
        .status()
        .map_err(|error| format!("cannot run node, which the hooks need: {error}"))?;
    if !status.success() {
        return Err("the hook installer failed".into());
    }
    Ok(())
}

#[cfg(unix)]
fn install_link(link: &Path, target: &Path) -> Result<()> {
    match fs::symlink_metadata(link) {
        Ok(found) if !found.is_symlink() => {
            return Err(format!("{} is not a link; left alone", link.display()).into());
        }
        Ok(_) if fs::read_link(link)? == target => return Ok(()),
        Ok(_) => fs::remove_file(link)?,
        Err(_) => {}
    }
    if let Some(dir) = link.parent() {
        fs::create_dir_all(dir)?;
    }
    symlink(target, link)?;
    Ok(())
}

/// Windows has no directory symlinks without elevation, so the adapters are copied.
#[cfg(not(unix))]
fn install_link(link: &Path, target: &Path) -> Result<()> {
    if let Some(found) = fs::symlink_metadata(link).ok()
        && !found.is_dir()
        && !found.is_symlink()
    {
        return Err(format!("{} is not a directory; left alone", link.display()).into());
    }
    if let Some(dir) = link.parent() {
        fs::create_dir_all(dir)?;
    }
    copy_dir(target, link)
}

#[cfg(not(unix))]
fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let path = entry.path();
        let dest = to.join(entry.file_name());
        if path.is_dir() {
            copy_dir(&path, &dest)?;
        } else if fs::read(&dest).ok() != Some(fs::read(&path)?) {
            let _ = fs::remove_file(&dest);
            fs::copy(&path, &dest)?;
        }
    }
    Ok(())
}

/// Copies agent-brain and its MCP server into `dir` and returns the copy to run.
#[cfg(windows)]
fn copy_binaries(bin: &Path, dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let copy = dir.join(bin.file_name().ok_or("the program has no file name")?);
    replace_binary(bin, &copy)?;
    let mcp = format!("agent-brain-mcp{}", std::env::consts::EXE_SUFFIX);
    let source = bin.with_file_name(&mcp);
    if source.is_file() {
        replace_binary(&source, &dir.join(mcp))?;
    }
    Ok(copy)
}

/// A running program cannot be overwritten or removed, but it can be renamed.
#[cfg(windows)]
fn replace_binary(from: &Path, to: &Path) -> Result<()> {
    let new = fs::read(from)?;
    if fs::read(to).is_ok_and(|current| current == new) {
        return Ok(());
    }
    if to.exists() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        fs::rename(to, to.with_extension(format!("{stamp}.old")))?;
    }
    fs::write(to, new)?;
    // Copies that are no longer running can go.
    if let Some(dir) = to.parent() {
        for entry in fs::read_dir(dir)?.flatten() {
            if entry.path().extension().is_some_and(|ext| ext == "old") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

/// Ends every `agent-brain serve`, so that the next one runs the current copy.
#[cfg(windows)]
fn stop_daemons() -> Result<()> {
    let script = format!(
        "Get-CimInstance Win32_Process -Filter \"Name='agent-brain.exe'\" | \
         Where-Object {{ $_.ProcessId -ne {} -and $_.CommandLine -match '\\sserve\\b' }} | \
         ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force; Wait-Process -Id $_.ProcessId -Timeout 10 -ErrorAction SilentlyContinue }}",
        std::process::id()
    );
    let status = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status()
        .map_err(|error| format!("cannot run powershell to restart the daemon: {error}"))?;
    if !status.success() {
        return Err("could not stop the running daemon".into());
    }
    Ok(())
}

#[cfg(unix)]
fn exec_start(bin: &Path) -> String {
    let bin = bin
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('%', "%%")
        .replace('$', "$$");
    format!("ExecStart=\"{bin}\" serve")
}

#[cfg(unix)]
fn unit(bin: &Path) -> String {
    let start = exec_start(bin);
    format!(
        "[Unit]\nDescription=agent-brain\n\n[Service]\nEnvironmentFile=%h/.config/agent-brain/env\n\
         {start}\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n"
    )
}

/// Points an existing unit at this binary, leaving the rest as its owner has it.
/// None when it already runs it.
#[cfg(unix)]
fn repointed(unit: &str, home: &Path, bin: &Path) -> Option<String> {
    let current = unit.lines().find(|line| line.starts_with("ExecStart="))?;
    let command = current.trim_start_matches("ExecStart=").replace('"', "");
    let command = command.replace("%h", &home.to_string_lossy());
    if command.trim() == format!("{} serve", bin.display()) {
        return None;
    }
    Some(unit.replacen(current, &exec_start(bin), 1))
}

#[cfg(unix)]
fn by_hand(bin: &Path, env_file: &Path) -> String {
    format!(
        "set -a; . {}; set +a; {} serve",
        env_file.display(),
        bin.display()
    )
}

#[cfg(windows)]
fn by_hand(bin: &Path, _env_file: &Path) -> String {
    format!("\"{}\" serve", bin.display())
}

/// The address the daemon will use, from the settings it is started with.
fn health_url(env_file: &Path) -> String {
    let text = fs::read_to_string(env_file).unwrap_or_default();
    let setting = |name: &str, default: &str| {
        text.lines()
            .filter_map(|line| line.trim().strip_prefix(name)?.strip_prefix('='))
            .next_back()
            .map(|value| value.trim().trim_matches(['"', '\'']).to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| default.to_string())
    };
    format!(
        "http://{}:{}/health",
        setting("AGENT_BRAIN_HOST", "127.0.0.1"),
        setting("AGENT_BRAIN_PORT", "4319")
    )
}

/// What to tell someone whose daemon is not where the hooks look by default.
fn client_advice(health_url: &str) -> Option<String> {
    let url = health_url.trim_end_matches("/health");
    let (host, port) = url.trim_start_matches("http://").rsplit_once(':')?;
    let local = host == "localhost" || host.starts_with("127.") || host == "::1";
    let every_interface = host == "0.0.0.0" || host == "::";
    if !local && !every_interface {
        return Some(format!(
            "The plain API answers loopback only, so nothing here can use a daemon bound to {host}. Set AGENT_BRAIN_HOST=0.0.0.0 and restart it."
        ));
    }
    let local_url = if every_interface {
        format!("http://127.0.0.1:{port}")
    } else {
        url.to_string()
    };
    (local_url != "http://127.0.0.1:4319").then(|| {
        format!(
            "The hooks look for the daemon on 127.0.0.1:4319. Set AGENT_BRAIN_URL={local_url} where your agents run."
        )
    })
}

async fn healthy(url: &str) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    else {
        return false;
    };
    match client.get(url).send().await {
        Ok(response) => response
            .json::<serde_json::Value>()
            .await
            .is_ok_and(|health| health["ok"] == true && health["root"].is_string()),
        Err(_) => false,
    }
}

#[cfg(unix)]
fn systemctl(args: &[&str]) -> Result<()> {
    let output = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "systemctl --user {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    )
    .into())
}

#[cfg(unix)]
fn service_active() -> bool {
    systemctl(&["is-active", "--quiet", SERVICE]).is_ok()
}

/// Stops the daemon before a store rebuild, where there is a service to stop.
#[cfg(unix)]
fn stop_service() -> Result<()> {
    if service_active() {
        systemctl(&["stop", SERVICE])?;
    }
    Ok(())
}

/// The store's own lock reports a running daemon on Windows when it blocks a rebuild.
#[cfg(windows)]
fn stop_service() -> Result<()> {
    Ok(())
}

#[cfg(unix)]
async fn start_service<R: BufRead>(
    home: &Path,
    bin: &Path,
    env_file: &Path,
    ask: &mut Ask<R>,
) -> Result<()> {
    let url = health_url(env_file);
    let by_hand = by_hand(bin, env_file);
    if healthy(&url).await && !service_active() {
        println!("  agent-brain is already running, but not as {SERVICE}. Restart it to pick up");
        println!("  this version and these settings, or stop it and run setup again.");
        return Ok(());
    }
    if systemctl(&["show-environment"]).is_err() {
        println!("  no systemd user session here; start it yourself with:\n    {by_hand}");
        return Ok(());
    }
    let file = home.join(".config/systemd/user").join(SERVICE);
    if file.exists() {
        if let Some(text) = repointed(&fs::read_to_string(&file)?, home, bin) {
            println!("  {} runs another agent-brain.", file.display());
            if ask.confirm(&format!("Switch it to {}?", bin.display()), true)? {
                write_file(&file, &text, 0o644)?;
            }
        }
    } else {
        if !ask.confirm("Run agent-brain in the background with systemd?", true)? {
            println!("  start it yourself with:\n    {by_hand}");
            return Ok(());
        }
        write_file(&file, &unit(bin), 0o644)?;
    }
    systemctl(&["daemon-reload"])?;
    systemctl(&["enable", SERVICE])?;
    systemctl(&["restart", SERVICE])?;
    for _ in 0..40 {
        if healthy(&url).await {
            println!("  running");
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    Err("the service did not come up; see: journalctl --user -u agent-brain".into())
}

/// Windows gets a launcher in the Startup folder; wscript starts it hidden at logon.
#[cfg(windows)]
fn launcher_path(home: &Path) -> PathBuf {
    home.join("AppData")
        .join("Roaming")
        .join("Microsoft")
        .join("Windows")
        .join("Start Menu")
        .join("Programs")
        .join("Startup")
        .join("agent-brain.vbs")
}

#[cfg(windows)]
fn launcher_text(bin: &Path) -> String {
    let bin = bin.display().to_string().replace('"', "\"\"");
    format!(
        "Set shell = CreateObject(\"WScript.Shell\")\r\nshell.Run \"\"\"{bin}\"\" serve\", 0, False\r\n"
    )
}

#[cfg(windows)]
async fn start_service<R: BufRead>(
    home: &Path,
    bin: &Path,
    env_file: &Path,
    ask: &mut Ask<R>,
) -> Result<()> {
    let url = health_url(env_file);
    let launcher = launcher_path(home);
    let text = launcher_text(bin);
    match fs::read_to_string(&launcher) {
        Ok(current) if current == text => {}
        Ok(_) => {
            println!("  {} runs another agent-brain.", launcher.display());
            if !ask.confirm(&format!("Switch it to {}?", bin.display()), true)? {
                println!("  left alone.");
                return Ok(());
            }
            write_file(&launcher, &text, 0o644)?;
        }
        Err(_) => {
            if !ask.confirm(
                "Run agent-brain in the background whenever you log in?",
                true,
            )? {
                println!("  start it yourself with:\n    {}", by_hand(bin, env_file));
                return Ok(());
            }
            write_file(&launcher, &text, 0o644)?;
        }
    }
    stop_daemons()?;
    let started = Command::new("wscript")
        .args(["//B", "//Nologo"])
        .arg(&launcher)
        .status()
        .map_err(|error| format!("cannot run wscript to start the daemon: {error}"))?;
    if !started.success() {
        return Err("wscript refused to start the daemon".into());
    }
    for _ in 0..40 {
        if healthy(&url).await {
            println!("  running");
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    Err(
        "the daemon did not come up; check ~/.config/agent-brain/env and run the by-hand command"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::TempDir;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn answers(text: &str) -> Ask<&[u8]> {
        Ask {
            input: text.as_bytes(),
            yes: false,
        }
    }

    #[cfg(windows)]
    #[test]
    fn replaces_a_program_that_is_running() {
        let dir = TempDir::new("setup-replace");
        let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32");
        let running = dir.path().join("running.exe");
        fs::copy(system.join("PING.EXE"), &running).unwrap();
        let mut child = Command::new(&running)
            .args(["-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let next = dir.path().join("next.exe");
        fs::write(&next, "next version").unwrap();
        let replaced = replace_binary(&next, &running);
        child.kill().unwrap();
        child.wait().unwrap();
        replaced.unwrap();
        assert_eq!(fs::read_to_string(&running).unwrap(), "next version");
    }

    #[test]
    fn asks_again_for_values_the_environment_file_cannot_hold() {
        let mut ask = answers("two words\n$(id)\nqwen3:4b\n");
        assert_eq!(ask.value("model").unwrap(), "qwen3:4b");
        assert!(ask.value("model").is_err(), "end of input cancels");
        assert!(!answers("what\nN\n").confirm("sure?", true).unwrap());
    }

    #[test]
    fn settings_keep_keys_out_of_the_environment_file() {
        let dir = TempDir::new("setup-settings");
        let env_file = dir.path().join("agent-brain/env");
        let endpoint = Endpoint {
            url: "http://localhost/v1".into(),
            model: "m".into(),
            key: "hunter2".into(),
        };
        let settings = Settings {
            llm: Some(endpoint.clone()),
            embed: Some((endpoint, 768)),
            root: Some("/data/brain".into()),
        };
        write_settings(&env_file, &settings).unwrap();
        let text = fs::read_to_string(&env_file).unwrap();
        assert!(!text.contains("hunter2"));
        assert!(text.contains("AGENT_BRAIN_LLM_KEY_FILE=~/.config/agent-brain/llm-key\n"));
        assert!(text.contains("AGENT_BRAIN_EMBED=openai\nAGENT_BRAIN_EMBED_DIM=768\n"));
        assert!(text.contains("AGENT_BRAIN_ROOT=/data/brain\n"));
        let key = env_file.with_file_name("llm-key");
        assert_eq!(fs::read_to_string(&key).unwrap(), "hunter2\n");
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&key).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn links_are_repointed_but_directories_are_left_alone() {
        let dir = TempDir::new("setup-links");
        let (link, target) = (dir.path().join("x/link"), dir.path().join("target"));
        install_link(&link, Path::new("/elsewhere")).unwrap();
        install_link(&link, &target).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), target);
        let real = dir.path().join("real");
        fs::create_dir(&real).unwrap();
        assert!(install_link(&real, &target).is_err());
        assert!(real.is_dir());
    }

    #[cfg(windows)]
    #[test]
    fn adapters_are_copied_over_but_files_are_left_alone() {
        let dir = TempDir::new("setup-links");
        let (link, target) = (dir.path().join("x/link"), dir.path().join("target"));
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("index.ts"), "one").unwrap();
        install_link(&link, &target).unwrap();
        assert_eq!(fs::read_to_string(link.join("index.ts")).unwrap(), "one");
        fs::write(target.join("index.ts"), "two").unwrap();
        install_link(&link, &target).unwrap();
        assert_eq!(fs::read_to_string(link.join("index.ts")).unwrap(), "two");
        let real = dir.path().join("real");
        fs::write(&real, "x").unwrap();
        assert!(install_link(&real, &target).is_err());
        assert!(real.is_file());
    }

    #[cfg(windows)]
    #[test]
    fn the_launcher_runs_this_binary_hidden() {
        let home = Path::new(r"C:\Users\u");
        let bin = Path::new(r"C:\Users\u\.cargo\bin\agent-brain.exe");
        assert_eq!(
            launcher_path(home),
            home.join(
                "AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup/agent-brain.vbs"
            )
        );
        let text = launcher_text(bin);
        assert!(
            text.contains(
                r#"shell.Run """C:\Users\u\.cargo\bin\agent-brain.exe"" serve", 0, False"#
            ),
            "{text}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_existing_unit_only_changes_which_binary_it_runs() {
        let (home, bin) = (
            Path::new("/home/u"),
            Path::new("/home/u/.local/bin/agent-brain"),
        );
        let unit = "[Service]\nNice=5\nExecStart=%h/.local/bin/agent-brain serve\n";
        assert_eq!(repointed(unit, home, bin), None);
        assert_eq!(repointed(&super::unit(bin), home, bin), None);
        let moved = repointed(unit, home, Path::new("/opt/agent-brain")).unwrap();
        assert_eq!(
            moved,
            "[Service]\nNice=5\nExecStart=\"/opt/agent-brain\" serve\n"
        );
    }

    #[tokio::test]
    async fn a_store_with_vectors_is_rebuilt_only_when_agreed() {
        let dir = TempDir::new("setup-store");
        let graph = dir.path().join("graph.rl");
        drop(Store::open(&graph, Some(3)).unwrap());
        let dim = || Store::open(&graph, None).unwrap().embedding_dim().unwrap();
        let settings = Settings::default();
        let options = |yes| SetupOptions {
            yes,
            no_service: true,
        };
        for (yes, answer) in [(true, ""), (false, "n\n")] {
            let mut ask = answers(answer);
            let fitted = fit_store(dir.path(), &settings, options(yes), &mut ask).await;
            assert!(fitted.is_err());
            assert_eq!(dim(), Some(3));
        }
        fit_store(dir.path(), &settings, options(false), &mut answers("y\n"))
            .await
            .unwrap();
        assert_eq!(dim(), Some(HASH_DIM as i64));
    }

    #[test]
    fn joining_writes_down_a_root_the_service_would_not_find() {
        let default = Path::new("/home/a/.local/share/agent-brain");
        let text = "AGENT_BRAIN_EMBED=hash\nAGENT_BRAIN_REMOTE_URL=http://old\n";
        assert_eq!(
            with_remote(text, "http://new", default, default).unwrap(),
            "AGENT_BRAIN_EMBED=hash\nAGENT_BRAIN_REMOTE_URL=http://new\n"
        );
        let other = Path::new("/data/agent-brain");
        let moved = with_remote(text, "http://new", other, default).unwrap();
        assert!(moved.contains("AGENT_BRAIN_ROOT=/data/agent-brain\n"));
        assert_eq!(
            with_remote(&moved, "http://new", other, default).unwrap(),
            moved
        );
        assert!(with_remote(&moved, "http://new", default, default).is_err());
        let empty = with_remote("AGENT_BRAIN_ROOT=\n", "http://new", other, default).unwrap();
        assert!(empty.starts_with("AGENT_BRAIN_ROOT=/data/agent-brain\n"));
        let used = crate::test_util::TempDir::new("used-root");
        std::fs::write(used.path().join("graph.rl"), "").unwrap();
        assert!(with_remote(text, "http://new", other, used.path()).is_err());
    }

    #[test]
    fn a_daemon_clients_cannot_reach_is_pointed_out() {
        assert_eq!(client_advice("http://127.0.0.1:4319/health"), None);
        assert_eq!(client_advice("http://0.0.0.0:4319/health"), None);
        assert_eq!(client_advice("http://:::4319/health"), None);
        let moved = client_advice("http://0.0.0.0:4400/health").unwrap();
        assert!(moved.contains("AGENT_BRAIN_URL=http://127.0.0.1:4400"));
        let pinned = client_advice("http://192.168.1.5:4319/health").unwrap();
        assert!(pinned.contains("AGENT_BRAIN_HOST=0.0.0.0"));
    }

    #[test]
    fn health_url_follows_the_settings() {
        let dir = TempDir::new("setup-health");
        let env_file = dir.path().join("env");
        assert_eq!(health_url(&env_file), "http://127.0.0.1:4319/health");
        fs::write(
            &env_file,
            "# AGENT_BRAIN_PORT=1\nAGENT_BRAIN_PORT=\"4400\"\n",
        )
        .unwrap();
        assert_eq!(health_url(&env_file), "http://127.0.0.1:4400/health");
    }
}
