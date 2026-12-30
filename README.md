# agent-brain

Local memory for your coding agents. It records your sessions, learns each
project's conventions, commands and pitfalls from them, and gives the relevant
parts back when a new session or prompt starts.

**Works with:** Claude Code, Pi and OpenCode (v2).

**Stop making skills for local development.** No more stopping to "review the
last five sessions in this project and create a skill", no `learnings.md`, no
ADRs written only so an agent will read them. You work; the next session already
knows.

It is built for one person. You can share a brain between your own machines, but
it has no accounts, permissions or notion of a team.

Under the hood it is an immutable transcript log in SQLite FTS5, plus a
bitemporal belief graph in [Relate](https://github.com/relatedb/relate).

## Install

Linux (x86_64 and aarch64) and Windows (x86_64). The Claude Code hooks also need
Node.js.

On Linux:

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/hc-nolan/agent-brain/releases/latest/download/agent-brain-installer.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://github.com/hc-nolan/agent-brain/releases/latest/download/agent-brain-installer.ps1 | iex
```

This puts prebuilt `agent-brain` and `agent-brain-mcp` in `~/.cargo/bin` (Rust is
not needed). Then, in a new shell:

```bash
agent-brain setup
```

`setup` asks which models to use, installs the hooks for the harnesses it finds
and starts agent-brain in the background (a systemd user service on Linux, a
Startup entry on Windows). Run it again after an update or after installing
another harness; it keeps your settings.

To build from source instead, with Rust 1.99 or later:

```bash
cargo install --locked agent-brain
```

## Privacy

- Prompts, replies and tool output are stored verbatim and are not redacted. If a
  secret appears in a session, it is in the store.
- Reflection sends session text to `AGENT_BRAIN_LLM_URL`, and the `openai`
  embedder sends text to `AGENT_BRAIN_EMBED_URL`. Use local models if it must not
  leave your machine.
- The HTTP API has no authentication. Keep it on loopback.

## How it works

One machine (the **primary**) owns the brain at
`~/.local/share/agent-brain` (override with `AGENT_BRAIN_ROOT`). Other machines
can run a local **gateway** on `127.0.0.1:4319` with
`AGENT_BRAIN_REMOTE_URL` set to an SSH-forwarded port for the primary. The
gateway forwards every API request to the primary while it is reachable, and
falls back to its own local store when it is not. Locally captured sessions,
events and session ends are replayed to the primary when the connection
returns. The primary stays bound to loopback; the SSH tunnel does the
forwarding.

Sessions belong to a `Project` inferred from the working directory (git root,
then the nearest project manifest, else the directory itself) or passed
explicitly with `project` / `cwd`. `general` is the fallback. Derived beliefs
(`Fact`, `Procedure`, `Doctrine`) cite the `Episode` and `Session` they came
from; every session links to its project.

## More

[docs/reference.md](docs/reference.md) covers settings, several machines, standing
rules, projects, upkeep, the hooks, the HTTP API and development.

## License

[MIT](LICENSE)
