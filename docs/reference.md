# Reference

## Environment

The CLI, HTTP server and MCP server read the same `AGENT_BRAIN_*` variables.
`~/.config/agent-brain/env` is loaded at startup on every platform and fills
in any `AGENT_BRAIN_*` variable that is not already set; on Linux systemd also
loads it through `EnvironmentFile=`.

| Variable | Meaning |
| --- | --- |
| `AGENT_BRAIN_ROOT` | directory holding `graph.rl` and `transcripts.sqlite` (default `~/.local/share/agent-brain`) |
| `AGENT_BRAIN_HOST` / `AGENT_BRAIN_PORT` | HTTP bind address (default `127.0.0.1:4319`) |
| `AGENT_BRAIN_EMBED` | `none` \| `hash` \| `openai` \| `local` (local currently warns and falls back to hashing) |
| `AGENT_BRAIN_EMBED_URL` / `_MODEL` / `_DIM` / `_KEY` | OpenAI-compatible embeddings endpoint (`_KEY_FILE` / `_KEY_JSON` also work) |
| `AGENT_BRAIN_EMBED_FLOOR` | `openai` only: minimum vector score (0–1, unrelated text is at least ~0.5) for a fact or procedure to be recalled; default `0.65`, `0.72` suits `bge-m3`, `0.80` suits `qwen3-embedding:4b` with a query prefix (check with `scripts/eval-floor.py`) |
| `AGENT_BRAIN_EMBED_QUERY_PREFIX` | `openai` only: text prepended to recall queries and never to stored facts or procedures, for instruction-aware models; `\n` and `\t` are unescaped |
| `AGENT_BRAIN_LLM_URL` / `_MODEL` / `_KEY` | any OpenAI-compatible endpoint for `reflect` |
| `AGENT_BRAIN_LLM_KEY_FILE` / `_JSON` | secret from a file or JSON path instead of an env var |
| `AGENT_BRAIN_LLM_TEMPERATURE` | optional sampling temperature (default `0`) |
| `AGENT_BRAIN_LLM_MAX_TOKENS` | optional limit on the length of a reflection reply |
| `AGENT_BRAIN_LLM_REASONING` | optional `reasoning_effort` for reflection |
| `AGENT_BRAIN_LLM_HEADERS` | optional JSON object of extra request headers |
| `AGENT_BRAIN_LOG_REQUESTS` | set to `1` to log HTTP requests to stderr |
| `AGENT_BRAIN_URL` | when set, the CLI and MCP server act as clients of a running daemon; otherwise the CLI and MCP server auto-detect a daemon on `127.0.0.1:4319` and fall back to the local store |
| `AGENT_BRAIN_REMOTE_URL` | gateway mode for `agent-brain serve`: forward requests to this remote daemon while its `/health` is reachable, otherwise serve locally and sync captured transcripts back when it returns; `agent-brain join` sets it, and a joined machine encrypts what it forwards |
| `AGENT_BRAIN_SESSION` | MCP server default session |

## Multiple machines

One machine's daemon holds the brain; the others join it and run their daemon as
a gateway in front of it. Traffic between them is encrypted and authenticated
over plain HTTP, so it needs no TLS and no tunnel.

On the primary, set `AGENT_BRAIN_HOST=0.0.0.0` in `~/.config/agent-brain/env`,
restart the daemon, and make a code:

```bash
agent-brain invite          # one host, once, within 10 minutes (--ttl <minutes>)
```

On the machine being added, run the command it prints, then set up the daemon:

```bash
agent-brain join http://192.168.1.10:4319 ab1...
agent-brain setup           # or restart the daemon if it is already set up
```

A machine that already recorded sessions of its own sends them to the primary
after joining. Hooks, CLI, MCP and the Herdr mod there keep pointing at
`127.0.0.1:4319`.

```bash
agent-brain hosts                   # on the primary
agent-brain hosts revoke <name>     # takes effect on the host's next request
```

While the primary cannot be reached, or has revoked the host, the gateway answers
from its local fallback store (and the `/health` JSON reports `gateway: true`,
the cached `remoteReachable` state and `pendingSync`). Once it takes requests
again, the worker replays sessions, events, session ends and pending encode
requests to it, then resumes forwarding. Graph changes made directly against the
fallback store while offline remain local; the primary performs the LLM
reflection after the transcripts are replayed.

To reach the brain from a browser on another machine, join that machine and open
its own `127.0.0.1:4319`.

### How joining is protected

Each side has a Noise keypair, and requests travel in `Noise_IK_25519_ChaChaPoly_BLAKE2s`
sessions over `POST /v1/secure`. The invite code carries a fingerprint of the
primary's key, so a host cannot be led to an impostor, and a single-use secret
that admits it. The primary stores each host's public key only.

Someone on the network can still see which machines talk, when and how much, and
can block them. An invite code works for whoever uses it first: pass it over a
channel you trust, and if `join` says it has been used, check `hosts`. The key
files (`server-key.json` on the primary, `join.json` on a host, both in
`AGENT_BRAIN_ROOT`) are owner-only; whoever copies `join.json` has that host's
access until you revoke it.

### SSH tunnel instead

A host can reach a loopback-only primary through SSH, without joining:

```bash
ssh -N -T -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:4320:127.0.0.1:4319 primary-host

# ~/.config/agent-brain/env on the secondary
AGENT_BRAIN_EMBED=hash
AGENT_BRAIN_REMOTE_URL=http://127.0.0.1:4320
```

Write that file before running `agent-brain setup` there, and setup will use it.

### Updating every machine

`scripts/deploy.sh` updates several Linux hosts over SSH. It is optional, and
expects each host to have been set up once with the binaries in `~/.local/bin`
(`cargo install` with `--root ~/.local`, then `agent-brain setup`). List the hosts in
`~/.config/agent-brain/deploy-hosts`, primary first; `here` is the machine you
run it from:

```
primary-host
here
laptop
```

```bash
just deploy --check   # read-only: what each host runs, compared with origin/main
just deploy           # run the checks, build once, update every host that is behind
```

Run it from a clean, up-to-date `main`. On each host it backs up the binaries and
store to `~/.local/share/agent-brain-backups/deploy-*` (the last three are kept),
swaps the binaries, restarts the service and checks `/health`. If the new build
does not come up, the old binaries are restored and the rollout stops; the store
is never restored automatically.

Hooks and plugins are installed to `~/.local/share/agent-brain-integrations`, so
they do not depend on a checkout. An unreachable host is skipped; run
`just deploy` again when it is back.

## Changing embedder

A store's vector indexes are fixed to one embedder's dimension, so changing
`AGENT_BRAIN_EMBED*` on an existing store needs a re-embed. Stop the daemon, set
the new `AGENT_BRAIN_EMBED*` values, then:

```sh
agent-brain reembed
```

It computes every vector before writing, and copies the graph to
`graph.rl.bak-<timestamp>` first. To undo, restore that file and the old settings.

## Standing rules and retiring

A standing rule is a fact, procedure or doctrine that a project's sessions
always start with, so the project does not need an instruction file for it:

```bash
agent-brain note "Run just check before a PR" --session s1 --standing
agent-brain standing                 # this project's rules
agent-brain standing add <id>        # mark an existing entry
agent-brain standing remove <id>
agent-brain retire <id> --reason "no such crate" --replacement <id>
agent-brain note "Release the service" --session s1 --kind procedure \
  --step "just check" --step "just release" --caveat "never on a Friday"
```

`<id>` may also be the `session#seq` citation shown on a `[MEMORY]` line.

Rules share a budget of about 600 tokens; `standing` reports any that did not
fit. A retired entry keeps its history but is never recalled.

## Projects

A fact, procedure or doctrine belongs to the project named when it was written
(`--project`, or the working directory), and otherwise to its session's.

A working directory resolves to its repository or manifest directory. Git
worktrees (including deleted `<repo>.wt/<name>` ones) and submodules count as
the checkout they belong to. Temp directories, home, and unmarked directories
under home or removable media are `general`; an explicit path is taken as given.
A `general` session moves, with what it taught, once the directory it started in
becomes a repository or gets a manifest.

```sh
agent-brain projects
agent-brain projects merge <from> <to>   # sessions, knowledge, standing rules and links
agent-brain projects link <a> succeeds <b>   # or: part-of, related
agent-brain projects links
agent-brain projects unlink <a> <b>
```

Recall for a project also draws on the facts, procedures and doctrines of the
projects it is linked to, one step away. They rank below the project's own at
equal similarity and are labelled, as in `- fact [predecessor old-app, may be
outdated]: ...`. `succeeds` works one way: the successor sees its predecessor.
`part-of` and `related` work both ways. Standing rules, transcripts and episodes
stay with their project. Two projects have one relation; linking them again
replaces it.

## Upkeep

These open the store directly, so stop the daemon first and run them with its
environment (compaction needs `AGENT_BRAIN_EMBED` to compare meaning; without it
only identical wording counts).

```sh
agent-brain compact                      # list restated facts, procedures, doctrines
agent-brain compact --apply              # back up graph.rl, then retire them
agent-brain rehome <id> --project <p>    # an entry filed under the wrong project
agent-brain sessions remove <id>...      # smoke-test sessions; refused if anything was learned
```

Compaction works within one project. Each retired entry points at the one that
replaces it, and a standing rule is kept over an entry restating it. Read the dry
run before applying. The backup covers `graph.rl` only; copy
`transcripts.sqlite*` too before removing sessions.

## Agent hooks

Capture and recall are automatic once an agent's hook adapter is installed.
Each hook sends a small JSON request to `agent-brain hook` (or directly to a
running daemon's `POST /v1/hook`):

- `session` registers the agent session and its project, and returns the
  project's standing rules as a `[PROJECT RULES]` block. Recall does not repeat
  them in that session.
- `prompt` recalls project-first memory and returns a `[MEMORY]` block, then
  records the user's prompt verbatim. With an embedder configured the block holds
  facts, procedures and doctrines only; `recall` and `search` also cover the
  transcript log.
- `events` appends assistant/tool transcript events. Pi child processes spawned by
  `pi-subagents` tag their events `side = "subagent"` and never queue reflection.
- `stop` captures the turn end without queuing reflection; `end` closes the
  session and queues one when new `user`/`assistant`/`tool` events arrived since
  the last reflection. Use `encode` to request a mid-session reflection
  explicitly. The daemon worker drains the queue when an LLM is configured.
- A session whose end never arrives, such as one in a closed terminal window, is
  queued by the daemon after 30 minutes without events, looking back 14 days. It
  is reflected on again if it goes on.
- Reflection also sees the project's related knowledge from earlier sessions, and
  may retire up to 8 entries that the session showed to be outdated. It never
  retires a standing rule.
- Hooks never wait for an LLM. If no daemon is reachable, the hook opens the
  local store directly; if that store is busy it retries and falls back to a
  durable `hook-spool.jsonl` file that the next local hook or daemon tick drains.

`agent-brain setup` installs the adapters to
`~/.local/share/agent-brain-integrations` and points each harness at them. On
Linux the daemon runs as a systemd user service. On Windows it gets a launcher
in the user's Startup folder that runs it hidden through `wscript` at logon
(a crash stops it until the next logon, or until you run it again); the
adapters are copied rather than symlinked. Windows also cannot overwrite a
running program, so `setup` runs the daemon, hooks and MCP server from copies in
that folder and restarts the daemon. Run `setup` after each update; open agent
sessions keep the old copy until they are restarted. The
Herdr graph mod is separate:
[agent-brain-graph](https://github.com/hc-nolan/herdr-mods/tree/main/agent-brain-graph)
in herdr-mods.

Set `AGENT_BRAIN_BIN` to override the `agent-brain` executable used by the
adapters. Run `agent-brain serve` for background reflection (with
`AGENT_BRAIN_LLM_*` set); without a daemon, hooks still capture and recall from
the local store.

## HTTP API

The plain API asks for no credentials and is only for the machine the daemon runs
on. Other addresses, including containers, get `403` for everything but
`/health` (which tells them only `{"ok": true}`) and the encrypted endpoint, and
have to [join](#multiple-machines). To let local programs in while listening on
the network, bind `0.0.0.0` rather than one address and point them at
`127.0.0.1`.

Anyone with access to the machine, or a tunnel into it, can read and write the
brain. Web pages are kept out: a request arriving over loopback must be addressed
to `localhost` or a loopback address, and a request with an `Origin` other than
the daemon's own is refused. A reverse proxy on the same machine has to send a
local `Host`.

`GET /health`, `GET /v1/projects`, `GET /v1/graph`, `GET /v1/stats`,
`GET /v1/sessions`, `GET /v1/read`, `GET /v1/node`, and the POST actions
`hook`, `session`, `events`, `episode`, `recall`, `note`, `reflect`, `end`,
`search`, `standing`, `retire` under `/v1/<action>`, `projects/merge` and
`projects/unlink` (`{"from", "to"}`), and `projects/link`
(`{"from", "relation", "to"}`). `GET /v1/projects` also returns the `links`, and
`GET /v1/standing` lists a project's rules.

The MCP server offers `agent_brain_recall`, `note`, `read`, `retire`,
`standing`, `reflect`, `search` and `stats`.

MCP client config:

```json
{
  "mcpServers": {
    "agent-brain": {
      "command": "agent-brain-mcp"
    }
  }
}
```

## Development

```bash
just check   # formatting, clippy and all tests; CI runs the same
just bench   # recall against transcript search, see ../bench/README.md
```

### Layout

| Path | Role |
| --- | --- |
| `src/transcripts.rs` | L2: append-only event log, FTS5 search, verbatim windows |
| `src/schema.rs` | Graph schema and Cypher statements for Relate |
| `src/store.rs` | Relate wrapper: open, query, write, stats, checkpoint |
| `src/workspace.rs` | Project resolution and the single local store root |
| `src/brain.rs` | Brain types, sessions and shared helpers |
| `src/brain/recall.rs` | Recall fusion, project scoping and vector search |
| `src/brain/write.rs` | Episode writes and notes |
| `src/brain/reflect.rs` | Reflection extraction, procedures, doctrines, facts |
| `src/brain/graph.rs` | Graph, project and provenance reads |
| `src/brain/relations.rs` | Links between projects, and which ones recall follows |
| `src/brain/maintain.rs` | Compacting restated knowledge, rehoming entries, removing test sessions |
| `src/brain/reembed.rs` | Re-embedding a store with a new embedder |
| `src/brain/digest.rs` | Transcript digest for reflection |
| `src/curate.rs` | Standing project rules, retiring entries, near-duplicate checks |
| `src/json.rs` | Shared JSON row accessors and lenient field deserializers |
| `src/text.rs` | Shared text shaping helpers |
| `src/util.rs` | Shared time, environment and sequence helpers |
| `src/embed.rs` | Hashing and OpenAI-compatible embedders |
| `src/llm.rs` | OpenAI-compatible LLM client and test fake |
| `src/config.rs` | `AGENT_BRAIN_*` configuration and key files |
| `src/client.rs` | Local brain facade and HTTP client |
| `src/server.rs` | Axum JSON API and background encode/spool worker |
| `src/secure.rs`, `src/secure/` | Invites, joined hosts and the encrypted channel |
| `src/setup.rs` | `agent-brain setup`: settings, hooks and service |
| `src/hook.rs` | Hook envelope, automatic capture and recall, local spool |
| `src/bin/agent-brain.rs` | CLI: setup, init, recall, note, reflect, search, read, sessions, graph, projects, stats, hook, serve |
| `src/bin/agent-brain-mcp.rs` | stdio MCP server with the `agent_brain_*` tools |
| `integrations/pi/agent-brain/` | Pi extension: session, prompt recall, assistant/tool capture, settle/shutdown hooks |
| `integrations/claude/` | Claude Code hook adapter and idempotent installer |
| `integrations/opencode/agent-brain/` | OpenCode v2 server plugin: prompt recall, events capture, idle/delete hooks |
