#!/usr/bin/env python3
"""Benchmark agent-brain recall against plain transcript search. See README.md."""

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sqlite3
import subprocess
import tempfile
import time
import urllib.request
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_FILE = Path.home() / ".config/agent-brain/env"
LIMIT = 6
# Matches recall's own block budget, so the raw-embedding arm gets no more room.
BLOCK_CHARS = 1600
RECALL_ARMS = {"fts": "transcript", "distilled": "vector", "full": "graph", "explicit": "both"}
ARMS = ["fts", "agent", "raw-embed", "distilled", "full", "explicit"]
CATEGORIES = ["lookup", "changed", "kept", "noise"]
ANSWER_SYSTEM = (
    "Answer the question using only the memory block. Where it disagrees with itself, give "
    "what is true now. Reply with the answer only, in one short sentence, without mentioning "
    "what used to be true. If the block does not say, reply: unknown"
)
AGENT_SYSTEM = (
    "You are a coding agent working in the project {project}. Past sessions can be searched "
    "with agent_brain_search and read with agent_brain_read. Use them only if the message "
    "needs something from the past. A search that finds nothing is not an answer: try fewer or "
    "other words, and read around hits. Give what is true now, in one short sentence, without "
    "mentioning what used to be true. If you cannot find it, reply: unknown"
)
OTHER_TOOLS = ["recall", "note", "retire", "standing", "reflect", "stats"]


def settings():
    """AGENT_BRAIN_* from the environment over the env file, without store or daemon keys."""
    values = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.startswith("AGENT_BRAIN_"):
                values[key] = value.strip().strip("\"'")
    values.update({k: v for k, v in os.environ.items() if k.startswith("AGENT_BRAIN_")})
    return values


def http(url, body=None, headers=None, timeout=180):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data, {"content-type": "application/json", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class Daemon:
    """A throwaway `agent-brain serve` over a store in a temporary directory."""

    def __init__(self, binary, root, config):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.env = {
            **os.environ,
            **config,
            "AGENT_BRAIN_ROOT": str(root),
            "AGENT_BRAIN_HOST": "127.0.0.1",
            "AGENT_BRAIN_PORT": str(port),
            # Set but empty: the env file must not point this at a real brain.
            "AGENT_BRAIN_URL": "",
            "AGENT_BRAIN_REMOTE_URL": "",
        }
        self.binary = binary
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen([self.binary, "serve"], env=self.env)
        for _ in range(100):
            try:
                http(f"{self.url}/health", timeout=2)
                return self
            except OSError:
                if self.process.poll() is not None:
                    break
                time.sleep(0.1)
        self.__exit__()
        raise RuntimeError("agent-brain serve did not start")

    def __exit__(self, *_):
        assert self.process
        self.process.terminate()
        self.process.wait(timeout=30)

    def post(self, action, body):
        return http(f"{self.url}/v1/{action}", body)

    def ingest(self, sessions, distil):
        for session in sessions:
            sid = session["id"]
            self.post("session", {"id": sid, "project": session["project"], "agent": "bench"})
            events = [
                {"seq": seq, "kind": kind, "text": text}
                for seq, (kind, text) in enumerate(session["events"])
            ]
            self.post("events", {"session": sid, "events": events})
            # In order, one at a time: a later session has to see what it supersedes.
            if distil:
                result = self.post("reflect", {"session": sid})
                print(f"  reflected {sid}: {result['why'][:80]}")


def event_seq(index, event):
    return event["seq"] if isinstance(event, dict) else index


def event_text(event):
    return event["text"] if isinstance(event, dict) else event[1]


class RawIndex:
    """Embeddings over transcript events, with no distillation."""

    def __init__(self, sessions, config, cache=None):
        self.config = config
        # Vectors by text hash, on disk if given: embedding is the slow part of a replay.
        self.cache = sqlite3.connect(cache or ":memory:")
        self.cache.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")
        self.rows, self.vectors = [], []
        self.add(sessions)

    def add(self, sessions):
        rows = [
            (session["project"], f"{session['id']}#{seq}", text[:2000])
            for session in sessions
            for seq, text in (
                (event_seq(i, e), event_text(e)) for i, e in enumerate(session["events"])
            )
            if text.strip()
        ]
        keys = [hashlib.sha256(text.encode()).hexdigest() for _, _, text in rows]
        select = "SELECT vector FROM vectors WHERE key = ?"
        pending = list({
            key: text for key, (_, _, text) in zip(keys, rows)
            if not self.cache.execute(select, (key,)).fetchone()
        }.items())
        # Small batches, saved as they arrive: long events are slow on a local model,
        # and an interrupted run keeps what it paid for.
        for start in range(0, len(pending), 8):
            chunk = pending[start:start + 8]
            vectors = self.embed([text for _, text in chunk])
            with self.cache:
                self.cache.executemany(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                    [(key, array("f", v).tobytes()) for (key, _), v in zip(chunk, vectors)],
                )
        self.rows += rows
        self.vectors += [array("f", self.cache.execute(select, (k,)).fetchone()[0]) for k in keys]

    def embed(self, texts):
        key = self.config.get("AGENT_BRAIN_EMBED_KEY")
        if not key and (file := self.config.get("AGENT_BRAIN_EMBED_KEY_FILE")):
            key = Path(file).expanduser().read_text(encoding="utf-8").strip()
        headers = {"authorization": f"Bearer {key}"} if key else {}
        url = self.config["AGENT_BRAIN_EMBED_URL"].rstrip("/") + "/embeddings"
        vectors = []
        for start in range(0, len(texts), 64):
            body = {"model": self.config["AGENT_BRAIN_EMBED_MODEL"], "input": texts[start:start + 64]}
            for item in http(url, body, headers, timeout=600)["data"]:
                norm = math.sqrt(sum(x * x for x in item["embedding"])) or 1.0
                vectors.append([x / norm for x in item["embedding"]])
        return vectors

    def recall(self, query, project, floor):
        prefix = self.config.get("AGENT_BRAIN_EMBED_QUERY_PREFIX", "")
        prefix = prefix.replace("\\n", "\n").replace("\\t", "\t")
        [vector] = self.embed([prefix + query])
        scored = [
            ((1 + sum(a * b for a, b in zip(vector, doc))) / 2, citation, text)
            for (owner, citation, text), doc in zip(self.rows, self.vectors)
            if owner == project
        ]
        entries, used = [], 0
        for score, citation, text in sorted(scored, reverse=True)[:LIMIT]:
            line = f"- log: {' '.join(text.split())[:460]} ({citation})"
            if score < floor or used + len(line) > BLOCK_CHARS:
                break
            used += len(line) + 1
            entries.append(line)
        return "\n".join(["[MEMORY]", *entries]) if entries else ""


def claude(model, system, prompt, extra=()):
    """One `claude -p` run, isolated from the user's hooks, plugins and MCP servers."""
    command = [
        "claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
        "--setting-sources", "", "--strict-mcp-config", "--tools", "",
        "--no-session-persistence", "--system-prompt", system, *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}
    with tempfile.TemporaryDirectory() as cwd:
        run = subprocess.run(
            command, input=prompt, capture_output=True, text=True, cwd=cwd, env=env,
            timeout=300, check=False,
        )
    answer, tokens, results, failed = "", 0, [], True
    for line in run.stdout.splitlines():
        event = json.loads(line)
        if event["type"] == "user":
            for part in event["message"]["content"]:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    content = part.get("content") or ""
                    if isinstance(content, list):
                        content = "\n".join(item.get("text", "") for item in content)
                    results.append(content)
        elif event["type"] == "result":
            answer = event.get("result") or ""
            failed = bool(event.get("is_error"))
            usage = event.get("usage") or {}
            tokens = sum(
                usage.get(key) or 0
                for key in (
                    "input_tokens", "cache_creation_input_tokens",
                    "cache_read_input_tokens", "output_tokens",
                )
            )
    if failed:
        raise RuntimeError(f"claude failed ({run.returncode}): {(answer or run.stderr)[:300]}")
    return answer, tokens, results


def entries_of(block):
    """The recalled entries in a [MEMORY] block or a search result."""
    return [
        line for line in block.splitlines()
        if line.startswith("- ") or re.match(r"\S*#\d+ \[", line)
    ]


def matches(patterns, text):
    # FTS snippets bracket the words they matched.
    plain = text.replace("[", "").replace("]", "")
    return any(re.search(pattern, plain, re.IGNORECASE) for pattern in patterns)


# "8733, changed from 8710" states the current value; naming the old one as old is not stale.
PAST = re.compile(
    r"\b((chang|mov|lower|rais|switch)\w*\s+(it\s+)?from|previously|formerly|instead of"
    r"|replac(ed|ing|es))\s+(the\s+)?(old\s+)?[\w`]+",
    re.I,
)


def grade(question, answer):
    if question["category"] == "noise":
        return {}
    current = all(matches([p], answer) for p in question["expect"])
    # Only once the current value is given: otherwise "from release" is the answer itself.
    stale = matches(question.get("stale", []), PAST.sub("", answer) if current else answer)
    return {
        "correct": current and not stale,
        "stale": stale,
    }


def agent_tools(daemon, mcp_binary):
    """`claude` arguments that let it search and read this daemon's transcripts."""
    server = {"command": mcp_binary, "env": {"AGENT_BRAIN_URL": daemon.url}}
    return [
        "--mcp-config", json.dumps({"mcpServers": {"agent-brain": server}}),
        "--allowedTools", "mcp__agent-brain__agent_brain_search,mcp__agent-brain__agent_brain_read",
        "--disallowedTools", ",".join(f"mcp__agent-brain__agent_brain_{n}" for n in OTHER_TOOLS),
    ]


def ask_agent(daemon, mcp_binary, model, question):
    extra = agent_tools(daemon, mcp_binary)
    system = AGENT_SYSTEM.format(project=question["project"])
    answer, tokens, results = claude(model, system, question["question"], extra)
    return answer, tokens, [entry for result in results for entry in entries_of(result)]


def run_question(arm, model, question, daemon, raw, args):
    query, project = question["question"], question["project"]
    noise = question["category"] == "noise"
    if arm == "agent":
        answer, tokens, entries = ask_agent(daemon, args.mcp_binary, model, question)
    else:
        if arm == "raw-embed":
            block = raw.recall(query, project, args.raw_floor)
        else:
            body = {"query": query, "project": project, "limit": LIMIT, "mode": RECALL_ARMS[arm]}
            block = daemon.post("recall", body)["block"]
        entries = entries_of(block)
        if noise:
            # Nothing to answer: what the block costs is what it adds to the turn.
            answer, tokens = "", len(block) // 4
        else:
            prompt = f"{block or '[MEMORY] (empty)'}\n\nProject: {project}\nQuestion: {query}"
            answer, tokens, _ = claude(model, ANSWER_SYSTEM, prompt)
    irrelevant = [e for e in entries if noise or not matches(question["relevant"], e)]
    return {
        "arm": arm, "model": model, "category": question["category"], "question": query,
        "answer": answer, "tokens": tokens, "entries": len(entries),
        "irrelevant": len(irrelevant), "recalled": entries, **grade(question, answer),
    }


def knowledge_report(daemon, questions):
    """Which answers survive distillation: open, only in retired entries, or nowhere."""
    nodes = http(f"{daemon.url}/v1/graph?limit=20000&focus=all")["nodes"]
    knowledge = [n for n in nodes if n["label"] in ("Fact", "Doctrine", "Procedure", "Episode")]
    report = {"open": [], "retired_only": [], "missing": []}
    for question in questions:
        if question["category"] == "noise":
            continue
        holding = [
            n for n in knowledge
            if all(matches([p], n["text"]) for p in question["expect"])
            and matches(question["relevant"], n["text"])
        ]
        state = "missing"
        if holding:
            state = "open" if any(not n.get("closed") for n in holding) else "retired_only"
        report[state].append(question["question"])
    return report


def summarise(rows):
    lines = [
        "| model | arm | lookup | changed | stale | kept | tokens/q | irrelevant | noise turns |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, arm in dict.fromkeys((r["model"], r["arm"]) for r in rows):
        group = [r for r in rows if (r["model"], r["arm"]) == (model, arm)]
        by = {c: [r for r in group if r["category"] == c] for c in CATEGORIES}
        asked = [r for c in CATEGORIES[:3] for r in by[c]]
        score = {c: f"{sum(r['correct'] for r in by[c])}/{len(by[c])}" for c in CATEGORIES[:3]}
        entries = sum(r["entries"] for r in asked)
        lines.append(
            f"| {model} | {arm} | {score['lookup']} | {score['changed']} "
            f"| {sum(r.get('stale', False) for r in by['changed'])} | {score['kept']} "
            f"| {sum(r['tokens'] for r in asked) // max(len(asked), 1)} "
            f"| {sum(r['irrelevant'] for r in asked)}/{entries} "
            f"| {sum(r['entries'] > 0 for r in by['noise'])}/{len(by['noise'])} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "fixtures.json")
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--models", nargs="+", default=["haiku", "sonnet"])
    parser.add_argument("--bin-dir", type=Path, default=HERE.parent / "target/release")
    parser.add_argument("--raw-floor", type=float, help="default: AGENT_BRAIN_EMBED_FLOOR")
    parser.add_argument(
        "--out", type=Path, default=Path.home() / ".local/share/agent-brain-bench",
        help="results directory; keep it out of the repository",
    )
    args = parser.parse_args()
    args.mcp_binary = str(args.bin_dir.resolve() / "agent-brain-mcp")
    config = settings()
    if config.get("AGENT_BRAIN_EMBED") != "openai" or not config.get("AGENT_BRAIN_LLM_URL"):
        parser.error("needs AGENT_BRAIN_EMBED=openai and AGENT_BRAIN_LLM_URL")
    if args.raw_floor is None:
        args.raw_floor = float(config.get("AGENT_BRAIN_EMBED_FLOOR", 0.65))
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    distil = bool({"distilled", "full", "explicit"} & set(args.arms))

    with tempfile.TemporaryDirectory(prefix="agent-brain-bench-") as root:
        with Daemon(str(args.bin_dir.resolve() / "agent-brain"), root, config) as daemon:
            print(f"ingesting {len(data['sessions'])} sessions")
            daemon.ingest(data["sessions"], distil)
            raw = RawIndex(data["sessions"], config) if "raw-embed" in args.arms else None
            report = {"ingest": http(f"{daemon.url}/v1/stats").get("llmUsage")}
            if distil:
                report["knowledge"] = knowledge_report(daemon, data["questions"])
            rows = []
            for model in args.models:
                for arm in args.arms:
                    print(f"{model} {arm}")
                    rows += [
                        run_question(arm, model, q, daemon, raw, args) for q in data["questions"]
                    ]

    table = summarise(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({**report, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\n{table}\n\ningest: {report['ingest']}")
    for state, questions in report.get("knowledge", {}).items():
        print(f"answers {state}: {len(questions)}" + (f" {questions}" if state != "open" else ""))
    print(f"results: {path}")


if __name__ == "__main__":
    main()
