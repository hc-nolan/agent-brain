#!/usr/bin/env python3
"""Calibrate AGENT_BRAIN_EMBED_FLOOR against the knowledge in a running daemon.

Reads the AGENT_BRAIN_EMBED_* variables, embeds the stored facts and doctrines,
and reports how many clear each candidate floor for on- and off-topic queries,
on the same (1 + cos) / 2 scale recall uses. Edit the queries to suit the store.

    set -a; . ~/.config/agent-brain/env; set +a; uv run scripts/eval-floor.py
"""

import json
import math
import os
import urllib.request

ON_TOPIC = [
    "how do I switch the embedding model in agent-brain?",
    "how does agent-brain capture tool output from hooks?",
    "which command runs the tests and the linter?",
    "how do I deploy a new build to my machines?",
    "what do I need to do before opening a pull request?",
    "where should git worktrees be created?",
]
OFF_TOPIC = [
    "commit and push",
    "merge it",
    "continue",
    "yes go ahead",
    "what is a good recipe for banana bread?",
    "who won the football match last night?",
    "explain the causes of the French Revolution",
]
FLOORS = [0.72, 0.76, 0.78, 0.79, 0.80, 0.81, 0.82]


def fetch(url, body=None):
    headers = {"content-type": "application/json"}
    key = os.environ.get("AGENT_BRAIN_EMBED_KEY")
    if not key and (file := os.environ.get("AGENT_BRAIN_EMBED_KEY_FILE")):
        with open(os.path.expanduser(file), encoding="utf-8") as handle:
            key = handle.read().strip()
    if key:
        headers["authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, headers)) as response:
        return json.load(response)


def embed(texts):
    base = os.environ["AGENT_BRAIN_EMBED_URL"].rstrip("/")
    model = os.environ["AGENT_BRAIN_EMBED_MODEL"]
    vectors = []
    for start in range(0, len(texts), 64):
        body = {"model": model, "input": texts[start : start + 64]}
        for item in fetch(f"{base}/embeddings", body)["data"]:
            vector = item["embedding"]
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / norm for x in vector])
    return vectors


def main():
    daemon = os.environ.get("AGENT_BRAIN_URL", "http://127.0.0.1:4319").rstrip("/")
    graph = fetch(f"{daemon}/v1/graph?limit=20000&view=all")
    stored = [
        node["text"]
        for node in graph["nodes"]
        if node["label"] in ("Fact", "Doctrine") and not node.get("closed")
    ]
    prefix = os.environ.get("AGENT_BRAIN_EMBED_QUERY_PREFIX", "")
    prefix = prefix.replace("\\n", "\n").replace("\\t", "\t")
    documents = embed(stored)
    print(f"{len(documents)} facts and doctrines")
    print("top-1 | hits at " + " ".join(f"{floor:.2f}" for floor in FLOORS))
    for title, queries in (("on topic", ON_TOPIC), ("off topic", OFF_TOPIC)):
        print(f"-- {title}")
        for query, vector in zip(queries, embed([prefix + q for q in queries])):
            scores = [(1 + sum(a * b for a, b in zip(vector, doc))) / 2 for doc in documents]
            hits = " ".join(f"{sum(s >= floor for s in scores):4d}" for floor in FLOORS)
            print(f"{max(scores):.3f} | {hits} | {query}")


if __name__ == "__main__":
    main()
