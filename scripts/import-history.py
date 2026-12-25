#!/usr/bin/env python3
"""Import recent Pi, Claude Code and OpenCode transcripts into agent-brain.

Posts sessions, events and session ends to a running daemon. Ending a session
queues LLM graph reflection on the daemon; use --transcript-only to skip that.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterable

MAX_MESSAGE = 8000
MAX_TOOL = 4000


def iso_from_ms(value: int | float) -> str:
    return dt.datetime.fromtimestamp(value / 1000.0, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")


def clip(text, limit: int) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]"


def json_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def text_from_parts(parts) -> str:
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ""
    out = []
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            out.append(part["text"])
        elif isinstance(part, str):
            out.append(part)
    return "\n".join(out)


class Session:
    def __init__(self, session_id: str, agent: str, cwd: str | None, branch: str | None, started_at: str | None):
        self.id = session_id
        self.agent = agent
        self.cwd = cwd
        self.branch = branch
        self.started_at = started_at
        self.events: list[dict] = []
        self.turn = 1
        self.ended_at: str | None = None

    def add(self, kind: str, role: str, text: str, at: str | None, limit: int):
        text = clip(text, limit)
        if not text:
            return
        seq = len(self.events)
        self.events.append(
            {
                "seq": seq,
                "kind": kind,
                "role": role,
                "side": role,
                "turn": self.turn,
                "at": at,
                "text": text,
            }
        )
        if at:
            self.ended_at = at

    def add_user(self, text: str, at: str | None):
        if text.strip():
            if self.events:
                self.turn += 1
            self.add("user", "user", text, at, MAX_MESSAGE)

    def finish(self):
        if self.events:
            self.ended_at = self.events[-1].get("at") or self.ended_at


def parse_pi(path: str) -> Session | None:
    session: Session | None = None
    cwd = None
    session_id = None
    started_at = None
    lines = []
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("type") == "session":
                    session_id = obj.get("id") or session_id
                    cwd = obj.get("cwd") or cwd
                    started_at = obj.get("timestamp") or started_at
                    break
    except OSError:
        return None
    if not session_id:
        stem = os.path.basename(path)
        session_id = stem.rsplit("_", 1)[-1].removesuffix(".jsonl")
    session = Session(session_id, "pi", cwd, None, started_at)
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("type") != "message":
                    continue
                message = obj.get("message") or {}
                role = message.get("role")
                at = obj.get("timestamp") or message.get("timestamp")
                content = message.get("content")
                if role == "user":
                    text = text_from_parts(content)
                    if text.startswith("<system-reminder>"):
                        continue
                    session.add_user(text, at)
                elif role == "assistant":
                    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
                    for block in blocks:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "text":
                            session.add("assistant", "assistant", block.get("text") or "", at, MAX_MESSAGE)
                        elif block.get("type") == "toolCall":
                            name = block.get("name") or "tool"
                            args = json_text(block.get("arguments"))
                            session.add("tool", "assistant", f"{name} (call): {args}", at, MAX_TOOL)
                elif role == "toolResult":
                    name = message.get("toolName") or "tool"
                    status = "error" if message.get("isError") else "ok"
                    text = text_from_parts(content)
                    if text:
                        session.add("tool", "tool", f"{name} ({status}): {text}", at, MAX_TOOL)
    except OSError:
        return None
    session.finish()
    return session if session.events else None


def parse_claude(path: str) -> Session | None:
    session_id = os.path.basename(path).removesuffix(".jsonl")
    cwd = None
    branch = None
    started_at = None
    events: list[tuple[str, str, str, str | None]] = []
    tool_names: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                typ = obj.get("type")
                if typ not in ("user", "assistant"):
                    continue
                session_id = obj.get("sessionId") or session_id
                cwd = obj.get("cwd") or cwd
                branch = obj.get("gitBranch") or branch
                at = obj.get("timestamp")
                if started_at is None and at:
                    started_at = at
                message = obj.get("message") or {}
                content = message.get("content")
                blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
                for block in blocks:
                    if isinstance(block, str):
                        events.append((typ, "text", block, at))
                        continue
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        text = block.get("text") or ""
                        if text:
                            events.append((typ, "text", text, at))
                    elif btype == "tool_use" and typ == "assistant":
                        name = block.get("name") or "tool"
                        tool_id = block.get("id")
                        if tool_id:
                            tool_names[str(tool_id)] = name
                        args = json_text(block.get("input"))
                        events.append(("assistant", "tool_call", f"{name} (call): {args}", at))
                    elif btype == "tool_result" and typ == "user":
                        text = text_from_parts(block.get("content"))
                        if text:
                            status = "error" if block.get("is_error") else "ok"
                            name = tool_names.get(str(block.get("tool_use_id") or ""), "tool")
                            events.append(("user", "tool_result", f"{name} ({status}): {text}", at))
    except OSError:
        return None
    session = Session(session_id, "claude", cwd, branch, started_at)
    for typ, kind, text, at in events:
        if typ == "user" and kind == "text":
            if text.startswith("<system-reminder>"):
                continue
            session.add_user(text, at)
        elif typ == "assistant":
            if kind == "text":
                session.add("assistant", "assistant", text, at, MAX_MESSAGE)
            else:
                session.add("tool", "assistant", text, at, MAX_TOOL)
        elif typ == "user" and kind == "tool_result":
            session.add("tool", "tool", text, at, MAX_TOOL)
    session.finish()
    return session if session.events else None


def parse_opencode(db_path: str, cutoff_ms: int) -> list[Session]:
    sessions: list[Session] = []
    if not os.path.exists(db_path):
        return sessions
    connection = None
    try:
        quoted = urllib.parse.quote(db_path, safe="/")
        try:
            connection = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True, timeout=5)
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_v2'"
            ).fetchone()
        except sqlite3.Error:
            if connection is not None:
                connection.close()
            connection = sqlite3.connect(db_path, timeout=5)
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_v2'"
        ).fetchone()
        if not exists:
            print(f"warning: skipping OpenCode db without session_v2: {db_path}", file=sys.stderr)
            return sessions
        rows = connection.execute(
            "SELECT id, directory, time_created, time_updated FROM session_v2 WHERE time_updated >= ? ORDER BY time_updated",
            (cutoff_ms,),
        ).fetchall()
        for session_id, directory, created, _updated in rows:
            try:
                session = Session(session_id, "opencode", directory, None, iso_from_ms(created))
                message_rows = connection.execute(
                    "SELECT id, type, time_created, data FROM session_message WHERE session_id = ? ORDER BY seq, time_created",
                    (session_id,),
                ).fetchall()
                for message_id, msg_type, created_ms, data_raw in message_rows:
                    if data_raw is None or created_ms is None:
                        continue
                    try:
                        data = json.loads(data_raw)
                    except Exception:
                        continue
                    if not isinstance(data, dict):
                        continue
                    at = iso_from_ms(created_ms)
                    if msg_type == "user":
                        session.add_user(data.get("text") or "", at)
                    elif msg_type == "assistant":
                        content = data.get("content") or []
                        if not content:
                            try:
                                part_rows = connection.execute(
                                    "SELECT data FROM session_part WHERE message_id = ? ORDER BY ordinal",
                                    (message_id,),
                                ).fetchall()
                            except sqlite3.Error:
                                part_rows = []
                            content = []
                            for (part_raw,) in part_rows:
                                if part_raw is None:
                                    continue
                                try:
                                    content.append(json.loads(part_raw))
                                except Exception:
                                    pass
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text":
                                session.add("assistant", "assistant", block.get("text") or "", at, MAX_MESSAGE)
                            elif btype == "tool":
                                name = block.get("name") or "tool"
                                state = block.get("state") if isinstance(block.get("state"), dict) else {}
                                status = state.get("status") or ("error" if block.get("error") else "ok")
                                input_text = json_text(state.get("input"))
                                result_text = text_from_parts(state.get("content"))
                                text = f"{name} ({status}): {input_text}"
                                if result_text:
                                    text += f"\n{result_text}"
                                session.add("tool", "assistant", text, at, MAX_TOOL)
                            # reasoning blocks are intentionally skipped
                session.finish()
                if session.events:
                    sessions.append(session)
            except Exception as error:
                print(f"warning: OpenCode session {session_id}: {error}", file=sys.stderr)
    except sqlite3.Error as error:
        print(f"warning: skipping OpenCode db {db_path}: {error}", file=sys.stderr)
    finally:
        if connection is not None:
            connection.close()
    return sessions


def parse_iso(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def collect_sessions(args) -> list[Session]:
    now = time.time()
    cutoff_s = now - args.days * 86400
    cutoff_ms = int(cutoff_s * 1000)
    sessions: list[Session] = []
    home = os.path.expanduser("~")
    if "pi" in args.sources:
        try:
            paths = sorted(glob.glob(os.path.join(home, ".pi/agent/sessions/*/*.jsonl")))
            for path in paths:
                try:
                    if os.path.getmtime(path) < cutoff_s:
                        continue
                except OSError:
                    continue
                try:
                    session = parse_pi(path)
                except Exception as error:
                    print(f"warning: Pi transcript {path}: {error}", file=sys.stderr)
                    continue
                if session:
                    sessions.append(session)
        except Exception as error:
            print(f"warning: Pi source: {error}", file=sys.stderr)
    if "claude" in args.sources:
        try:
            paths = sorted(glob.glob(os.path.join(home, ".claude/projects/*/*.jsonl")))
            for path in paths:
                try:
                    if os.path.getmtime(path) < cutoff_s:
                        continue
                except OSError:
                    continue
                try:
                    session = parse_claude(path)
                except Exception as error:
                    print(f"warning: Claude transcript {path}: {error}", file=sys.stderr)
                    continue
                if session:
                    sessions.append(session)
        except Exception as error:
            print(f"warning: Claude source: {error}", file=sys.stderr)
    if "opencode" in args.sources:
        try:
            sessions.extend(parse_opencode(os.path.join(home, ".local/share/opencode/opencode.db"), cutoff_ms))
        except Exception as error:
            print(f"warning: OpenCode source: {error}", file=sys.stderr)
    return sessions


def request_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 60.0):
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {url}: HTTP {error.code}: {text[:500]}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"{method} {url}: {error}") from error


def post_retry(url: str, body: dict, attempts: int = 3):
    last = None
    for attempt in range(attempts):
        try:
            return request_json(url, "POST", body)
        except RuntimeError as error:
            last = error
            text = str(error)
            if "HTTP 4" in text:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise last


def import_session(
    base: str,
    session: Session,
    start_seq: int,
    reflect: bool,
    batch_size: int,
    ensure_end: bool,
) -> int:
    post_retry(
        f"{base}/v1/session",
        {
            "id": session.id,
            "agent": session.agent,
            "cwd": session.cwd,
            "branch": session.branch,
            "at": session.started_at,
        },
    )
    missing = session.events[start_seq:]
    for index in range(0, len(missing), batch_size):
        batch = missing[index : index + batch_size]
        post_retry(f"{base}/v1/events", {"session": session.id, "events": batch})
    if reflect and session.ended_at and (missing or ensure_end):
        post_retry(
            f"{base}/v1/end",
            {"session": session.id, "at": session.ended_at},
        )
    return len(missing)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--sources", default="pi,claude,opencode")
    parser.add_argument("--url", default=os.environ.get("AGENT_BRAIN_URL") or "http://127.0.0.1:4319")
    parser.add_argument("--transcript-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-events", type=int, default=100)
    args = parser.parse_args(argv)
    args.sources = {item.strip().lower() for item in args.sources.split(",") if item.strip()}

    sessions = collect_sessions(args)
    sessions.sort(key=lambda item: parse_iso(item.started_at) or 0)
    if args.limit:
        sessions = sessions[-args.limit :]

    total_events = sum(len(item.events) for item in sessions)
    total_chars = sum(len(event["text"]) for item in sessions for event in item.events)
    by_source: dict[str, int] = {}
    for item in sessions:
        by_source[item.agent] = by_source.get(item.agent, 0) + 1
    print(
        f"parsed {len(sessions)} sessions ({by_source}), {total_events} events, {total_chars} chars",
        flush=True,
    )
    if args.dry_run:
        for item in sessions:
            if item.events:
                print(
                    f"  {item.agent:8} {item.id} events={len(item.events)} chars={sum(len(e['text']) for e in item.events)} cwd={item.cwd}",
                    flush=True,
                )
        return 0

    base = args.url.rstrip("/")
    health = request_json(f"{base}/health")
    if not isinstance(health, dict) or not health.get("ok"):
        print(f"daemon is not healthy at {base}: {health}", file=sys.stderr)
        return 1
    existing_payload = request_json(f"{base}/v1/sessions")
    existing = {
        row.get("id"): row
        for row in (existing_payload or {}).get("sessions", [])
        if isinstance(row, dict) and row.get("id")
    }
    print(f"remote has {len(existing)} existing sessions; resuming missing events", flush=True)

    imported = 0
    skipped = 0
    failed = 0
    events_sent = 0
    reflect = not args.transcript_only
    for item in sessions:
        try:
            row = existing.get(item.id)
            start_seq = 0
            ended = False
            if row is not None:
                query = urllib.parse.quote(item.id, safe="")
                max_payload = request_json(f"{base}/v1/maxseq?session={query}")
                max_seq = max_payload.get("maxSeq") if isinstance(max_payload, dict) else None
                if isinstance(max_seq, int) and max_seq >= 0:
                    start_seq = max_seq + 1
                ended = bool(row.get("endedAt"))
            if start_seq >= len(item.events):
                if reflect and item.ended_at and not ended:
                    post_retry(
                        f"{base}/v1/end",
                        {"session": item.id, "at": item.ended_at},
                    )
                skipped += 1
                continue
            sent = import_session(
                base,
                item,
                start_seq,
                reflect,
                args.batch_events,
                ensure_end=not ended,
            )
            existing[item.id] = {"id": item.id, "endedAt": item.ended_at if reflect else None}
            imported += 1
            events_sent += sent
            if imported % 10 == 0 or imported == len(sessions):
                print(
                    f"  imported {imported} ({skipped} skipped, {failed} failed), {events_sent} events; last {item.agent} {item.id} (+{sent} events)",
                    flush=True,
                )
        except Exception as error:
            failed += 1
            print(f"  FAILED {item.agent} {item.id}: {error}", file=sys.stderr, flush=True)
    print(
        f"done: imported {imported} sessions, {events_sent} events; skipped {skipped} complete; failed {failed}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
