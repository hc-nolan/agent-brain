#!/usr/bin/env node
// Claude Code hook adapter. Claude sends a hook envelope on stdin; this maps it
// to `agent-brain hook` and, for UserPromptSubmit, emits additionalContext.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const MAX_TEXT = 8000;
const MAX_TOOL_TEXT = 4000;
const eventArg = (process.argv[2] || "").trim();

function exe(name) {
  return process.platform === "win32" ? `${name}.exe` : name;
}

function binary() {
  const configured = process.env.AGENT_BRAIN_BIN?.trim();
  if (configured) return configured;
  // `agent-brain setup` records which binary it ran as.
  const record = path.join(os.homedir(), ".local", "share", "agent-brain-integrations", "binary");
  const recorded = fs.existsSync(record) ? [fs.readFileSync(record, "utf8").trim()] : [];
  const usual = [".local", ".cargo"].map((dir) => path.join(os.homedir(), dir, "bin", exe("agent-brain")));
  return [...recorded, ...usual].find((file) => fs.existsSync(file)) ?? exe("agent-brain");
}

// On Windows a .cmd or a path with spaces only runs through cmd.exe.
function hookCommand() {
  const bin = binary();
  if (process.platform === "win32") {
    return { command: `"${bin}" hook`, args: [], shell: true };
  }
  return { command: bin, args: ["hook"], shell: false };
}

function clip(text, limit) {
  const value = typeof text === "string" ? text : String(text ?? "");
  if (value.length <= limit) return value;
  return `${value.slice(0, limit)}\n...[truncated ${value.length - limit} chars]`;
}

function stringify(value) {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function contentText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part) => part && (part.type === "text" || typeof part.text === "string"))
    .map((part) => part.text || "")
    .join("\n");
}

// Plain text out of Claude's `{ stdout, stderr }` or content envelope, so newlines
// stay newlines and FTS5 indexes the words they separate.
function toolResponseText(value) {
  if (typeof value === "string") return value;
  if (!value || typeof value !== "object") return stringify(value);
  const parts = [];
  if (typeof value.stdout === "string" && value.stdout) parts.push(value.stdout);
  if (typeof value.stderr === "string" && value.stderr) parts.push(value.stderr);
  if (parts.length > 0) return parts.join("\n");
  if (typeof value.content === "string") return value.content;
  if (Array.isArray(value.content)) {
    const text = contentText(value.content);
    if (text) return text;
  }
  if (typeof value.text === "string") return value.text;
  if (typeof value.output === "string") return value.output;
  return stringify(value);
}

// The fields that say what a tool was asked to do: command, file, search pattern.
function toolInputText(args) {
  if (args === undefined || args === null) return "";
  if (typeof args === "string") return clip(args, 300);
  if (typeof args !== "object") return clip(String(args), 300);
  const parts = [];
  const pick = (keys) => {
    for (const key of keys) {
      const value = args[key];
      if (typeof value === "string" && value.trim()) return value;
    }
    return undefined;
  };
  const command = pick(["command", "cmd"]);
  if (command) parts.push(command);
  const file = pick(["file_path", "filePath", "path"]);
  if (file) parts.push(file);
  const pattern = pick(["pattern", "query", "regex", "glob"]);
  if (pattern) parts.push(pattern);
  const url = pick(["url"]);
  if (url) parts.push(url);
  if (parts.length === 0) return clip(stringify(args), 300);
  return clip(parts.join(" "), 300);
}

function lastAssistantFromTranscript(path) {
  if (!path || typeof path !== "string") return "";
  try {
    const stat = fs.statSync(path);
    const size = Math.min(stat.size, 256 * 1024);
    const fd = fs.openSync(path, "r");
    const buffer = Buffer.alloc(size);
    fs.readSync(fd, buffer, 0, size, stat.size - size);
    fs.closeSync(fd);
    let text = buffer.toString("utf8");
    // Drop a possibly cut first line.
    const lines = text.split("\n");
    if (size < stat.size && lines.length > 1) lines.shift();
    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index].trim();
      if (!line) continue;
      try {
        const entry = JSON.parse(line);
        const message = entry.message ?? entry;
        if (message?.role !== "assistant" && entry.type !== "assistant") continue;
        const body = contentText(message.content ?? entry.content);
        if (body.trim()) return body;
      } catch {
        // Ignore partial/non-JSON lines.
      }
    }
  } catch {
    // Missing or unreadable transcript; Stop simply queues without text.
  }
  return "";
}

function lastAssistantText(payload) {
  const supplied = payload.last_assistant_message ?? payload.lastAssistantMessage;
  if (typeof supplied === "string" && supplied.trim()) return supplied;
  if (Array.isArray(supplied)) {
    const body = contentText(supplied);
    if (body.trim()) return body;
  }
  return lastAssistantFromTranscript(payload.transcript_path ?? payload.transcriptPath);
}

function requestFor(payload) {
  const hookName = String(payload.hook_event_name ?? payload.hookEventName ?? "");
  const event = eventArg || hookName;
  const session = payload.session_id ?? payload.sessionId;
  const cwd = payload.cwd ?? process.cwd();
  const base = { agent: "claude", session, cwd };

  if (event === "session" || hookName === "SessionStart") {
    return { ...base, event: "session" };
  }
  if (event === "prompt" || hookName === "UserPromptSubmit") {
    return { ...base, event: "prompt", prompt: payload.prompt ?? "" };
  }
  if (event === "tool" || hookName === "PostToolUse" || hookName === "PostToolUseFailure") {
    const name = payload.tool_name ?? payload.toolName ?? "tool";
    const failed = hookName === "PostToolUseFailure" || Boolean(payload.error);
    const body = payload.tool_response ?? payload.toolResponse ?? payload.error ?? "";
    const input = toolInputText(payload.tool_input ?? payload.toolInput);
    const header = input ? `${name} ${input} (${failed ? "error" : "ok"})` : `${name} (${failed ? "error" : "ok"})`;
    return {
      ...base,
      event: "events",
      events: [
        {
          kind: "tool",
          role: "tool",
          text: clip(`${header}: ${toolResponseText(body)}`, MAX_TOOL_TEXT),
        },
      ],
    };
  }
  if (event === "stop" || hookName === "Stop") {
    const assistant = lastAssistantText(payload);
    const events = assistant.trim()
      ? [{ kind: "assistant", role: "assistant", text: clip(assistant, MAX_TEXT) }]
      : [];
    return { ...base, event: "stop", events };
  }
  if (event === "end" || hookName === "SessionEnd") {
    return { ...base, event: "end" };
  }
  return null;
}

async function readStdin() {
  let input = "";
  process.stdin.setEncoding("utf8");
  for await (const chunk of process.stdin) input += chunk;
  return input;
}

async function main() {
  const raw = (await readStdin()).trim();
  if (!raw) return;
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    return;
  }
  const request = requestFor(payload);
  if (!request) return;

  const timeout = request.event === "prompt" ? 7000 : 4000;
  const cmd = hookCommand();
  const result = spawnSync(cmd.command, cmd.args, {
    input: JSON.stringify(request),
    encoding: "utf8",
    timeout,
    maxBuffer: 1024 * 1024,
    env: process.env,
    shell: cmd.shell,
  });
  if (result.error || result.status !== 0) {
    if (process.env.AGENT_BRAIN_DEBUG) {
      console.error("agent-brain claude hook failed", result.error?.message || result.stderr);
    }
    return;
  }
  if (request.event !== "prompt" && request.event !== "session") return;

  let response;
  try {
    const line = result.stdout.trim().split("\n").pop();
    response = line ? JSON.parse(line) : undefined;
  } catch {
    return;
  }
  const context = [response?.rules, response?.recall]
    .map((part) => part?.trim())
    .filter(Boolean)
    .join("\n\n");
  if (!context) return;
  process.stdout.write(
    JSON.stringify({
      hookSpecificOutput: {
        hookEventName: request.event === "session" ? "SessionStart" : "UserPromptSubmit",
        additionalContext: context,
      },
    }) + "\n",
  );
}

main().catch((error) => {
  if (process.env.AGENT_BRAIN_DEBUG) console.error("agent-brain claude hook failed", error);
});
