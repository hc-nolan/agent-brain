import { Plugin } from "@opencode/plugin";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

type HookResponse = {
  session?: string;
  event?: string;
  rules?: string;
  recall?: string;
  captured?: number;
  queued?: boolean;
};

type HookRequest = Record<string, unknown>;

type ToolCall = { name: string; input: unknown };

const MAX_TEXT = 8000;
const MAX_TOOL_TEXT = 4000;
const MAX_TOOL_INPUT = 300;

function exe(name: string): string {
  return process.platform === "win32" ? `${name}.exe` : name;
}

function binary(): string {
  const configured = process.env.AGENT_BRAIN_BIN?.trim();
  if (configured) return configured;
  // `agent-brain setup` records which binary it ran as.
  const record = path.join(os.homedir(), ".local", "share", "agent-brain-integrations", "binary");
  const recorded = fs.existsSync(record) ? [fs.readFileSync(record, "utf8").trim()] : [];
  const usual = [".local", ".cargo"].map((dir) => path.join(os.homedir(), dir, "bin", exe("agent-brain")));
  return [...recorded, ...usual].find((file) => fs.existsSync(file)) ?? exe("agent-brain");
}

// On Windows a .cmd or a path with spaces only runs through cmd.exe.
function hookCommand(): { command: string; args: string[]; shell: boolean } {
  const bin = binary();
  if (process.platform === "win32") {
    return { command: `"${bin}" hook`, args: [], shell: true };
  }
  return { command: bin, args: ["hook"], shell: false };
}

function clip(value: unknown, limit: number): string {
  const text = typeof value === "string" ? value : safeStringify(value);
  if (text.length <= limit) return text;
  return `${text.slice(0, limit)}\n...[truncated ${text.length - limit} chars]`;
}

function safeStringify(value: unknown): string {
  try {
    return typeof value === "string" ? value : JSON.stringify(value);
  } catch {
    return String(value);
  }
}

// The fields that say what a tool was asked to do: command, file, search pattern.
function toolInputText(input: unknown): string {
  if (input === undefined || input === null) return "";
  if (typeof input === "string") return clip(input, MAX_TOOL_INPUT);
  if (typeof input !== "object") return clip(String(input), MAX_TOOL_INPUT);
  const record = input as Record<string, unknown>;
  const parts: string[] = [];
  const pick = (keys: string[]): string | undefined => {
    for (const key of keys) {
      const value = record[key];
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
  if (parts.length === 0) return clip(safeStringify(input), MAX_TOOL_INPUT);
  return clip(parts.join(" "), MAX_TOOL_INPUT);
}

function toolText(name: string, input: unknown, status: string, body: string): string {
  const summary = toolInputText(input);
  const header = summary ? `${name} ${summary} (${status})` : `${name} (${status})`;
  return clip(`${header}: ${body}`, MAX_TOOL_TEXT);
}

function runHook(request: HookRequest, timeoutMs = 4000): Promise<HookResponse | undefined> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (value?: HookResponse) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(value);
    };
    const cmd = hookCommand();
    const child = spawn(cmd.command, cmd.args, { shell: cmd.shell, stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill();
      finish(undefined);
    }, timeoutMs);
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.on("error", (error) => {
      if (process.env.AGENT_BRAIN_DEBUG) console.error("agent-brain opencode hook failed", error);
      finish(undefined);
    });
    child.on("close", (code) => {
      if (code !== 0) {
        if (process.env.AGENT_BRAIN_DEBUG) {
          console.error("agent-brain opencode hook failed", stderr.trim() || `exit ${code}`);
        }
        finish(undefined);
        return;
      }
      try {
        const line = stdout.trim().split("\n").pop();
        finish(line ? (JSON.parse(line) as HookResponse) : undefined);
      } catch {
        finish(undefined);
      }
    });
    child.stdin.on("error", () => {});
    child.stdin.end(JSON.stringify({ agent: "opencode", ...request }));
  });
}

function toolContent(value: unknown): string {
  if (value === undefined) return "";
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .map((part) => {
        if (typeof part === "string") return part;
        if (part && typeof part === "object") {
          const record = part as Record<string, unknown>;
          if (typeof record.text === "string") return record.text;
        }
        return safeStringify(part);
      })
      .join("\n");
  }
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    if (typeof record.stdout === "string" || typeof record.stderr === "string") {
      return [record.stdout, record.stderr]
        .filter((part): part is string => typeof part === "string" && part.length > 0)
        .join("\n");
    }
    if (typeof record.text === "string") return record.text;
    if (typeof record.content === "string") return record.content;
  }
  return safeStringify(value);
}

export default Plugin.define({
  id: "agent-brain",
  async setup(ctx) {
    const defaultCwd = ctx.location?.directory || process.cwd();
    if (process.env.AGENT_BRAIN_DEBUG) console.log("agent-brain opencode plugin loaded", defaultCwd);

    // Each session carries its own directory; the server's launch directory is
    // only a fallback for sessions we cannot look up.
    const sessionDirs = new Map<string, string>();
    const cwdFor = async (sessionID?: string): Promise<string> => {
      if (!sessionID) return defaultCwd;
      const cached = sessionDirs.get(sessionID);
      if (cached) return cached;
      try {
        const session = await ctx.session.get({ sessionID } as any);
        const info = (session as any)?.data ?? session;
        const directory = info?.location?.directory ?? info?.directory;
        if (typeof directory === "string" && directory) {
          sessionDirs.set(sessionID, directory);
          return directory;
        }
      } catch {
        // Fall back to the launch directory.
      }
      return defaultCwd;
    };
    const call = async (request: HookRequest, timeoutMs = 4000) => {
      const sessionID = typeof request.session === "string" ? request.session : undefined;
      const cwd =
        typeof request.cwd === "string" && request.cwd
          ? request.cwd
          : await cwdFor(sessionID);
      return runHook({ cwd, ...request }, timeoutMs);
    };

    // OpenCode runs the context hook before every model request and keeps none of
    // the changes, so what to inject is held here and added each time. The daemon
    // hands out rules only once, so they are kept per session; "" means none.
    const sessionRules = new Map<string, string>();
    // Recall for the latest prompt, injected without rewriting the stored message.
    const promptRecall = new Map<string, string>();

    // A session event always returns the rules, which restores them after a
    // restart or a compaction.
    const loadRules = async (sessionID: string) => {
      const response = await call({ event: "session", session: sessionID });
      if (response) sessionRules.set(sessionID, response.rules?.trim() ?? "");
    };

    await ctx.session.hook("prompt", async (event) => {
      const sessionID = event.sessionID;
      const original = typeof event.prompt?.text === "string" ? event.prompt.text : "";
      if (!sessionID || !original.trim()) return;
      // Before the prompt, so that its recall does not repeat the rules.
      if (!sessionRules.get(sessionID)) await loadRules(sessionID);
      const response = await call(
        {
          event: "prompt",
          session: sessionID,
          prompt: clip(original, MAX_TEXT),
        },
        7000,
      );
      // A rule added since the session started arrives with a prompt.
      const rules = response?.rules?.trim();
      if (rules) sessionRules.set(sessionID, rules);
      const recall = response?.recall?.trim();
      if (recall) promptRecall.set(sessionID, recall);
      else promptRecall.delete(sessionID);
    });

    await ctx.session.hook("context", async (event: any) => {
      const sessionID =
        typeof event?.sessionID === "string" ? event.sessionID : event?.session?.id;
      if (typeof sessionID !== "string") return;
      const system = event?.system;
      if (!Array.isArray(system)) return;
      if (!sessionRules.has(sessionID)) await loadRules(sessionID);
      const context = [sessionRules.get(sessionID), promptRecall.get(sessionID)]
        .filter(Boolean)
        .join("\n\n");
      if (context) system.push({ type: "text", text: context });
    });

    const controller = new AbortController();
    const tools = new Map<string, ToolCall>();
    const rememberTool = (id: string, name: string, input: unknown) => {
      tools.set(id, { name, input });
      if (tools.size > 500) {
        const first = tools.keys().next().value;
        if (first !== undefined) tools.delete(first);
      }
    };

    void (async () => {
      try {
        const types = [
          "session.tool.called",
          "session.tool.success",
          "session.tool.failed",
          "session.text.ended",
          "session.execution.failed",
          "session.idle",
          "session.compaction.ended",
          "session.deleted",
        ] as const;
        for await (const event of ctx.event.subscribe({
          types: types as unknown as string[],
          signal: controller.signal,
        })) {
          const data = (event as { data?: Record<string, any> }).data;
          const sessionID: string | undefined = data?.sessionID;
          if (!sessionID) continue;
          switch (event.type) {
            case "session.tool.called": {
              if (typeof data.id === "string" && typeof data.name === "string") {
                rememberTool(data.id, data.name, data.input);
              }
              break;
            }
            case "session.tool.success": {
              const callInfo = tools.get(data.id);
              const name = callInfo?.name || "tool";
              const body = clip(toolContent(data.content), MAX_TOOL_TEXT);
              void call({
                event: "events",
                session: sessionID,
                events: [
                  {
                    kind: "tool",
                    role: "tool",
                    text: toolText(name, callInfo?.input, "ok", body),
                  },
                ],
              });
              break;
            }
            case "session.tool.failed": {
              const callInfo = tools.get(data.id);
              const name = callInfo?.name || "tool";
              const body = clip(toolContent(data.error ?? data.content), MAX_TOOL_TEXT);
              void call({
                event: "events",
                session: sessionID,
                events: [
                  {
                    kind: "tool",
                    role: "tool",
                    text: toolText(name, callInfo?.input, "error", body),
                  },
                ],
              });
              break;
            }
            case "session.text.ended": {
              const text = clip(data.text, MAX_TEXT);
              if (!text.trim()) break;
              void call({
                event: "events",
                session: sessionID,
                events: [
                  {
                    kind: "assistant",
                    role: "assistant",
                    text,
                    at: typeof event.created === "number" ? new Date(event.created).toISOString() : undefined,
                  },
                ],
              });
              break;
            }
            case "session.execution.failed":
            case "session.idle": {
              void call({ event: "stop", session: sessionID });
              break;
            }
            case "session.compaction.ended": {
              // Fetch the rules again: the session may have retired some.
              sessionRules.delete(sessionID);
              break;
            }
            case "session.deleted": {
              sessionRules.delete(sessionID);
              promptRecall.delete(sessionID);
              const cwd = sessionDirs.get(sessionID);
              sessionDirs.delete(sessionID);
              void call({
                event: "end",
                session: sessionID,
                ...(cwd ? { cwd } : {}),
              });
              break;
            }
          }
        }
      } catch (error) {
        if (!controller.signal.aborted && process.env.AGENT_BRAIN_DEBUG) {
          console.error("agent-brain opencode event subscription failed", error);
        }
      }
    })();

    return () => controller.abort();
  },
});
