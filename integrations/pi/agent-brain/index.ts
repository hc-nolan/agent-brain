import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

type HookEvent = {
  kind?: string;
  text: string;
  at?: string;
  turn?: number;
  side?: string;
  role?: string;
};

type HookRequest = {
  event: string;
  session?: string;
  cwd?: string;
  agent?: string;
  side?: string;
  prompt?: string;
  turn?: number;
  text?: string;
  kind?: string;
  role?: string;
  at?: string;
  events?: HookEvent[];
};

type HookResponse = {
  session?: string;
  event?: string;
  rules?: string;
  recall?: string;
  approxTokens?: number;
  turn?: number;
  captured?: number;
  queued?: boolean;
};

type ToolInput = Record<string, unknown>;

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

function iso(value?: number): string | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

function clip(text: string, limit: number): string {
  if (text.length <= limit) return text;
  return `${text.slice(0, limit)}\n...[truncated ${text.length - limit} chars]`;
}

function safeStringify(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function messageText(message: any): string {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part: any) => part && part.type === "text" && typeof part.text === "string")
    .map((part: any) => part.text)
    .join("\n");
}

// Plain text out of Pi's `{ content: [{ type: "text", text }], details }` envelope,
// so newlines stay newlines and FTS5 indexes the words they separate.
function resultText(result: any): string {
  if (typeof result === "string") return result;
  if (result === undefined || result === null) return "";
  if (Array.isArray(result?.content)) {
    const text = result.content
      .filter((part: any) => part && (part.type === "text" || typeof part.text === "string"))
      .map((part: any) => (typeof part.text === "string" ? part.text : ""))
      .join("\n");
    if (text) return text;
  }
  if (typeof result?.stdout === "string" || typeof result?.stderr === "string") {
    return [result.stdout, result.stderr]
      .filter((part: unknown) => typeof part === "string" && part.length > 0)
      .join("\n");
  }
  if (typeof result?.text === "string") return result.text;
  return safeStringify(result);
}

// The fields that say what a tool was asked to do: command, file, search pattern.
function toolInputText(args: unknown): string {
  if (args === undefined || args === null) return "";
  if (typeof args === "string") return clip(args, MAX_TOOL_INPUT);
  if (typeof args !== "object") return clip(String(args), MAX_TOOL_INPUT);
  const record = args as ToolInput;
  const parts: string[] = [];
  const pick = (keys: string[]): unknown => {
    for (const key of keys) {
      const value = record[key];
      if (typeof value === "string" && value.trim()) return value;
    }
    return undefined;
  };
  const command = pick(["command", "cmd"]);
  if (typeof command === "string") parts.push(command);
  const file = pick(["file_path", "filePath", "path"]);
  if (typeof file === "string") parts.push(file);
  const pattern = pick(["pattern", "query", "regex", "glob"]);
  if (typeof pattern === "string") parts.push(pattern);
  const url = pick(["url"]);
  if (typeof url === "string") parts.push(url);
  if (parts.length === 0) return clip(safeStringify(record), MAX_TOOL_INPUT);
  return clip(parts.join(" "), MAX_TOOL_INPUT);
}

function toolText(name: string, args: unknown, status: string, result: unknown): string {
  const input = toolInputText(args);
  const header = input ? `${name} ${input} (${status})` : `${name} (${status})`;
  return clip(`${header}: ${resultText(result)}`, MAX_TOOL_TEXT);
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
    const payload = { agent: "pi", ...request };
    const cmd = hookCommand();
    const child = spawn(cmd.command, cmd.args, {
      shell: cmd.shell,
      stdio: ["pipe", "pipe", "pipe"],
      env: process.env,
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill();
      finish(undefined);
    }, timeoutMs);
    (timer as { unref?: () => void }).unref?.();
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.on("error", (error) => {
      if (process.env.AGENT_BRAIN_DEBUG) console.error("agent-brain pi hook failed", error);
      finish(undefined);
    });
    child.on("close", (code) => {
      if (code !== 0) {
        if (process.env.AGENT_BRAIN_DEBUG) {
          console.error("agent-brain pi hook failed", stderr.trim() || `exit ${code}`);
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
    child.stdin.end(JSON.stringify(payload));
  });
}

// Fire and forget: tool and turn events must never block the TUI thread.
function fireHook(request: HookRequest): Promise<void> {
  return new Promise((resolve) => {
    try {
      const payload = { agent: "pi", ...request };
      const cmd = hookCommand();
      const child = spawn(cmd.command, cmd.args, {
        shell: cmd.shell,
        stdio: ["pipe", "ignore", "ignore"],
        env: process.env,
        detached: false,
      });
      const timer = setTimeout(() => child.kill(), 4000);
      (timer as { unref?: () => void }).unref?.();
      const done = () => {
        clearTimeout(timer);
        resolve();
      };
      child.on("error", done);
      child.on("close", done);
      child.stdin.on("error", () => {});
      child.stdin.end(JSON.stringify(payload));
    } catch (error) {
      if (process.env.AGENT_BRAIN_DEBUG) console.error("agent-brain pi hook failed", error);
      resolve();
    }
  });
}

function contextOf(ctx: ExtensionContext): { session: string; cwd: string } {
  const manager = ctx.sessionManager;
  return {
    session: manager.getSessionId(),
    cwd: manager.getCwd() || ctx.cwd || process.cwd(),
  };
}

export default function agentBrainExtension(pi: ExtensionAPI) {
  // pi-subagents runs each child as its own Pi process with this flag set.
  const subagent = process.env.PI_SUBAGENT_CHILD === "1";
  const side = subagent ? "subagent" : undefined;
  let currentTurn: number | undefined;
  // Standing rules from the session start, held until there is a prompt to carry them.
  let rules: string | undefined;
  // Tool inputs arrive on `tool_execution_start` and are joined on the end event.
  const toolInputs = new Map<string, unknown>();
  const pending = new Set<Promise<void>>();

  const requestFor = (
    ctx: ExtensionContext,
    request: Omit<HookRequest, "session" | "cwd" | "side">,
  ): HookRequest => {
    const { session, cwd } = contextOf(ctx);
    return { ...request, session, cwd, ...(side ? { side } : {}) };
  };
  const capture = (ctx: ExtensionContext, request: Omit<HookRequest, "session" | "cwd" | "side">, timeoutMs = 4000) =>
    runHook(requestFor(ctx, request), timeoutMs);
  const captureFire = (ctx: ExtensionContext, request: Omit<HookRequest, "session" | "cwd" | "side">) => {
    const promise = fireHook(requestFor(ctx, request)).finally(() => pending.delete(promise));
    pending.add(promise);
    return promise;
  };

  pi.on("session_start", async (_event, ctx) => {
    currentTurn = undefined;
    if (subagent) {
      captureFire(ctx, { event: "session" });
      return;
    }
    rules = (await capture(ctx, { event: "session" }))?.rules;
  });

  // A compaction summarizes the injected rules away, so ask for them again.
  pi.on("session_compact", async (_event, ctx) => {
    if (subagent) return;
    rules = (await capture(ctx, { event: "session" }))?.rules;
  });

  pi.on("before_agent_start", async (event, ctx) => {
    if (event.messageType !== "user" || !event.prompt?.trim()) return;
    if (subagent) {
      captureFire(ctx, {
        event: "events",
        events: [
          {
            kind: "user",
            role: "user",
            text: clip(event.prompt, MAX_TEXT),
          },
        ],
      });
      return;
    }
    const response = await capture(
      ctx,
      {
        event: "prompt",
        prompt: clip(event.prompt, MAX_TEXT),
      },
      7000,
    );
    currentTurn = response?.turn ?? ((currentTurn ?? 0) + 1);
    const context = [response?.rules ?? rules, response?.recall]
      .map((part) => part?.trim())
      .filter(Boolean)
      .join("\n\n");
    rules = undefined;
    if (!context) return;
    return {
      message: {
        customType: "agent-brain-recall",
        // Newlines keep providers that merge adjacent user parts from gluing
        // this block onto the user's own text.
        content: `\n${context}\n`,
        display: false,
      },
    };
  });

  pi.on("message_end", async (event, ctx) => {
    const message = event.message as any;
    if (message?.role !== "assistant") return;
    const text = clip(messageText(message), MAX_TEXT);
    if (!text.trim()) return;
    captureFire(ctx, {
      event: "events",
      events: [
        {
          kind: "assistant",
          role: "assistant",
          text,
          at: iso(message.timestamp),
          turn: currentTurn,
        },
      ],
    });
  });

  pi.on("tool_execution_start", async (event, _ctx) => {
    const id = (event as any)?.toolCallId;
    if (typeof id !== "string" || !id) return;
    toolInputs.set(id, (event as any).args);
    if (toolInputs.size > 500) {
      const first = toolInputs.keys().next().value;
      if (first !== undefined) toolInputs.delete(first);
    }
  });

  pi.on("tool_execution_end", async (event, ctx) => {
    const id = (event as any)?.toolCallId;
    const args = typeof id === "string" ? toolInputs.get(id) : undefined;
    if (typeof id === "string") toolInputs.delete(id);
    const name = (event as any)?.toolName || "tool";
    const status = (event as any)?.isError ? "error" : "ok";
    captureFire(ctx, {
      event: "events",
      events: [
        {
          kind: "tool",
          role: "tool",
          text: toolText(name, args, status, (event as any)?.result),
          turn: currentTurn,
        },
      ],
    });
  });

  pi.on("agent_settled", async (_event, ctx) => {
    captureFire(ctx, { event: "stop" });
  });

  pi.on("session_shutdown", async (event, ctx) => {
    if (event.reason === "reload") return;
    // Let in-flight event hooks land before the boundary that closes the session.
    await Promise.allSettled([...pending]);
    // A subagent is disposable: close its transcript without queuing reflection.
    if (subagent) {
      await capture(ctx, { event: "end" });
      return;
    }
    await capture(ctx, { event: "end" });
  });
}
