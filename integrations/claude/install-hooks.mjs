#!/usr/bin/env node
// Idempotently install the Claude Code hook entries for agent-brain and register
// its MCP server.
//
//   install-hooks.mjs [--settings <path>] [--mcp-config <path>] [--mcp-bin <path>] [--dry-run]
//
// With --settings alone, the MCP config is left untouched.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const adapter = path.join(here, "agent-brain-hook.mjs");
const args = process.argv.slice(2);
let settingsPath = path.join(
  process.env.CLAUDE_CONFIG_DIR || path.join(os.homedir(), ".claude"),
  "settings.json",
);
let dryRun = false;
let customSettings = false;
let mcpConfigPath;
let mcpBin;
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === "--settings" && args[i + 1]) {
    settingsPath = path.resolve(args[++i]);
    customSettings = true;
  } else if (args[i].startsWith("--settings=")) {
    settingsPath = path.resolve(args[i].slice("--settings=".length));
    customSettings = true;
  } else if (args[i] === "--mcp-config" && args[i + 1]) {
    mcpConfigPath = path.resolve(args[++i]);
  } else if (args[i] === "--mcp-bin" && args[i + 1]) {
    mcpBin = path.resolve(args[++i]);
  } else if (args[i] === "--dry-run") {
    dryRun = true;
  } else if (!args[i].startsWith("--")) {
    settingsPath = path.resolve(args[i]);
    customSettings = true;
  }
}
if (!mcpConfigPath && !customSettings) {
  // Claude keeps .claude.json in the home directory unless CLAUDE_CONFIG_DIR moves it.
  mcpConfigPath = path.join(process.env.CLAUDE_CONFIG_DIR || os.homedir(), ".claude.json");
}

function findMcpBin() {
  const exe = process.platform === "win32" ? ".exe" : "";
  const dirs = [...(process.env.PATH || "").split(path.delimiter), path.join(os.homedir(), ".local", "bin")];
  return dirs
    .filter((dir) => path.isAbsolute(dir))
    .map((dir) => path.join(dir, `agent-brain-mcp${exe}`))
    .find((file) => fs.existsSync(file));
}

function registerMcp() {
  if (!mcpConfigPath) return;
  // An existing entry keeps its command unless --mcp-bin asks otherwise.
  let config = {};
  if (fs.existsSync(mcpConfigPath)) {
    try {
      const text = fs.readFileSync(mcpConfigPath, "utf8");
      config = text.trim() ? JSON.parse(text) : {};
    } catch (error) {
      console.error(`agent-brain: ${mcpConfigPath} is not valid JSON; not modifying it: ${error.message}`);
      process.exitCode = 1;
      return;
    }
  }
  const isObject = (value) => value && typeof value === "object" && !Array.isArray(value);
  if (!isObject(config) || (config.mcpServers !== undefined && !isObject(config.mcpServers))) {
    console.error(`agent-brain: ${mcpConfigPath} is not an MCP config object; not modifying it`);
    process.exitCode = 1;
    return;
  }
  const existing = config.mcpServers?.["agent-brain"];
  if (existing && (!mcpBin || existing.command === mcpBin)) {
    console.log(`agent-brain: MCP server already registered in ${mcpConfigPath}`);
    return;
  }
  const command = mcpBin || findMcpBin();
  if (!command) {
    console.error("agent-brain: agent-brain-mcp not found; install it or pass --mcp-bin to register the MCP server");
    return;
  }
  if (dryRun) {
    console.error(`agent-brain: would register ${command} in ${mcpConfigPath}`);
    return;
  }
  config.mcpServers ??= {};
  config.mcpServers["agent-brain"] = { ...existing, type: "stdio", command, args: existing?.args ?? [] };
  const mode = fs.existsSync(mcpConfigPath) ? fs.statSync(mcpConfigPath).mode & 0o777 : 0o600;
  fs.mkdirSync(path.dirname(mcpConfigPath), { recursive: true });
  const tmp = `${mcpConfigPath}.agent-brain.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(config, null, 2)}\n`, { mode });
  fs.renameSync(tmp, mcpConfigPath);
  console.log(`agent-brain: registered the MCP server in ${mcpConfigPath}`);
}

function shellQuote(value) {
  if (process.platform === "win32") {
    // cmd.exe and Git Bash both read double quotes; single quotes mean nothing to cmd.
    return `"${value}"`;
  }
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

const node = process.execPath;
const specs = [
  { event: "SessionStart", matcher: "startup|resume|clear|compact", arg: "session" },
  { event: "UserPromptSubmit", arg: "prompt" },
  { event: "PostToolUse", matcher: "*", arg: "tool" },
  { event: "PostToolUseFailure", matcher: "*", arg: "tool" },
  { event: "Stop", arg: "stop" },
  { event: "SessionEnd", arg: "end" },
];

let settings = {};
if (fs.existsSync(settingsPath)) {
  const text = fs.readFileSync(settingsPath, "utf8");
  try {
    settings = text.trim() ? JSON.parse(text) : {};
  } catch (error) {
    console.error(`agent-brain: ${settingsPath} is not valid JSON; not modifying it: ${error.message}`);
    process.exit(1);
  }
}
if (!settings || typeof settings !== "object" || Array.isArray(settings)) {
  console.error(`agent-brain: ${settingsPath} must contain a JSON object`);
  process.exit(1);
}
settings.hooks ??= {};
if (typeof settings.hooks !== "object" || Array.isArray(settings.hooks)) {
  console.error(`agent-brain: ${settingsPath} hooks must be an object`);
  process.exit(1);
}

let changed = 0;
for (const spec of specs) {
  const command = `${shellQuote(node)} ${shellQuote(adapter)} ${spec.arg}`;
  const groups = (settings.hooks[spec.event] ??= []);
  let found = false;
  for (const group of groups) {
    if (!Array.isArray(group?.hooks)) continue;
    for (const hook of group.hooks) {
      if (typeof hook?.command !== "string") continue;
      if (!hook.command.includes("agent-brain-hook.mjs")) continue;
      if (!new RegExp(`\\s${spec.arg}$`).test(hook.command.trim())) continue;
      found = true;
      if (hook.command !== command) {
        hook.command = command;
        changed += 1;
      }
    }
  }
  if (found) continue;
  const hook = { type: "command", command, timeout: 10 };
  const group = spec.matcher ? { matcher: spec.matcher, hooks: [hook] } : { hooks: [hook] };
  groups.push(group);
  changed += 1;
}

function stripAgentBrainHooks(settings) {
  if (!settings || typeof settings !== "object" || Array.isArray(settings)) return 0;
  const hooks = settings.hooks;
  if (!hooks || typeof hooks !== "object" || Array.isArray(hooks)) return 0;
  let removed = 0;
  for (const event of Object.keys(hooks)) {
    const groups = hooks[event];
    if (!Array.isArray(groups)) continue;
    const keptGroups = [];
    for (const group of groups) {
      if (!Array.isArray(group?.hooks)) {
        keptGroups.push(group);
        continue;
      }
      const keptHooks = group.hooks.filter((hook) => {
        if (typeof hook?.command !== "string" || !hook.command.includes("agent-brain-hook.mjs")) return true;
        removed += 1;
        return false;
      });
      if (keptHooks.length === group.hooks.length) keptGroups.push(group);
      else if (keptHooks.length > 0) keptGroups.push({ ...group, hooks: keptHooks });
    }
    if (keptGroups.length === 0 && groups.length > 0) delete hooks[event];
    else if (keptGroups.length > 0) hooks[event] = keptGroups;
  }
  return removed;
}

// A stale settings.local.json in the same directory wins over settings.json when
// Claude starts there, and its old agent-brain paths fail every hook.
function cleanSibling() {
  const sibling = path.join(path.dirname(settingsPath), "settings.local.json");
  if (sibling === settingsPath || !fs.existsSync(sibling)) return 0;
  let local;
  try {
    const text = fs.readFileSync(sibling, "utf8");
    local = text.trim() ? JSON.parse(text) : {};
  } catch (error) {
    console.error(`agent-brain: ${sibling} is not valid JSON; not modifying it: ${error.message}`);
    return 0;
  }
  const removed = stripAgentBrainHooks(local);
  if (removed === 0) return 0;
  const tmp = `${sibling}.agent-brain.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(local, null, 2)}\n`, { mode: 0o600 });
  fs.renameSync(tmp, sibling);
  return removed;
}

if (dryRun) {
  console.log(JSON.stringify(settings, null, 2));
  const sibling = path.join(path.dirname(settingsPath), "settings.local.json");
  if (sibling !== settingsPath && fs.existsSync(sibling)) {
    try {
      const text = fs.readFileSync(sibling, "utf8");
      const local = text.trim() ? JSON.parse(text) : {};
      const removed = stripAgentBrainHooks(local);
      if (removed > 0) {
        console.error(`agent-brain: would remove ${removed} stale hook(s) from ${sibling}`);
      }
    } catch {
      // Invalid sibling JSON is reported on the real run; a dry run only previews.
    }
  }
  registerMcp();
  process.exit();
}
if (changed > 0) {
  fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
  const tmp = `${settingsPath}.agent-brain.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(settings, null, 2)}\n`, { mode: 0o600 });
  fs.renameSync(tmp, settingsPath);
}
const removed = cleanSibling();
if (changed === 0) {
  console.log(`agent-brain: Claude hooks already installed in ${settingsPath}`);
} else {
  console.log(`agent-brain: installed ${changed} Claude hook(s) in ${settingsPath}`);
}
if (removed > 0) {
  console.log(`agent-brain: removed ${removed} stale hook(s) from settings.local.json`);
}
registerMcp();
