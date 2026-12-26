import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { registerHooks } from "node:module";
import os from "node:os";
import path from "node:path";

// OpenCode provides the plugin package; `define` only hands the object back.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier !== "@opencode/plugin") return next(specifier, context);
    const source = "export const Plugin = { define: (plugin) => plugin };";
    return { url: `data:text/javascript,${encodeURIComponent(source)}`, shortCircuit: true };
  },
});

// Stands in for `agent-brain hook`: like the daemon, it gives the rules to a
// session event and not again with a prompt.
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agent-brain-opencode-"));
const body = `const request = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const response = { session: request.session, event: request.event };
if (request.event === "session") response.rules = "RULES";
if (request.event === "prompt") response.recall = request.prompt === "ok" ? "" : "recall: " + request.prompt;
console.log(JSON.stringify(response));
`;
let fake;
if (process.platform === "win32") {
  const script = path.join(dir, "fake.cjs");
  fs.writeFileSync(script, body);
  fake = path.join(dir, "agent-brain.cmd");
  fs.writeFileSync(fake, `@echo off\r\n"${process.execPath}" "${script}" %*\r\n`);
} else {
  fake = path.join(dir, "agent-brain");
  fs.writeFileSync(fake, `#!${process.execPath}\n${body}`, { mode: 0o755 });
}
process.env.AGENT_BRAIN_BIN = fake;

const { default: plugin } = await import("./agent-brain/index.ts");

async function load() {
  const hooks = {};
  const stop = await plugin.setup({
    location: { directory: dir },
    session: {
      get: async () => ({ location: { directory: dir } }),
      hook: async (name, callback) => {
        hooks[name] = callback;
      },
    },
    event: { subscribe: async function* () {} },
  });
  return {
    stop,
    prompt: (text) => hooks.prompt({ sessionID: "s1", prompt: { text } }),
    // One model request: a fresh system array, as OpenCode builds it.
    request: async () => {
      const event = { sessionID: "s1", system: [{ type: "text", text: "agent" }] };
      await hooks.context(event);
      return event.system.map((part) => part.text);
    },
  };
}

test.after(() => fs.rmSync(dir, { recursive: true, force: true }));

test("every model request carries the rules and the latest recall", async () => {
  const opencode = await load();
  await opencode.prompt("first");
  const expected = ["agent", "RULES\n\nrecall: first"];
  assert.deepEqual(await opencode.request(), expected);
  assert.deepEqual(await opencode.request(), expected);

  await opencode.prompt("second");
  assert.deepEqual(await opencode.request(), ["agent", "RULES\n\nrecall: second"]);

  await opencode.prompt("ok");
  assert.deepEqual(await opencode.request(), ["agent", "RULES"]);
  opencode.stop();
});

test("a restarted plugin asks for the rules again", async () => {
  const opencode = await load();
  assert.deepEqual(await opencode.request(), ["agent", "RULES"]);
  opencode.stop();
});
