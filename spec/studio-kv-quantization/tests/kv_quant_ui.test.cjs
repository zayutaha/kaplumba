const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const htmlPath = process.env.STUDIO_TEST_HTML ||
  path.join(os.homedir(), ".kaplumba/bin/stack-s93/root/server/studio.html");
const source = fs.readFileSync(htmlPath, "utf8");
const script = source.match(/<script>"use strict";([\s\S]+?)<\/script>/)[1];

const section = (from, to) => {
  const start = script.indexOf(from);
  const end = script.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return script.slice(start, end);
};

test("studio.html exposes only supported bf16 and int8 KV cache options in Run Settings", () => {
  const selectMatch = source.match(/<select id="kvFormat">([\s\S]*?)<\/select>/);
  assert.ok(selectMatch, "#kvFormat select missing");
  assert.match(selectMatch[1], /value="bf16"/);
  assert.match(selectMatch[1], /value="int8"/);
  assert.doesNotMatch(selectMatch[1], /value="q[46]"/i);
});

function setup({ initialBackendKv = "bf16", failSwitch = false } = {}) {
  const calls = [];
  let backendKv = initialBackendKv;
  let switching = false;
  let ctxFromModel = initialBackendKv === "int8" ? 131072 : 65536;
  const storeMap = new Map();
  const nodes = new Map();
  const makeNode = (id) => ({
    id,
    value: "bf16",
    textContent: "",
    disabled: false,
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    focus() {},
    onchange: null,
  });
  for (const id of ["#kvFormat", "#kvHint", "#ctxInfo", "#input"]) nodes.set(id, makeNode(id));

  const context = {
    Map, Set, Array, Object, Promise, Error, Date, Math, JSON, Number, String, Boolean, RegExp,
    location: { protocol: "http:", hostname: "127.0.0.1" },
    MODEL_MANAGER: "http://127.0.0.1:18822",
    S: { kvFormat: "bf16", apiKey: "" },
    saveS() { storeMap.set("settings", JSON.stringify(context.S)); },
    store: {
      get: (k, d) => storeMap.has(k) ? JSON.parse(storeMap.get(k)) : d,
      set: (k, v) => storeMap.set(k, JSON.stringify(v)),
    },
    $: (sel) => nodes.get(sel) || null,
    chat: null,
    temp: false,
    busy: null,
    sending: false,
    ready: true,
    model: { id: "local/inkling-2-mini" },
    setupFailed: false,
    ctxLen: ctxFromModel,
    draftMemory: { memoryEnabled: true, projectId: null },
    chatEpoch: 0,
    files: [],
    toasts: [],
    toast(msg) { context.toasts.push(msg); },
    cancelChatPurge() {},
    stop() {},
    resetLane() {},
    renderThread() {},
    renderRecents() {},
    prunePdfData() {},
    prepareImages() {},
    renderCtx() { nodes.get("#ctxInfo").textContent = String(context.ctxLen); },
    purgeSharedPrefix() { calls.push({ url: "purgeSharedPrefix" }); },
    warmPrefix() { calls.push({ url: "warmPrefix" }); return Promise.resolve(true); },
    poll: async () => {
      context.ctxLen = backendKv === "int8" ? 131072 : 65536;
      context.model = { id: "local/inkling-2-mini", max_model_len: context.ctxLen };
    },
    input: { focus() {} },
    setTimeout,
    clearTimeout,
    fetch: async (url, opts = {}) => {
      calls.push({ url, method: opts.method || "GET", body: opts.body ? JSON.parse(opts.body) : null });
      if (url.endsWith("/status")) {
        return {
          ok: true,
          json: async () => ({
            ready: true,
            switching,
            kv_format: backendKv,
            error: failSwitch ? "simulated failure" : null,
          }),
        };
      }
      if (url.endsWith("/kv-format")) {
        const req = JSON.parse(opts.body);
        if (req.kv_format === backendKv) {
          return { ok: true, status: 200, json: async () => ({ kv_format: backendKv, unchanged: true }) };
        }
        if (failSwitch) {
          return { ok: false, status: 500, json: async () => ({ error: "simulated start failure" }) };
        }
        backendKv = req.kv_format;
        ctxFromModel = backendKv === "int8" ? 131072 : 65536;
        switching = false;
        return { ok: true, status: 202, json: async () => ({ switching: true, kv_format: req.kv_format }) };
      }
      throw new Error("Unexpected fetch: " + url);
    },
  };
  const helperCode = [
    section("var __async =", "const $ ="),
    section("let liveKvFormat =", "let PROFILES ="),
    section("function newChat(projectId)", "function prunePdfData()"),
  ].join("\n");
  vm.createContext(context);
  vm.runInContext(helperCode, context);
  context.syncKvHint();
  return { context, calls, nodes, getBackendKv: () => backendKv };
}

test("changing KV format during an active chat defers reload until next newChat and doubles ctxLen", async () => {
  const { context, calls, nodes, getBackendKv } = setup({ initialBackendKv: "bf16" });
  context.chat = { id: "c1", msgs: [{ role: "user", content: "active" }] };

  context.S.kvFormat = "int8";
  context.saveS();
  context.syncKvHint();

  assert.equal(getBackendKv(), "bf16", "active chat must not reload immediately");
  assert.equal(calls.length, 0);
  assert.match(nodes.get("#kvHint").textContent, /Pending: Q8 \/ Int8/);

  context.newChat();
  await new Promise((r) => setTimeout(r, 600));

  assert.equal(getBackendKv(), "int8", "newChat must trigger backend switch to int8");
  assert.equal(context.ctxLen, 131072, "ctxLen must double to 131072 for int8");
  assert.ok(calls.some((c) => c.url.endsWith("/kv-format") && c.body.kv_format === "int8"));
  assert.ok(calls.some((c) => c.url === "warmPrefix"), "newChat must re-warm prefix after reload");
});

test("failed KV format reload rolls back selection to live backend format", async () => {
  const { context, nodes, getBackendKv } = setup({ initialBackendKv: "bf16", failSwitch: true });
  context.S.kvFormat = "int8";
  context.syncKvHint();

  const reloaded = await context.applyPendingKvFormat();
  assert.equal(reloaded, false);
  assert.equal(getBackendKv(), "bf16");
  assert.equal(context.S.kvFormat, "bf16");
  assert.match(nodes.get("#kvHint").textContent, /Active: BF16/);
});
