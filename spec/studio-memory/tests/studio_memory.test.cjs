const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(process.env.STUDIO_TEST_HTML ||
  path.join(os.homedir(), ".kaplumba/bin/stack-s93/root/server/studio.html"), "utf8");
const script = source.match(/<script>"use strict";([\s\S]+?)<\/script>/)[1];
const section = (from, to) => {
  const start = script.indexOf(from);
  const end = script.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return script.slice(start, end);
};

class Element {
  constructor(tag = "div", textContent = "") {
    this.tag = tag;
    this.textContent = textContent;
    this.children = [];
    this.attributes = new Map();
    this.style = {};
    this.value = "";
    this.isConnected = true;
    this.classList = { contains: () => false, add() {} };
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this.attributes.set(key, value); }
  focus() {}
  click() { this.clicked = true; }
  remove() { this.isConnected = false; }
  getBoundingClientRect() { return { left: 0, bottom: 0 }; }
  querySelector(key) {
    this.selectors ||= new Map();
    if (!this.selectors.has(key)) this.selectors.set(key, new Element());
    return this.selectors.get(key);
  }
}

function setup({ memoryAvailable = true, exercisePurge = false, exerciseBoot = false } = {}) {
  const elements = new Element();
  const storeData = new Map();
  const calls = [];
  const project = { id: "project-a", name: "Research" };
  const tools = ["memory", "find_urls"].map((name) => ({
    name, group: name === "memory" ? "memory" : "search",
    schema: { type: "function", function: { name, parameters: { type: "object", properties: {} } } },
  }));
  let projects = [project];
  let memories = [{ id: "m1", text: "Old personal note", project_id: null }];
  let generation = "a";
  let failure = false;
  let popup;
  let cache;
  const tokenize = (body) => Array.from(JSON.stringify([body.tools, ...body.messages]), (char) => char.codePointAt(0));
  function matchingTokens(body, tokens) {
    if (!cache || cache.salt !== body.cache_salt) return 0;
    let length = 0;
    while (length < tokens.length && tokens[length] === cache.tokens[length]) length++;
    return length;
  }
  const context = vm.createContext({
    setTimeout, clearTimeout, URL, AbortController, TextDecoder,
    input: elements.querySelector("#input"),
    $: (key) => elements.querySelector(key),
    el: (tag, _, text) => new Element(tag, text),
    document: { body: new Element() },
    popup: () => popup = new Element(), closePop() {},
    icon: () => "", auth: () => ({}), toast() {}, confirm: () => true, prompt: () => "New project",
    store: {
      get: (key, fallback) => storeData.get(key) ?? fallback,
      set: (key, value) => storeData.set(key, JSON.parse(JSON.stringify(value)))
    },
    cancelChatPurge() {}, resetLane() {}, renderThread() {}, renderRecents() {}, prunePdfData() {},
    prepareImages() {}, renderCtx() {}, purgeSharedPrefix() {}, syncTemp() {}, hydratePdfs: async () => {},
    stop() {}, isNarrow: () => false, mediaFailed: () => false,
    composed: () => elements.querySelector("#input").value.trim(), updateSend() {}, forgetMediaWarmup() {},
    renderFiles() {}, autosize() {}, msgNode: () => new Element(),
    thread: new Element(), prepCtl: {}, prepGen: { pdf: 0 }, TA: {},
    generate() {
      const completion = vm.runInContext("requestBody(toolSchemas(), chat)", context);
      const call = { completion };
      if (exercisePurge || exerciseBoot) {
        const tokens = tokenize(completion);
        call.cachedTokens = matchingTokens(completion, tokens);
        cache = { salt: completion.cache_salt, tokens };
      }
      calls.push(call);
      return Promise.resolve();
    },
    apiMessages: (message) => [{ role: message.role, content: message.content }],
    researchFollowUp: () => false, quickAnswerEnabled: () => false,
    ready: true, model: { id: "Model 1" }, caps: { tools: true }, FIELDS: [], TOOLS: tools, profile: null,
    S: { system: "Custom instructions", vals: {}, perm: "off" }, ctxLen: 8192, files: [],
    fetch: async (url, options) => {
      const body = options.body && JSON.parse(options.body);
      calls.push({ url, method: options.method, body });
      let data;
      if (url === "/apply-template") {
        data = { prompt_tokens: tokenize(body) };
      } else if (exerciseBoot && url === "/v1/chat/completions") {
        assert.equal(body._splash_prefill_only, true);
        cache = { salt: body.cache_salt, tokens: tokenize(body) };
        return { ok: true, body: { getReader: () => ({ read: async () => ({ done: true }) }) } };
      } else if (url === "/v1/cache/purge") {
        const kept = matchingTokens(body, body.tokens);
        cache = { salt: body.cache_salt, tokens: body.tokens.slice(0, kept) };
        data = { kept };
      } else if (url === "/studio/tools") {
        data = { tools, memory_available: memoryAvailable };
      } else if (url.startsWith("/studio/memory-epoch")) {
        const scope = new URL("http://localhost" + url).searchParams.get("project_id");
        data = {
          block: memories.filter((m) => !m.project_id || m.project_id === scope).map((m) => m.text).join("\n"),
          digest: generation.repeat(64),
        };
        if (failure) return { ok: false, json: async () => ({ error: { message: "failed" } }) };
      } else if (url === "/studio/tool") {
        const args = JSON.parse(body.arguments);
        const project_id = args.scope === "project" ? body.memory_chat.project_id : null;
        if (args.action === "save") {
          memories.push({ id: "from-tool", text: args.text, project_id });
          generation = "d";
        } else if (args.action === "update") {
          memories.find((m) => m.id === args.memory_id && m.project_id === project_id).text = args.text;
          generation = "e";
        } else if (args.action === "delete") {
          memories = memories.filter((m) => m.id !== args.memory_id || m.project_id !== project_id);
          generation = "f";
        }
        data = { ok: true, output: "Memory tool succeeded" };
      } else if (url === "/studio/projects") {
        if (options.method === "POST") projects.push({ id: "project-new", name: body.name });
        data = { projects: [...projects] };
      } else if (url.startsWith("/studio/projects/") && options.method === "DELETE") {
        projects = projects.filter((item) => item.id !== url.split("/").pop());
      } else if (options.method === "GET") {
        const scope = new URL("http://localhost" + url).searchParams.get("project_id");
        data = { memories: memories.filter((m) => m.project_id === scope) };
      } else if (options.method === "POST") {
        memories.push({ ...body, id: "new" });
      } else if (options.method === "PATCH") {
        memories.find((m) => m.id === url.split("/").pop()).text = body.text;
        generation = "b";
      } else if (options.method === "DELETE") {
        memories = memories.filter((m) => m.id !== url.split("/").pop());
        generation = "c";
      }
      return { ok: true, json: async () => data || {} };
    }
  });
  new vm.Script(script, { filename: "studio.html" });
  vm.runInContext([
    section("var __defProp", "const $"),
    section("let index = ", "function cancelChatPurge"),
    section("function persist(", "/* Single source of truth"),
    section("function openChat(", "function prunePdfData("),
    section("function refreshToolGuidance(", "function researchFollowUp("),
    section("function toolOff(", "const MEDIA_CONTEXT"),
    section("const STUDIO_STYLE", "// Last tool round"),
    section("function gatewayTool(", "function runCall("),
    section("function send()", "function updateSend()"),
    section("let projects = [];", '$("#file").onchange'),
    section("function toggleTemp()", '$("#tabBtn").onclick'),
    exercisePurge ? section("function cancelChatPurge(", "function upgrade(") : "",
    exercisePurge ? section("function promptTokens(", "function runPrefill(") : "",
    exerciseBoot ? section("function warmPrefix(", "setTimeout(bootDone, 18e4)") : "",
  ].join("\n"), context);
  vm.runInContext("const upgrade = (message) => message;", context);
  return {
    exec: (code) => vm.runInContext(code, context),
    calls, elements, storeData,
    menu() {
      const button = elements.querySelector("#attach");
      button.onclick({ currentTarget: button });
      return popup;
    },
    setDraft: (message) => { elements.querySelector("#input").value = message; },
    failSnapshot: () => { failure = true; }
  };
}

test("regular and temporary chats can opt out of Memory, and legacy chats have no snapshot", async () => {
  for (const temporary of [false, true]) {
    const app = setup();
    if (temporary) app.elements.querySelector("#tempBtn").onclick();
    assert.equal(app.exec("draftMemory.memoryEnabled"), true);
    const toggle = app.menu().querySelector("[data-memory]");
    assert.equal(toggle.disabled, false);
    toggle.onclick();
    assert.equal(app.exec("draftMemory.memoryEnabled"), false);
    app.setDraft("Hello");
    await app.exec("send()");
    const { completion } = app.calls.at(-1);
    assert.equal(completion.cache_salt, "inkling-studio-system-prefix-v1:nomem");
    assert.deepEqual(Array.from(completion.tools, (tool) => tool.function.name), ["find_urls"]);
    assert.equal((await app.exec('postTool({ name: "memory", args: "{}" }, true)')).denied, true);
    assert.equal(app.calls.some((call) => call.url?.includes("memory-epoch")), false);
    assert.equal(app.exec('requestBody([], { msgs: [] }).cache_salt'), "inkling-studio-system-prefix-v1:nomem");
    app.exec("newChat()");
    assert.equal(app.exec("draftMemory.memoryEnabled"), true);
  }
});

test("first send freezes selected project and personal memories across reload and model switch", async () => {
  const app = setup();
  await app.exec('memoryApi("/memories", "POST", { text: "Project note", project_id: "project-a" })');
  await app.exec("loadProjects()");
  const choice = app.menu().querySelector("[data-project-choice]").children[1];
  choice.value = "project-a";
  choice.onchange();
  app.setDraft("Hello");
  await app.exec("send()");
  const first = app.calls.at(-1).completion;
  assert.match(first.messages[0].content, /Custom instructions[\s\S]*Old personal note\nProject note/);
  assert.match(first.cache_salt, /:mem-a{64}$/);
  assert.equal(app.storeData.get("index")[0].memoryEnabled, true);
  assert.equal(app.storeData.get("index")[0].projectId, "project-a");
  assert.equal(app.menu().querySelector("[data-memory]").disabled, true);
  assert.ok(app.calls.some((call) => call.url === "/studio/memory-epoch?project_id=project-a"));
  await app.exec('memoryApi("/memories/m1", "PATCH", { text: "Edited note" })');
  await app.exec('memoryApi("/memories/new", "DELETE")');
  app.exec('chat = null; index = store.get("index"); openChat(index[0].id); model = { id: "Model 2" }');
  app.setDraft("Continue");
  await app.exec("send()");
  const continued = app.calls.at(-1).completion;
  assert.equal(continued.model, "Model 2");
  assert.equal(continued.messages[0].content, first.messages[0].content);
  assert.equal(continued.cache_salt, first.cache_salt);
  assert.equal(app.calls.filter((call) => call.url?.includes("memory-epoch")).length, 1);
  app.exec('newChat()');
  assert.equal(app.exec("draftMemory.memoryEnabled"), true);
  app.setDraft("Fresh conversation");
  await app.exec("send()");
  const next = app.calls.at(-1).completion;
  assert.match(next.messages[0].content, /Edited note/);
  assert.doesNotMatch(next.messages[0].content, /Old personal note|Project note/);
  assert.match(next.cache_salt, /:mem-c{64}$/);
});

test("failed snapshot leaves the draft intact and sends no chat request", async () => {
  const app = setup();
  app.setDraft("Keep this");
  app.failSnapshot();
  await app.exec("send()");
  assert.equal(app.exec("input.value"), "Keep this");
  assert.equal(app.exec("chat"), null);
  assert.ok(!app.calls.some((call) => call.completion));
});

test("Studio boot and refresh warm the destination memory prefix before the first send", async () => {
  for (const projectId of [null, "project-a"]) {
    const app = setup({ exerciseBoot: true });
    if (projectId) {
      await app.exec('memoryApi("/memories", "POST", { text: "Project note", project_id: "project-a" })');
      app.exec('newChat("project-a")');
    }
    const start = app.calls.length;
    await app.exec("bootGate(); bootWarm");
    const boot = app.calls.slice(start);
    const epochUrl = "/studio/memory-epoch" + (projectId ? "?project_id=" + projectId : "");
    assert.deepEqual(boot.map((call) => call.url), [epochUrl, "/v1/chat/completions"]);
    const warm = boot[1].body;
    assert.match(warm.cache_salt, /:mem-a{64}$/);
    assert.equal(warm._splash_prefill_only, true);
    assert.match(warm.messages[0].content, projectId ? /Old personal note\nProject note$/ : /Old personal note$/);

    app.setDraft("First question after refresh");
    await app.exec("send()");
    const { completion, cachedTokens } = app.calls.at(-1);
    assert.equal(completion.cache_salt, warm.cache_salt);
    assert.deepEqual(JSON.parse(JSON.stringify(completion.messages[0])), warm.messages[0]);
    assert.deepEqual(JSON.parse(JSON.stringify(completion.tools)), warm.tools);
    const prefixLength = Array.from(JSON.stringify([warm.tools, warm.messages[0]])).length - 1;
    assert.ok(cachedTokens >= prefixLength, "First send must reuse the prefix through the saved memories");
  }
});

test("Studio boot skips warming when the destination memory lookup fails", async () => {
  const app = setup({ exerciseBoot: true });
  app.failSnapshot();
  await app.exec("bootGate(); bootWarm");
  assert.deepEqual(app.calls.map((call) => call.url), ["/studio/memory-epoch"]);
});

test("Studio boot drops a warmup when the destination changes during memory lookup", async () => {
  const app = setup({ exerciseBoot: true });
  await app.exec('bootGate(); newChat("project-a"); bootWarm');
  assert.deepEqual(app.calls.map((call) => call.url), ["/studio/memory-epoch"]);
});

test("Studio boot uses an open chat's frozen memory even after notes are edited", async () => {
  const app = setup({ exerciseBoot: true });
  app.setDraft("Original question");
  await app.exec("send()");
  const first = app.calls.at(-1).completion;
  await app.exec('memoryApi("/memories/m1", "PATCH", { text: "Edited note" })');
  app.exec('chat = null; index = store.get("index"); openChat(index[0].id)');
  const start = app.calls.length;
  await app.exec("bootGate(); bootWarm");
  const boot = app.calls.slice(start);
  assert.deepEqual(boot.map((call) => call.url), ["/v1/chat/completions"]);
  assert.equal(boot[0].body.cache_salt, first.cache_salt);
  assert.equal(boot[0].body.messages[0].content, first.messages[0].content);
});

test("consecutive new chats preserve and reuse the same saved-memory prefix", async () => {
  const app = setup({ exercisePurge: true });
  const salt = "inkling-studio-system-prefix-v1:mem-" + "a".repeat(64);
  app.setDraft("Old conversation");
  await app.exec("send()");
  let keptTokens;

  for (const message of ["Fresh question", "Another question"]) {
    const start = app.calls.length;
    app.exec("newChat()");
    await new Promise(setImmediate);
    const requests = app.calls.slice(start);
    const template = requests.find((call) => call.url === "/apply-template");
    const purge = requests.find((call) => call.url === "/v1/cache/purge");
    assert.equal(purge?.body.cache_salt, salt, "New Chat must keep the destination memory salt");
    assert.match(template.body.messages[0].content, /Old personal note/);
    assert.deepEqual(template.body.messages.filter((message) => message.role === "user").map((message) => message.content), ["x"]);
    if (keptTokens) assert.deepEqual(purge.body.tokens, keptTokens);
    keptTokens = purge.body.tokens;

    app.setDraft(message);
    await app.exec("send()");
    const { completion, cachedTokens } = app.calls.at(-1);
    assert.equal(completion.cache_salt, salt);
    assert.ok(cachedTokens > 0, "The next chat must reuse the retained prefix");
  }
});

test("temporary chats reuse the regular saved-memory prefix in Personal and Project scopes", async () => {
  for (const projectId of [null, "project-a"]) {
    const app = setup({ exercisePurge: true });
    await app.exec('memoryApi("/memories", "POST", { text: "Project note", project_id: "project-a" })');
    if (projectId) {
      await app.exec("loadProjects()");
      app.exec('newChat("project-a")');
    }
    app.setDraft("Regular question");
    await app.exec("send()");
    const regular = app.calls.at(-1).completion;
    const saved = new Map(app.storeData);

    const start = app.calls.length;
    app.elements.querySelector("#tempBtn").onclick();
    if (projectId) app.elements.querySelector("#projects").children[0].children[0].onclick();
    assert.equal(app.exec("draftMemory.memoryEnabled"), true);
    assert.equal(app.exec("draftMemory.projectId"), projectId);
    const menu = app.menu();
    assert.equal(menu.querySelector("[data-memory]").disabled, false);
    assert.equal(menu.querySelector("[data-project-choice]").children[1].value, projectId || "");
    await new Promise(setImmediate);
    const requests = app.calls.slice(start);
    const template = requests.find((call) => call.url === "/apply-template");
    const purge = requests.find((call) => call.url === "/v1/cache/purge");
    assert.match(purge?.body.cache_salt, /:mem-a{64}$/);
    assert.equal(purge.body.cache_salt, regular.cache_salt);
    assert.equal(template.body.messages[0].content, regular.messages[0].content);

    app.setDraft("Temporary question");
    await app.exec("send()");
    const { completion, cachedTokens } = app.calls.at(-1);
    assert.equal(completion.cache_salt, regular.cache_salt);
    assert.match(completion.messages[0].content, projectId ? /Old personal note\nProject note/ : /Old personal note$/);
    assert.equal(completion.messages[0].content, regular.messages[0].content);
    const prefixLength = Array.from(JSON.stringify([regular.tools, regular.messages[0]])).length - 1;
    assert.ok(cachedTokens >= prefixLength, "The temporary chat must reuse the prefix through the saved memories");
    const denied = await app.exec('postTool({name: "memory", args: \'{"action":"save","text":"Private note"}\'}, true)');
    assert.equal(denied.denied, true);
    assert.equal(app.calls.some((call) => call.url === "/studio/tool"), false);
    assert.deepEqual(app.storeData, saved);
  }
});

test("New Chat purges for the current destination scope and skips a failed memory lookup", async () => {
  const app = setup({ exercisePurge: true });
  const purges = () => app.calls.filter((call) => call.url === "/v1/cache/purge");
  const template = () => app.calls.findLast((call) => call.url === "/apply-template");
  await app.exec('memoryApi("/memories", "POST", { text: "Project note", project_id: "project-a" })');
  app.exec('newChat(); newChat("project-a")');
  await new Promise(setImmediate);
  assert.equal(purges().length, 1);
  assert.match(template().body.messages[0].content, /Old personal note\nProject note/);
  assert.match(purges().at(-1).body.cache_salt, /:mem-a{64}$/);

  await app.exec('memoryApi("/memories/m1", "PATCH", { text: "Edited note" })');
  app.exec("newChat()");
  await new Promise(setImmediate);
  assert.equal(purges().length, 2);
  assert.match(template().body.messages[0].content, /Edited note/);
  assert.doesNotMatch(template().body.messages[0].content, /Project note/);
  assert.match(purges().at(-1).body.cache_salt, /:mem-b{64}$/);

  app.failSnapshot();
  app.exec("newChat()");
  await new Promise(setImmediate);
  assert.equal(purges().length, 2);

  const start = app.calls.length;
  app.exec("temp = true; newChat()");
  await new Promise(setImmediate);
  assert.equal(purges().length, 2);
  assert.equal(app.calls.slice(start).some((call) => call.url?.includes("memory-epoch")), true);
});

test("a page without local memory access can start a regular chat", async () => {
  const app = setup({ memoryAvailable: false, exerciseBoot: true });
  await app.exec("refreshToolGuidance()");
  await app.exec("bootGate(); bootWarm");
  assert.match(app.calls.at(-1).body.cache_salt, /:nomem$/);
  app.setDraft("Hello from another device");
  await app.exec("send()");
  assert.equal(app.calls.at(-1).completion.cache_salt, "inkling-studio-system-prefix-v1:nomem");
  assert.ok(app.calls.at(-1).cachedTokens > 0);
  assert.equal(app.menu().querySelector("[data-memory]").disabled, true);
  assert.equal(app.calls.some((call) => call.url?.includes("memory-epoch")), false);
});

test("Settings Personalization adds, edits and deletes within the chosen scope", async () => {
  const app = setup();
  await app.exec("loadProjects();");
  app.exec("showPersonalization()");
  await new Promise(setImmediate);
  const dialog = app.exec("document.body.children[0]");
  const list = dialog.querySelector("#memoriesList");
  const scope = dialog.querySelector("#memoryScope");
  const input = dialog.querySelector("#memoryText");
  const form = dialog.querySelector("#memoryForm");
  assert.equal(list.children[0].children[0].textContent, "Old personal note");
  scope.value = "project-a";
  scope.onchange();
  await new Promise(setImmediate);
  assert.equal(list.children[0].textContent, "No memories saved");
  input.value = "New project memory";
  await form.onsubmit({ preventDefault() {} });
  assert.equal(list.children[0].children[0].textContent, "New project memory");
  list.children[0].children[1].children[0].onclick();
  assert.equal(input.value, "New project memory");
  input.value = "Edited project memory";
  await form.onsubmit({ preventDefault() {} });
  assert.equal(list.children[0].children[0].textContent, "Edited project memory");
  list.children[0].children[1].children[1].onclick();
  await new Promise(setImmediate);
  assert.equal(list.children[0].textContent, "No memories saved");
  scope.value = "";
  scope.onchange();
  await new Promise(setImmediate);
  assert.equal(list.children[0].children[0].textContent, "Old personal note");
});

test("Projects sidebar creates, starts and removes a project without removing saved chats", async () => {
  const app = setup();
  const sidebar = app.elements.querySelector("#projects");
  await app.elements.querySelector("#newProject").onclick();
  const row = sidebar.children.find((node) => node.children[0].textContent === "New project");
  row.children[0].onclick();
  assert.equal(app.exec("draftMemory.projectId"), "project-new");
  assert.equal(app.exec("draftMemory.memoryEnabled"), true);
  app.setDraft("Project conversation");
  await app.exec("send()");
  await row.children[1].onclick();
  assert.equal(app.storeData.get("index").length, 1);
  assert.equal(app.storeData.get("index")[0].projectId, "project-new");
  assert.equal(sidebar.children.length, 1);
  assert.ok(app.calls.some((call) => call.url === "/studio/projects/project-new" && call.method === "DELETE"));
});

test("memory tool edits use the owning project's scope and appear in the next chat", async () => {
  const app = setup();
  const complete = () => app.exec("requestBody(toolSchemas(), chat)");
  const call = (args) => app.exec(`postTool({ name: "memory", args: ${JSON.stringify(JSON.stringify(args))} }, false)`);
  app.exec('newChat("project-a")');
  app.setDraft("Remember our project preference");
  await app.exec("send()");
  const first = complete();
  assert.ok(first.tools.some((tool) => tool.function.name === "memory"));
  const save = { action: "save", scope: "project", text: "Saved preference" };
  assert.equal((await call(save)).ok, true);
  const request = app.calls.at(-1).body;
  assert.deepEqual(request.memory_chat, { enabled: true, private: false, project_id: "project-a" });
  assert.deepEqual(JSON.parse(request.arguments), save);
  assert.equal((await call({
    action: "update", scope: "project", memory_id: "from-tool", text: "Edited preference",
  })).ok, true);
  assert.equal(complete().messages[0].content, first.messages[0].content);
  assert.equal(complete().cache_salt, first.cache_salt);
  assert.equal(app.storeData.get("index")[0].memorySnapshot.digest, "a".repeat(64));

  app.exec('newChat("project-a")');
  app.setDraft("Next conversation");
  await app.exec("send()");
  const next = complete();
  assert.match(next.messages[0].content, /Edited preference/);
  assert.doesNotMatch(next.messages[0].content, /Saved preference/);
  assert.match(next.cache_salt, /:mem-e{64}$/);
  assert.equal((await call({ action: "delete", scope: "project", memory_id: "from-tool" })).ok, true);
  assert.equal(complete().cache_salt, next.cache_salt);
  assert.equal(complete().messages[0].content, next.messages[0].content);
  app.exec('newChat("project-a")');
  app.setDraft("After deletion");
  await app.exec("send()");
  const after = complete();
  assert.doesNotMatch(after.messages[0].content, /Edited preference/);
  assert.match(after.cache_salt, /:mem-f{64}$/);
});
