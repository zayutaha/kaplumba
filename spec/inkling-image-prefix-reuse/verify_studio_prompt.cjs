// Verifies the served Studio request builder keeps the previous prompt byte-for-byte stable.
// Run: node spec/inkling-image-prefix-reuse/verify_studio_prompt.cjs [path/to/studio.html]
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const vm = require("node:vm");

const htmlPath = process.argv[2] || `${os.homedir()}/.kaplumba/bin/stack-s93/root/server/studio.html`;
const html = fs.readFileSync(htmlPath, "utf8");
const slice = (start, end) => {
  const a = html.indexOf(start), b = html.indexOf(end, a);
  assert(a >= 0 && b > a, `could not find ${start}`);
  return html.slice(a, b);
};
const context = {
  S: { system: "stable system", search: false, tools: false, vals: { max_tokens: 128 } },
  TOOLS: [{ group: "search" }, { group: "tools" }], TOOL_SYS: "stable tools",
  HISTORY_TOOL_CHARS: 128, ctxLen: 17408, toolSchemas: () => [{}],
};
vm.createContext(context);
vm.runInContext(
  slice("function apiMessages(", "function studioControlPolicy(") +
  slice("function studioControlPolicy(", "/* Everything here keeps the prompt") +
  slice("function requestMessages(", "function effortNow("), context);

const chat = { date: "fixed-date", msgs: [{ role: "user", content: "old text", images: [] }] };
const beforeImage = context.requestMessages(chat);
chat.msgs.push(
  { role: "assistant", parts: [{ type: "text", text: "old answer" }] },
  { role: "user", content: "what is this?", images: [{ dataUrl: "data:image/png;base64,AA==" }], _studioPolicy: context.studioControlPolicy() },
);
const afterImage = context.requestMessages(chat);
assert.deepEqual(afterImage.slice(0, beforeImage.length), beforeImage,
  "adding an image turn must leave the earlier prompt unchanged");

context.S.search = true;
context.S.tools = true;
chat.msgs.push(
  { role: "assistant", parts: [{ type: "text", text: "image answer" }] },
  { role: "user", content: "next question", images: [], _studioPolicy: context.studioControlPolicy() },
);
const afterToggle = context.requestMessages(chat);
assert.deepEqual(afterToggle.slice(0, afterImage.length), afterImage,
  "changing Search/Tools must not rewrite earlier turns");

context.S.search = false;
context.S.tools = false;
const legacy = { date: "fixed-date", msgs: [
  { role: "user", content: "legacy turn", images: [] },
  { role: "assistant", parts: [{ type: "text", text: "legacy answer" }] },
] };
const migrated = context.requestMessages(legacy, "next draft");
assert.notEqual(legacy.msgs[0]._studioPolicy, undefined, "the last legacy turn must be migrated");
assert.equal(migrated[1].content, legacy.msgs[0]._studioPolicy,
  "the legacy policy must stay in its original position");

console.log("PASS: image follow-up, settings toggle, and legacy-chat policy migration preserve the prompt prefix.");
