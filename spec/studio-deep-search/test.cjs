const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(process.env.STUDIO_HTML ||
  path.join(__dirname, "../studio-rich-components/work/studio.html"), "utf8");
const tools = ["find_urls", "read_page", "terminal"].map(name => ({
  name, group: name === "terminal" ? "tools" : "search",
  schema: {function: {name, parameters: {properties: {}}}},
}));
tools.push({name:"read_skill",group:"display",schema:{function:{name:"read_skill"}}});
const calls = [];
const ctx = vm.createContext({
  TOOLS: tools, S: {perm:"auto", search:false, tools:true}, chat:null,
  busy:null, caps:{}, performance, AbortSignal, URLSearchParams, stick:false,
  auth: () => ({}),
  fetch: async (url, options) => {
    calls.push({url,options});
    if (url === "/studio/tool") return {ok:true, json:async () => ctx.duck || {
      ok:true, output:"web result", sources:[{url:"https://example.com"}],
    }};
    if (ctx.failWiki) throw new Error("offline");
    return {ok:true, json:async () => ({query:{search:[
      {title:"Apple silicon",snippet:"<span>Apple</span> processors"},
    ]}})};
  },
});
function load(start, end) {
  const from = html.indexOf(start);
  const to = html.indexOf(end, from);
  assert.ok(from >= 0 && to > from);
  vm.runInContext(html.slice(from,to), ctx);
}
load("function toolSchemas()", "/* ================= generation");
load("function parseArgs(", "function toolSummary(");
load("function studioControlPolicy(", "/* Everything here");
load("async function gatewayTool(", "async function generate(");
const user = content => ({role:"user",content});
const abort = new AbortController();

async function main() {
  assert.equal(ctx.researchFollowUp({msgs:[{_studioAwaitingResearch:true}]},"since 2024"), true);
  assert.equal(ctx.researchFollowUp({msgs:[{role:"assistant",parts:[]}]},"another question"), false);
  assert.match(ctx.studioControlPolicy(false,false,true), /use their clarification/);
  const custom = "Preserve this custom prompt verbatim.  ";
  const system = ctx.studioSystemPrompt(custom,"Thu Dec 03 2026");
  assert.ok(system.startsWith(custom+"\n\n"));
  for(const rule of ["separate $$ lines","including attachments","cite pages you read","read_skill","Access user files only when asked","by intent, even through typos","send clarification instead of queries","answers your scope question"])
    assert.ok(system.includes(rule), rule);
  assert.deepEqual(Array.from(ctx.toolSchemas()[0].function.parameters.properties.mode.enum), ["quick","deep"]);
  ctx.busy = {deep:false,owner:{msgs:[user("regular")]}};
  const search = {name:"find_urls",args:JSON.stringify({queries:["Apple silicon","Apple silicon","benchmark"],mode:"deep"})};
  const quick = {name:"find_urls",args:'{"query":"Apple silicon","mode":"quick"}'};
  assert.equal(ctx.searchDecision([search]).deep, true);
  assert.equal(ctx.searchDecision([quick,search]).deep, false);
  assert.equal(ctx.searchDecision([{name:"read_page",args:search.args}]).deep, false);
  assert.equal(ctx.searchDecision([{name:"find_urls",args:'{"mode":"deep","url":"https://example.com"}'}]).deep, false);
  const questionCall = {name:"find_urls",args:'{"mode":"deep","clarification":"Which platforms should I compare?"}'};
  assert.equal(ctx.searchDecision([questionCall]).question, "Which platforms should I compare?");
  assert.equal((await ctx.postTool(search,false,abort.signal)).denied,true);
  assert.equal(calls.length,0);
  ctx.S.search = true;
  await ctx.postTool(search,false,abort.signal);
  assert.equal(calls.length,1);
  assert.equal(JSON.parse(calls[0].options.body).arguments.mode,"quick");

  ctx.S.search = false;
  ctx.busy = {deep:ctx.searchDecision([search]).deep,owner:{msgs:[user("Compare the Apple silicon evidence")]}};
  assert.equal(ctx.toolOff("read_page"),null);
  assert.match(ctx.toolOff("terminal"),/web sources/);
  ctx.busy.researchCalls = {find_urls:2,read_page:2};
  const capped = {...search};
  await ctx.runCall(capped,{querySelectorAll:()=>[]},abort);
  assert.match(capped.result,/batch limit/);
  assert.equal(calls.length,1);
  ctx.S.perm = "ask";
  assert.equal((await ctx.postTool(search,false,abort.signal)).needs_approval,true);
  assert.equal(calls.length,1);
  const results = await ctx.postTool(search,true,abort.signal);
  assert.equal(calls.length,4);
  assert.equal(JSON.parse(calls[1].options.body).arguments.mode,"deep");
  assert.equal(calls[2].options.credentials,"omit");
  assert.match(results.output,/web result/);
  assert.match(results.output,/Wikipedia for/);
  assert.equal(results.sources.length,2);
  ctx.failWiki = true;
  assert.match((await ctx.postTool(search,true,abort.signal)).output,/2 of 2 queries unavailable/);
  ctx.duck = {ok:false};
  ctx.failWiki = false;
  const wikiOnly = await ctx.postTool(search,true,abort.signal);
  assert.equal(wikiOnly.ok,true);
  assert.match(wikiOnly.output,/DuckDuckGo unavailable/);
  ctx.failWiki = true;
  assert.equal((await ctx.postTool(search,true,abort.signal)).ok,false);
  abort.abort();
  await assert.rejects(ctx.postTool(search,true,abort.signal),/offline/);
  console.log("Studio Deep Search routing, permissions, modes, providers and cancellation passed.");
}
main().catch(error=>{console.error(error); process.exitCode=1;});
