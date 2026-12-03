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
load("function studioControlPolicy(", "/* Everything here");
load("async function gatewayTool(", "async function generate(");
const user = (content, deep) => ({role:"user",content,_studioDeepSearch:deep});
const abort = new AbortController();

async function main() {
  assert.equal(ctx.deepSearchCommand("Please do a deep search on Metal"), true);
  assert.equal(ctx.deepSearchCommand("Explain what deep search means"), false);
  assert.equal(ctx.deepSearchTurn({msgs:[user("question", true)]}), true);
  assert.equal(ctx.deepSearchTurn({msgs:[{_studioAwaitingResearch:true}]},"since 2024"), true);
  assert.equal(ctx.deepSearchTurn({msgs:[{_studioAwaitingResearch:true}]},"cancel deep search"), false);
  assert.equal(ctx.deepSearchTurn({msgs:[{role:"assistant",parts:[]}]},"another question"), false);
  assert.match(ctx.studioControlPolicy(false,false,true), /Research question:/);
  assert.doesNotMatch(ctx.studioControlPolicy(false,false,true,true), /Research question:/);
  const question = {parts:[{type:"text",text:"Research question: Which platform?"}]};
  assert.equal(ctx.awaitsResearchClarification(question,user("deep search",true),abort.signal),true);
  assert.equal(ctx.awaitsResearchClarification(question,{_studioResearchClarified:true},abort.signal),false);
  assert.equal(ctx.awaitsResearchClarification({...question,parts:[...question.parts,{type:"tool"}]},null,abort.signal),false);
  const custom = "Preserve this custom prompt verbatim.  ";
  const system = ctx.studioSystemPrompt(custom,"Thu Dec 03 2026");
  assert.ok(system.startsWith(custom+"\n\n"));
  for(const rule of ["separate $$ lines","including attachments","cite pages you read","read_skill","Access user files only when asked"])
    assert.ok(system.includes(rule), rule);
  assert.deepEqual(Array.from(ctx.toolSchemas()[0].function.parameters.properties.mode.enum), ["quick","deep"]);
  ctx.busy = {deep:false,owner:{msgs:[user("regular",false)]}};
  const search = {name:"find_urls",args:JSON.stringify({queries:["Apple silicon","Apple silicon","benchmark"],mode:"deep"})};
  assert.equal((await ctx.postTool(search,false,abort.signal)).denied,true);
  assert.equal(calls.length,0);
  ctx.S.search = true;
  await ctx.postTool(search,false,abort.signal);
  assert.equal(calls.length,1);
  assert.equal(JSON.parse(calls[0].options.body).arguments.mode,"quick");

  ctx.S.search = false;
  ctx.busy = {deep:true,owner:{msgs:[user("Deep search Apple silicon",true)]}};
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
