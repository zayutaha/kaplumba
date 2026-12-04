const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {test} = require("node:test");
const html = fs.readFileSync(process.argv[2] || "spec/studio-rich-components/work/studio.html","utf8");
const send = html.slice(html.indexOf("async function send(){"), html.indexOf("function autosize(){"));
const failed = html.match(/^const mediaFailed=.*$/m)?.[0];
const helpers = html.slice(html.indexOf("function forgetMediaWarmup("),html.indexOf("async function httpError("));
const noop = () => {};
const deferred = () => {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return {promise, resolve};
};
function setup(kind, options={}) {
  const guidance = deferred();
  const stored = [], notices = [], submitted = [];
  const file = {kind,id:"sample",name:"sample."+kind,blob:{original:true},dataUrl:"data:original",state:"preparing"};
  const c = vm.createContext({
    busy:null, ready:true, sending:false, chatEpoch:0, temp:false,
    chat:{msgs:[], title:"Test", temp:false}, input:{value:"Read this"}, files:[file],
    caps:{vision:true}, sendBtn:{setAttribute:noop},
    composed:() => c.input.value, needsPrep:f => ["image","pdf"].includes(f.kind),
    generate:async () => submitted.push(c.chat.msgs.at(-1)),
    refreshToolGuidance:()=>guidance.promise,
    pdfDb:{put:async (...args) => {stored.push(args); if(options.put) await options.put();},del:async () => {}},
    prepCtl:{image:{abort:()=>{throw Error("engine warmup should remain available");}},pdf:{abort:noop}},
    prepGen:{image:0,pdf:0}, TA:{}, document:{body:{classList:{contains:()=>true}}},
    stop:noop, toast:m=>notices.push(m), cancelChatPurge:noop, renderFiles:noop, renderThread:noop,
    renderCtx:noop, persist:noop, icon:noop, academicQuestion:noop, academicFollowUp:noop, researchFollowUp:noop,
    quickAnswerEnabled:noop, sourceLookup:noop, studioControlPolicy:noop, autosize:noop, clearTimeout
  });
  vm.runInContext((failed || "const mediaFailed=()=>files.some(f=>needsPrep(f)&&f.state==='error')") + "\nlet mediaWarmup=null;\n" + helpers + "\n" + send,c);
  return {c,guidance,file,stored,notices,submitted};
}
for(const kind of ["image","pdf"]) test(`Send is available during ${kind} preparation and sends only once`,async()=>{
  const {c,guidance,file,stored,submitted}=setup(kind);
  c.updateSend();
  assert.equal(c.sendBtn.disabled,false,"Send is blocked by unfinished preparation");
  const sending=c.send();
  assert.equal(c.sendBtn.disabled,true,"duplicate clicks should be disabled after Send");
  await c.send(); guidance.resolve(); await sending;
  assert.equal(submitted.length,1);
  assert.equal(file.state,"preparing");
  if(kind==="image") assert.equal(submitted[0].images[0].dataUrl,"data:original");
  else {
    assert.deepEqual(stored[0],["sample",file.blob]);
    assert.equal(submitted[0].pdfs[0].id,"sample");
  }
});
test("known preparation errors still block sending",async()=>{
  const {c,file,notices,submitted}=setup("pdf");
  file.state="error";
  c.updateSend();
  assert.equal(c.sendBtn.disabled,true);
  await c.send();
  assert.match(notices[0], /remove or retry/i);
  assert.equal(submitted.length,0);
});
for(const change of ["chat switch","attachment removal","new attachment"]) test(`${change} cancels the pending send`,async()=>{
  const {c,guidance,submitted}=setup("image");
  const sending=c.send();
  if(change==="chat switch") ++c.chatEpoch;
  if(change==="attachment removal") c.files=[];
  if(change==="new attachment") c.files.push({kind:"image",state:"ready"});
  guidance.resolve(); await sending;
  assert.equal(submitted.length,0);
  assert.equal(c.input.value,"Read this");
});
test("a storage failure preserves both the draft and PDF",async()=>{
  const {c,guidance,notices,submitted}=setup("pdf",{put:async()=>{ throw Error("full"); }});
  guidance.resolve(); await c.send();
  assert.equal(submitted.length,0);
  assert.equal(c.files.length,1);
  assert.equal(c.input.value,"Read this");
  assert.match(notices[0],/couldn't save/i);
});
test("text typed during a pending send is preserved",async()=>{
  const {c,guidance,submitted}=setup("image");
  const sending=c.send();
  c.input.value="New draft";
  guidance.resolve(); await sending;
  assert.equal(c.input.value,"New draft");
  assert.equal(submitted[0].content,"Read this");
});
