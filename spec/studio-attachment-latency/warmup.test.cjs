const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {test} = require("node:test");
const html = fs.readFileSync(process.argv[2] || "spec/studio-rich-components/work/studio.html","utf8");
const helpers = html.slice(html.indexOf("const prepGen="),html.indexOf("function preparePdfs(){"));
const warmup = html.slice(html.indexOf("function prefillMedia(){"),html.indexOf("function prepareImages(){"));
const finish = () => new Promise(r=>setImmediate(r));
function setup(kind) {
  const file={kind,id:"file",name:"fixture",dataUrl:"data:original",pre:true,state:"preparing"};
  const calls=[];
  const c=vm.createContext({
    files:[file],chat:{},chatEpoch:1,options:{reasoning_effort:"minimal"},
    now:0,performance:{now:()=>c.now}, AbortController, TA:{},
    toolSchemas:()=>[],requestBody:(_,__,draft)=>({...c.options,messages:[draft]}),
    auth:()=>({}), paintChip:()=>{}, updateSend:()=>{},renderCtx:()=>{},
    fetch:(url,opts)=>new Promise(resolve=>calls.push({url,opts,resolve}))
  });
  vm.runInContext(helpers+"\n"+warmup,c);
  return {c,file,calls};
}
for(const kind of ["image","pdf"]) test(`identical ${kind} preparation shares one request`, async()=>{
  const {c,file,calls}=setup(kind);
  c.prefillMedia();c.prefillMedia();
  assert.equal(calls.length,1,"identical warmup sent more than once");
  assert.equal(calls[0].opts.signal.aborted,false);
  calls[0].resolve({ok:true,json:async()=>({usage:{prompt_tokens:124}})});await finish();
  assert.equal(file.state,"ready");
  c.now=4000;c.prefillMedia();assert.equal(calls.length,1);
  c.now=5000;c.prefillMedia();assert.equal(calls.length,2);
});
test("a changed request aborts its old warmup, and late results are ignored",async()=>{
  const {c,file,calls}=setup("image");
  c.prefillMedia();c.options.reasoning_effort="high";c.prefillMedia();
  assert.equal(calls.length,2);assert.equal(calls[0].opts.signal.aborted,true);
  calls[0].resolve({ok:true,json:async()=>({})});await finish();
  assert.equal(file.state,"preparing");
  calls[1].resolve({ok:true,json:async()=>({})});await finish();
  assert.equal(file.state,"ready");
});
test("same payload in a different chat starts again",()=>{
  const {c,calls}=setup("pdf");
  c.prefillMedia();c.chatEpoch++;c.prefillMedia();
  assert.equal(calls.length,2);assert.equal(calls[0].opts.signal.aborted,true);
});
test("a failed request may be retried",async()=>{
  const {c,file,calls}=setup("pdf");
  c.prefillMedia();
  calls[0].resolve({ok:false,status:400,json:async()=>({error:{message:"PDF validation failed"}})});await finish();
  assert.equal(file.state,"error");
  c.prefillMedia();assert.equal(calls.length,2);
});
test("sending lets an already running warmup finish for the engine",async()=>{
  const {c,file,calls}=setup("image");
  c.prefillMedia(); vm.runInContext("forgetMediaWarmup(false)",c);
  assert.equal(calls[0].opts.signal.aborted,false);
  calls[0].resolve({ok:true,json:async()=>({})});await finish();
  assert.equal(file.state,"preparing");
});
