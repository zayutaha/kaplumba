const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html','utf8');
const calls=[],ctx={URL,busy:{},postOriginal:async p=>{calls.push(JSON.parse(p.args));return {ok:!p.args.includes('fail'),output:'page'}}};
const i=html.indexOf('async function postTool(');
assert(i>=0,'missing page reuse guard');
vm.runInNewContext(html.slice(i,html.indexOf('function postOriginal(',i)),ctx);
const run=a=>ctx.postTool({name:'read_page',args:JSON.stringify(a)},false);
(async()=>{
 const url='https://example.org/a';
 await Promise.all([run({url}),run({url:url+'#x'})]);
 assert.equal(calls.length,1);
 await run({urls:[url,url+'2',url+'2']});
 assert.deepEqual(calls[1].urls,[url+'2']);
 await run({url,start:6000});await run({url,mode:'full'});
 assert.equal(calls.length,4);
 await run({url:url+'fail'});await run({url:url+'fail'});
 assert.equal(calls.length,6);
 ctx.busy={};await run({url});assert.equal(calls.length,7);
})();
