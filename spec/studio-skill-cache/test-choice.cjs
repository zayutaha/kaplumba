const vm=require('node:vm'),assert=require('node:assert/strict');
(async()=>{
const h=await (await fetch('http://127.0.0.1:18821/')).text();
assert(h.includes('required:["chars"]'),'missing required length');
const calls=[],ctx={URL,AbortSignal,AbortController,setTimeout,clearTimeout,busy:{},toolOff:()=>null,
gatewayTool:async(name,a)=>{calls.push(a);return a.url.includes('bad')?{ok:false}:{ok:true,output:'[chars '+a.start+'–'+Math.min(a.end,13000)+' of 13000]\nTEXT'}},
postOriginal:async()=>({ok:true,output:'https://a.org/a https://a.org/bad',sources:[{url:'https://a.org/a'},{url:'https://a.org/bad'}]})};
vm.runInNewContext(h.slice(h.indexOf('async function sizedSearch('),h.indexOf('function postOriginal(')),ctx);
const go=(a,name='read_page')=>ctx.postTool({name,args:JSON.stringify(a)},false,new AbortController().signal);
const url='https://a.org/a';
for(const chars of [undefined,0,-1,1.2,'100',60001])assert.equal((await go({url,chars})).ok,false);
assert.equal(calls.length,0);
const search=await go({query:'x'},'find_urls');
assert(search.output.includes('13000')&&search.output.includes('unknown')&&!search.output.includes('TEXT'));
assert(calls.every(x=>x.start===x.end));
calls.length=0;
await go({url,chars:321,start:10});assert.equal(calls[0].end,331);
await go({url,chars:321,start:10});assert.equal(calls.length,1);
await go({url,chars:7100});assert.deepEqual(calls.slice(1).map(a=>a.end),[6000,7100]);
await go({urls:[url,url+'2'],chars:55});assert.equal(calls.length,5);
})();
