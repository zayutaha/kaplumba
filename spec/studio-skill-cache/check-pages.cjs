const vm=require('node:vm'),assert=require('node:assert/strict');
(async()=>{
const html=await (await fetch('http://127.0.0.1:18821/')).text();
const ctx={URL,busy:{},postOriginal:async p=>{
 const a=JSON.parse(p.args);
 if(!a.url)return {ok:false,output:'one URL only'};
 const n=a.url.endsWith('long')?72000:9500,start=a.start||0,end=Math.min(n,start+(a.mode==='full'?60000:6000));
 return {ok:true,output:'[chars '+start+'–'+end+' of '+n+']\n\nTitle\n'+a.url+'\n\n'+'z'.repeat(end-start-4)+(end===n?'TAIL':'MORE')};
}};
vm.runInNewContext(html.slice(html.indexOf('async function previewPages('),html.indexOf('function postOriginal(')),ctx);
const run=async args=>(await ctx.postTool({name:'read_page',args:JSON.stringify(args)},false)).output;
const urls=['https://a.org/one','https://a.org/two'];
for(const mode of [undefined,'full']){
 ctx.busy={};assert.equal((await run({urls,mode})).split('TAIL').length,3,'both page tails must reach model');
}
ctx.busy={};const url='https://a.org/long';
const result=await run({urls:[...urls,url],mode:'full'});
assert(result.length<64000 && result.includes('start=') && result.includes('TAIL'));
const next=Number(result.match(/start=(\d+)/)[1]);
assert(next>0 && next<41000);
assert((await run({url,start:next,mode:"full"})).includes("TAIL"));
assert((await run({url,start:next,mode:"full"})).includes("Already requested"));
assert((await run({url,start:60000,mode:'full'})).includes('TAIL'));
assert(!(await run({url:urls[0],mode:'part'})).includes('TAIL'));
})();
