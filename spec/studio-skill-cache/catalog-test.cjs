const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const data=new Map(),store={get:k=>data.get(k),set:(k,v)=>data.set(k,v)};
let version=1;
const ctx={crypto,TextEncoder,store,caps:{tools:true},TOOLS:[{name:'read_skill'}],skillsApi:async path=>({skills:[{id:'test',name:'test',description:'v'+version}],skill:{content:'body'+version}})};
vm.runInNewContext(fs.readFileSync('catalog.js','utf8'),ctx);
(async()=>{
const old={msgs:[]},fresh={msgs:[]};
await ctx.refreshCatalog();await ctx.pinCatalog(old);version++;
await ctx.refreshCatalog();await ctx.pinCatalog(fresh);
assert(ctx.skillIndex(old).includes('v1')&&ctx.skillIndex(fresh).includes('v2'));
const p={name:'read_skill',args:'{"id":"test"}'};
assert.equal(ctx.skillResult(p,old).output,'body1');
old.msgs.push({parts:[{...p,result:'body1'}]});
assert(ctx.skillResult(p,old).output.startsWith('Already'));
assert.equal(ctx.skillResult(p,fresh).output,'body2');
})();
