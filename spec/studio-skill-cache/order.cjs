const assert=require('node:assert/strict');
(async()=>{
const body={model:'local/inkling-2-mini',messages:[{role:'system',content:'SYS_CHECK'},{role:'system',content:'Available skills (id | name | when to use). INDEX_CHECK'},{role:'user',content:'TURN_CHECK'}],tools:[{type:'function',function:{name:'test_tool',description:'TOOL_CHECK',parameters:{type:'object',properties:{}}}}]};
const response=await fetch('http://127.0.0.1:9321/apply-template',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const t=await response.text();
const offsets=['SYS_CHECK','TOOL_CHECK','INDEX_CHECK','TURN_CHECK'].map(s=>t.indexOf(s));
console.log(offsets,t.slice(0,100));
assert(offsets.every((n,i)=>n>=0&&(!i||n>offsets[i-1])));
})();
