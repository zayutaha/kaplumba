const assert=require('node:assert/strict');
global.postOriginal=async p=>({ok:true,output:JSON.parse(p.args).mode==='full'?'[chars 0–60000 of 72000]\n\nTitle\nurl\n\n'+'a'.repeat(7000)+'\nSection 2: Charges\n'+'b'.repeat(52900):'ordinary range'});
const read=process.argv[2]?require('./preview.cjs'):postOriginal;
(async()=>{
const result=await read({args:'{"urls":["a","b"]}'});
assert(result.output.includes('Section 2: Charges')&&result.output.includes('More beyond 60000')&&result.output.length<15000,'missing bounded map');
assert.equal((await read({args:'{"url":"a","start":6000}'})).output,'ordinary range');
})();
