// Run against a single existing Studio server. A fresh salt forces a cold start.
const assert=require('node:assert/strict')
const fs=require('node:fs'),os=require('node:os'),path=require('node:path')
const {execFileSync}=require('node:child_process')
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-warm-'))
async function run(){
 const page=path.join(os.homedir(),'.kaplumba/bin/stack-s93/root/server/studio.html')
 const builder=path.join(dir,'public.cjs')
 execFileSync(process.execPath,['builder.cjs',page,builder])
 const salt=crypto.randomUUID()
 fs.writeFileSync(builder,fs.readFileSync(builder,'utf8').replace('studio-public-v2',salt))
 fs.copyFileSync('warm.cjs',path.join(dir,'warm.cjs'))
 const blocks=require(path.join(dir,'warm.cjs'))
 for(const n of [33,63,64,65,2624]){
   const base=Array(n).fill(1)
   assert.equal(blocks([...base,2], [...base,3]).length,Math.floor((n-1)/32)*32+1)
 }
 assert.throws(()=>blocks([1],[2]))
 const host='http://127.0.0.1:18821'
 const get=async p=>(await fetch(host+p)).json()
 const model=(await get('/v1/models')).data[0].id
 assert.match(model,/inkling/i)
 const b=require(builder)((await get('/studio/tools')).tools,(await get('/studio/skills')).skills,model)
 assert.equal(b.cache_salt,salt)
 execFileSync(process.execPath,[path.join(dir,'warm.cjs')],{stdio:'inherit'})
 const hits=[]
 for(const id of ['a','b','b']){
   const messages=[...b.messages.slice(0,-1),{role:'system',content:'Conversation ID: '+id+'\n\n'+'private '.repeat(350)},b.messages.at(-1)]
   const r=await fetch(host+'/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...b,messages,_splash_prefill_only:false})})
   const {usage}=await r.json()
   hits.push(usage.prompt_tokens_details.cached_tokens)
 }
 console.log(hits)
 assert(hits[0]>0 && hits[0]===hits[1] && hits[2]>hits[1]+250,'Expected shared blocks only until same-chat repeat')
}
run().finally(()=>fs.rmSync(dir,{recursive:true,force:true}))
