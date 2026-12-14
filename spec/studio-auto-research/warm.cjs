const build=require('./public.cjs')
const host='http://127.0.0.1:18821'
async function get(path,body){
 const r=await fetch(host+path,{signal:AbortSignal.timeout(body?120000:3000),...body&&{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}})
 if(!r.ok)throw Error(path+' '+r.status+' '+(await r.text()).slice(0,160))
 return r.json()
}
async function warm(){
 let model
 for(let i=0;i<120;i++){
   try{model=(await get('/v1/models')).data[0]?.id}catch{}
   if(model)break
   await new Promise(resolve=>setTimeout(resolve,500))
 }
 if(!model)throw Error("Studio unavailable")
 const [{tools},{skills}]=await Promise.all([get('/studio/tools'),get('/studio/skills')])
 const body=build(tools,skills,model)
 if(!/inkling/i.test(model)){
   console.log('Studio shared prompt',model,(await get('/v1/chat/completions',body)).usage)
   return
 }
 const tokens=async messages=>(await get('/apply-template',{...body,messages,_splash_token_ids:true})).prompt_tokens
 const messages=body.messages
 const base=await tokens(messages)
 const sample=await tokens([...messages.slice(0,-1),{role:'system',content:'Conversation ID: example'},messages.at(-1)])
 const prompt=sharedBlocks(base,sample)
 const result=await get('/v1/completions',{model,cache_salt:body.cache_salt,prompt,max_tokens:1,stream:false})
 console.log('Studio shared prompt',model,result.usage)
}
function sharedBlocks(a,b){
 let n=0
 while(n<a.length && n<b.length && a[n]===b[n])n++
 // Inkling saves the last complete 32-token block. Leave one token for logits.
 const end=Math.floor((n-1)/32)*32
 if(end<32)throw Error('No reusable prompt blocks')
 return a.slice(0,end+1)
}
module.exports=sharedBlocks
if(require.main===module)warm().catch(e=>{console.error(e.message);process.exitCode=1})
