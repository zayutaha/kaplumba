const assert=require('node:assert/strict')
const base='http://127.0.0.1:', ink='current-inkling-2-mini'
async function request(path,body){
 const r=await fetch(base+path,{signal:AbortSignal.timeout(240000),...body&&{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)}})
 if(!r.ok)throw Error(await r.text())
 return body?.stream?r:r.json()
}
async function activate(id,match){
 console.log('select',id)
 await request('18822/select',{id})
 for(let i=0;i<240;i++){
  await new Promise(r=>setTimeout(r,1000))
  const s=await request('18822/status')
  if(s.switching||!s.ready)continue
  assert.equal(s.active_id,id)
  const model=(await request('18821/v1/models')).data[0].id
  assert.match(model,match)
  return model
 }
 throw Error('selection timeout')
}
function passes(n,s,hidden){return n>=512&&s>0&&!hidden&&s<=(n-1)/30}
assert(passes(512,511/30,0))
assert(!passes(512,511/29.99,0))
assert(!passes(511,1,0))
assert(!passes(512,1,1))
async function run(){
 const prompts=require(process.env.HOME+'/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen38-sc117/bench/prompts.json').timed
 assert.equal(prompts.length,3)
 const catalog=await request('18822/models')
 assert.equal(catalog.active_id,ink)
 const id=catalog.models.find(x=>x.enabled&&x.id.includes('sc117-dflash2-q4')).id
 try{
  const model=await activate(id,/sc117-dflash2-q4/)
  for(let round=1;round<=3;round++)for(const {prompt,category} of prompts){
   const start=performance.now()
   const response=await request('18821/v1/chat/completions',{model,messages:[{role:'user',content:prompt}],temperature:0,cache_salt:crypto.randomUUID(),stream:true,stream_options:{include_usage:true},max_tokens:512,reasoning_effort:'none',chat_template_kwargs:{enable_thinking:false}})
   let buf='',first,last,answer='',usage,hidden=false,events=0
   for await(const chunk of response.body.pipeThrough(new TextDecoderStream())){
    const lines=(buf+chunk).split('\n')
    buf=lines.pop()
    for(const line of lines){
     if(!line.startsWith('data:')||line.includes('[DONE]'))continue
     const obj=JSON.parse(line.slice(5)),d=obj.choices?.[0]?.delta
     if(obj.error)throw Error(JSON.stringify(obj.error))
     if(obj.usage)usage=obj.usage
     if(d?.reasoning_content)hidden=true
     if(d?.content){
      last=performance.now()
      if(!first){first=last;console.log('First visible token',model,(first-start)/1000)}
      answer+=d.content;events++
     }
    }
   }
   assert(answer.trim()&&events>1)
   const n=usage.completion_tokens,s=(last-first)/1000
   hidden ||= !!usage.completion_tokens_details?.reasoning_tokens
   console.log(JSON.stringify({round,category,n,s,tps:(n-1)/s,events,hidden,opening:answer.slice(0,90)}))
   if(!passes(n,s,hidden))return console.log('FAIL. Stop before delegation.')
  }
  console.log('Speed passed. Check quality and memory separately.')
 }finally{
  const model=await activate(ink,/inkling/)
  const r=await request('18821/v1/chat/completions',{model,messages:[{role:'user',content:'Reply only with OK.'}],max_tokens:64,temperature:0,thinking_token_budget:0,reasoning_effort:'none'})
  assert(r.choices[0].message.content?.trim())
  console.log('Restored',model,'and verified generation')
 }
}
if(process.argv.includes('--live'))run()
