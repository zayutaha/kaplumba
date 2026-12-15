const assert=require('node:assert/strict')
const {execFileSync}=require('node:child_process')
const api=async (path,body)=>{
 const r=await fetch('http://127.0.0.1:'+path,{signal:AbortSignal.timeout(180000),...body&&{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}})
 if(!r.ok)throw Error(await r.text())
 return body?.stream?r:r.json()
}
async function check(q){
 const s=await api('18822/status')
 assert(s.ready&&!s.switching&&s.active_id.includes('sc117-dflash2-'+q))
 const model=(await api('18821/v1/models')).data[0].id
 assert(model.includes('sc117-dflash2-'+q))
 const engine=execFileSync('ps',['-axo','pid,command'],{encoding:'utf8'}).split('\n').find(l=>/^\s*\d+ \S+\/sc117-t6\/build\/splash serve-native /.test(l))
 assert(engine,'wrong engine')
 const pid=engine.trim().split(' ')[0]
 const start=performance.now(),r=await api('18821/v1/chat/completions',{model,stream:true,stream_options:{include_usage:true},messages:[{role:'user',content:'Write a short paragraph describing the view from a hill over a fishing town at sunrise.'}],temperature:0,max_tokens:96,chat_template_kwargs:{enable_thinking:false},reasoning_effort:'none'})
 let buf='',first,last,n=0,txt='',usage
 for await(const chunk of r.body.pipeThrough(new TextDecoderStream())){
  const lines=(buf+chunk).split('\n');buf=lines.pop()
  for(const line of lines){
   if(!line.startsWith('data:')||line.includes('[DONE]'))continue
   const event=JSON.parse(line.slice(5)),token=event.choices?.[0]?.delta?.content
   if(event.error)throw Error(JSON.stringify(event.error))
   if(event.usage)usage=event.usage
   if(token){last=performance.now();first??=last;txt+=token;n++}
  }
 }
 assert(n>1&&txt.trim()&&usage.completion_tokens>1)
 console.log({model,pid,kv:s.kv_format,events:n,text:txt.slice(0,85),first_ms:Math.round(first-start),tps:(usage.completion_tokens-1)*1000/(last-first)})
}
check(process.argv[2])
