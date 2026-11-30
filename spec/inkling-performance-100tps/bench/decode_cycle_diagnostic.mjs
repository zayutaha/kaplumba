const backend = process.env.SPLASH_DIAGNOSTIC_URL || 'http://127.0.0.1:9321';
const samples = Number(process.env.SPLASH_DIAGNOSTIC_SAMPLES || 6);
if (!Number.isInteger(samples) || samples < 1 || samples > 6) throw Error('Expected 1–6 samples');
const expectedMode = process.env.SPLASH_DIAGNOSTIC_VERIFY_ROWS;
const status = async () => (await fetch(backend+'/status')).json();
const nonce = Date.now();
const prompts = [
  'In about 250 words, explain why the sky appears blue. Give examples and explain the physics.',
  'Write a commented JavaScript function for parsing lines from an async iterable of chunks with bounded buffering. Explain boundary cases after the code.'
];
for (let sample=0;sample<samples;sample++){
  const before=await status();
  if(expectedMode && before.verify_rows !== expectedMode) throw Error(`Expected verify mode ${expectedMode}, got ${before.verify_rows}`);
  if(before.http?.requests?.active) throw Error('Studio is in use. Retry when idle.');
  const res=await fetch(backend+'/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    model:'local/inkling-2-mini',messages:[{role:'system',content:'You are a helpful assistant.'},{role:'user',content:prompts[sample%2]}],
    max_tokens:256,temperature:1,top_p:1,top_k:50,seed:1+(sample>>1),reasoning_effort:'high',chat_template_kwargs:{enable_thinking:true},
    cache_salt:'studio-decode-diagnostic-'+nonce+'-'+sample
  })});
  const reply=await res.json();
  if(!res.ok||!reply.usage) throw Error(JSON.stringify(reply.error||res.status));
  const after=await status();
  const delta=(path,key)=>after[path][key]-before[path][key];
  const output=delta('metrics','decode_output_tokens');
  const decodeMs=delta('metrics','decode_wall_ms');
  const cycles=delta('scheduler','decode_batches');
  const gpu=after.model_timing.decode.total_gpu_ms-before.model_timing.decode.total_gpu_ms;
  const wall=after.model_timing.decode.total_wall_ms-before.model_timing.decode.total_wall_ms;
  console.log(JSON.stringify({verify_mode:before.verify_rows, build:before.identity.cache.build_id, target:before.identity.kv.target_model_sha256,
    case:sample%2?'code':'prose',seed:1+(sample>>1),sampled_output:reply.usage.completion_tokens,
    rate:Number((output/(decodeMs/1000)).toFixed(2)),cycle_ms:Number((decodeMs/cycles).toFixed(2)),
    tokens_per_cycle:Number((output/cycles).toFixed(2)),gpu_share:Number((gpu/wall).toFixed(4)),
    draft:delta('metrics','drafted_tokens'),accepted:delta('metrics','accepted_draft_tokens'),thermal:after.thermal_state}));
}
