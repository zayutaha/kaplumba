#!/usr/bin/env node
const fs=require('fs'),path=require('path'),{spawn}=require('child_process');
const variant=process.argv[2]||'nosearch', limit=Math.min(2,Math.max(1,Number(process.argv[3]||2)));
const opts=process.argv.slice(4), val=(key,def)=>opts.includes(key)?opts[opts.indexOf(key)+1]:def;
const effort=val('--effort','high'), scenario=val('--scenario','');
const root=path.resolve(__dirname,'..'), battery=val('--battery',path.join(root,'battery/questions.jsonl')), qs=fs.readFileSync(battery,'utf8').trim().split('\n').map(JSON.parse).filter(q=>{
  const p=path.join(__dirname,'runs',`${variant}@${effort}`,`${q.id}.json`);
  if (!fs.existsSync(p)) return true;
  try {
    const r=JSON.parse(fs.readFileSync(p,'utf8'));
    const chats=(r.request_logs||[]).filter(x=>/chat\/completions/.test(x.url));
    if (variant!=='nosearch') return r.effort_verified!==true || r.effort!==effort || r.question!==q.question;
    return !r.nosearch_verified || !chats.length || chats.some(x=>Object.prototype.hasOwnProperty.call(x.request||{},'tools') || (x.request||{}).reasoning_effort!==(effort==='instant'?'none':'high')) || (r.request_logs||[]).some(x=>/\/studio\/tool(?:\/|\?|$)/.test(x.url));
  }
  catch { return true; }
});
let next=0,failed=0,active=0;
const children=new Set();
process.on('SIGINT',()=>{for(const child of children)child.kill('SIGTERM');setTimeout(()=>process.exit(130),1000).unref();});
process.on('SIGTERM',()=>{for(const child of children)child.kill('SIGTERM');setTimeout(()=>process.exit(143),1000).unref();});
function launch(){while(active<limit&&next<qs.length){const q=qs[next++], tag=q.scenario||scenario;active++;const child=spawn(process.execPath,[path.join(__dirname,'drive.cjs'),variant,q.id,q.question,'--effort',effort,...(tag?['--scenario',tag]:[])],{stdio:'inherit',env:process.env});children.add(child);child.on('exit',code=>{children.delete(child);active--;if(code)failed++;console.log(`batch ${q.id} exit=${code}`);if(next===qs.length&&active===0)process.exit(failed?1:0);launch();});}}
launch();
