#!/usr/bin/env node
const fs=require('fs'),path=require('path'),{spawn}=require('child_process');
const variant=process.argv[2]||'nosearch', limit=Math.min(2,Math.max(1,Number(process.argv[3]||2)));
const root=path.resolve(__dirname,'..'), qs=fs.readFileSync(path.join(root,'battery/questions.jsonl'),'utf8').trim().split('\n').map(JSON.parse).filter(q=>{
  const p=path.join(__dirname,'runs',variant,`${q.id}.json`);
  if (!fs.existsSync(p)) return true;
  if (variant!=='nosearch') return false;
  try { const r=JSON.parse(fs.readFileSync(p,'utf8')); return !r.nosearch_verified || r.request_logs?.some(x=>/\/studio\/tool(?:\/|\?|$)/.test(x.url)||(/chat\/completions/.test(x.url)&&Object.prototype.hasOwnProperty.call(x.request||{},'tools'))); }
  catch { return true; }
});
let next=0,failed=0,active=0;
const children=new Set();
process.on('SIGINT',()=>{for(const child of children)child.kill('SIGTERM');setTimeout(()=>process.exit(130),1000).unref();});
process.on('SIGTERM',()=>{for(const child of children)child.kill('SIGTERM');setTimeout(()=>process.exit(143),1000).unref();});
function launch(){while(active<limit&&next<qs.length){const q=qs[next++];active++;const child=spawn(process.execPath,[path.join(__dirname,'drive.cjs'),variant,q.id,q.question],{stdio:'inherit',env:process.env});children.add(child);child.on('exit',code=>{children.delete(child);active--;if(code)failed++;console.log(`batch ${q.id} exit=${code}`);if(next===qs.length&&active===0)process.exit(failed?1:0);launch();});}}
launch();
