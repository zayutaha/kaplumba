const fs=require('node:fs'),assert=require('node:assert/strict');
async function previewPages(p,approved,signal){
  const a=JSON.parse(p.args),urls=a.urls?.length?a.urls:[a.url];
  const full=a.mode==="full"||a.whole===true;
  const range=!full&&(a.mode==="part"||a.end!=null||a.start!=null);
  const pages=await Promise.all(urls.map(url=>postOriginal({...p,args:JSON.stringify(
    range?{url,start:a.start,end:a.end}:{url,start:a.start,mode:"full"})},approved,signal)));
  const outputs=pages.map(r=>String(r.output||""));
  const limits=outputs.map(()=>0);
  let remaining=60000;
  for(const i of outputs.map((_,i)=>i).sort((i,j)=>outputs[i].length-outputs[j].length)){
    const count=limits.filter(n=>!n).length;
    limits[i]=Math.min(outputs[i].length||1,Math.floor(remaining/count),full?60000:range?15000:20000);
    remaining-=limits[i];
  }
  const chunks=outputs.map((out,i)=>{
    const m=/^\[chars (\d+)–(\d+) of (\d+)\]/.exec(out);
    const cap=limits[i],start=m?Number(m[1]):Number(a.start||0);
    if(out.length<=cap){
      if(m&&+m[2]<+m[3])return out+'\nIncomplete. Continue this URL with start='+m[2]+' if needed.';
      return out;
    }
    const body=m?out.slice(m[0].length):out;
    const cut=cap-500;
    const next=start+Math.max(1,Array.from(body.slice(0,cut)).length-400);
    const map=[];
    for(let j=cut;j<body.length&&map.length<5;j+=Math.ceil((body.length-cut)/5)){
      map.push('~'+(start+j)+': '+body.slice(j,j+46).replace(/\s+/g,' '));
    }
    return '[Partial page '+(i+1)+' of '+urls.length+'] '+body.slice(0,cut)+
      '\nLater samples (approx.): '+map.join(' | ')+
      '\nIncomplete. Continue this URL with start='+next+' and mode=full for missing items.';
  });
  if(pages.length===1)return {...pages[0],output:chunks[0]};
  return {ok:pages.some(r=>r.ok),failed:urls.filter((u,i)=>!pages[i].ok),
    sources:pages.flatMap(r=>r.sources||[]),output:chunks.join('\n\n')};
}
const path=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
let h=fs.readFileSync(path,'utf8');
const i=h.indexOf('async function previewPages('),j=h.indexOf('async function postTool(',i);
assert(i>0&&j>i);
h=h.slice(0,i)+previewPages.toString()+'\n'+h.slice(j);
h=h.replace(' ||\n      (urls.length > 1 && a.mode === "full")','')
.replace('a.mode || "part", urls.length > 1 ? 0 : Number(a.start || 0)','a.mode || (a.start!=null || a.end!=null ? "part":"auto"), Number(a.start || 0)')
.replace('JSON.stringify({urls:fresh})','JSON.stringify({...a,urls:fresh})')
.replace('    result = await previewPages(request, approved, signal);','    result = await previewPages(request, approved, signal);\n    result.failed?.forEach(url=>reads.delete(keys[fresh.indexOf(url)]));')
.replace('    if (t.name === "read_skill" || t.name === "read_page")',`    if(t.name==="read_page"){
      const fn=t.schema.function,params=fn.parameters,props=params.properties;
      return {...t.schema,function:{...fn,description:"Read up to four sources. Omit mode for automatic length. Use full for complete answers, lists and papers. Follow incomplete sections with start, or search another source if gaps remain.",parameters:{...params,properties:{...props,mode:{...props.mode,description:"part: 6000 chars. full: up to 60000 shared across URLs. Continue incomplete reads."}}}}};
    }
    if (t.name === "read_skill")`)
.replace('Call read_page on relevant hits. Never answer from snippets.','Read relevant hits with read_page. Use full for complete sets or papers. Never answer from snippets.');
for(const m of h.matchAll(/<script>([\s\S]*?)<\/script>/g))new (require('node:vm').Script)(m[1]);
fs.copyFileSync(path,path+'.before-pages-'+Date.now());
fs.writeFileSync(path,h);
