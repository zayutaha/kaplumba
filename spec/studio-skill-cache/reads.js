async function sizedSearch(result, signal) {
  if (!result.ok || !result.sources?.length) return result;
  const urls=[...new Set(result.sources.map(s=>s.url).filter(Boolean))];
  const sizes=new Map(), queue=urls.slice();
  const timeout=AbortSignal.timeout(3500);
  const stop=signal?AbortSignal.any([signal,timeout]):timeout;
  async function worker(){
    while(queue.length && !stop.aborted){
      const url=queue.shift();
      try{
        const r=await gatewayTool("read_page",{url,start:1,end:1},false,stop);
        const hit=r.ok && /^\[chars 1–1 of (\d+)\]/.exec(r.output);
        if(hit)sizes.set(url,Number(hit[1]));
      }catch(e){if(signal?.aborted)throw e;}
    }
  }
  await Promise.all(Array.from({length:Math.min(4,urls.length)},worker));
  const rows=urls.map(url=>url+" | "+(sizes.get(url)??"unknown")+" chars");
  return {...result,output:result.output+"\nExtracted lengths (choose chars per read):\n"+rows.join("\n")};
}
async function postTool(p,approved,signal){
  if(p.name==="find_urls"){
    let args;
    try{args=JSON.parse(p.args);}catch{}
    if(args?.url||args?.urls||args?.uri||args?.href||args?.link)
      return {ok:false,output:"Use read_page with url and chars to read a page."};
    return sizedSearch(await postOriginal(p,approved,signal),signal);
  }
  if(p.name!=="read_page")return postOriginal(p,approved,signal);
  const off=toolOff(p.name);
  if(off)return {ok:false,denied:true,output:off};
  let a;
  try{a=JSON.parse(p.args);}catch{}
  const urls=Array.isArray(a?.urls)&&a.urls.length?a.urls:[a?.url];
  const start=a?.start??0, chars=a?.chars;
  if(!Number.isSafeInteger(chars)||chars<1||chars*urls.length>60000||
     !Number.isSafeInteger(start)||start<0||!Number.isSafeInteger(start+chars)||
     urls.length>4||urls.some(u=>typeof u!=="string"||!u.trim()))
    return {ok:false,output:"Choose a positive integer chars per URL (60000 total max), url or urls (1–4), optional nonnegative start. No default. Retry with chars."};
  const reads=busy?(busy.pageReads??=new Set()):new Set();
  const pages=await Promise.all(urls.map(async url=>{
    const key=JSON.stringify([url.split("#")[0],start,chars]);
    if(reads.has(key))return {ok:true,output:"Already requested this range. Use earlier evidence or choose another range."};
    reads.add(key);
    const parts=[];
    let r,done=false,pos=start;
    try{
      while(pos<start+chars){
        const end=Math.min(pos+6000,start+chars);
        r=await gatewayTool("read_page",{url,start:pos,end},approved,signal);
        if(!r.ok)return {...r,output:[...parts,r.output].join("\n")};
        const span=/^\[chars (\d+)–(\d+) of (\d+)\]/.exec(r.output);
        if(!span)return r;
        const next=Number(span[2]),total=Number(span[3]);
        parts.push(r.output.replace(/\n\n Next: call read_page[^\n]*/,""));
        if(next>=total||next<=pos)break;
        pos=next;
        if(pos>=start+chars)parts.push("More available. Choose start="+pos+" and chars if needed.");
      }
      done=true;
      return {...r,output:parts.join("\n")};
    }finally{if(!done)reads.delete(key);}
  }));
  if(pages.length===1)return pages[0];
  return {ok:pages.some(r=>r.ok),sources:pages.flatMap(r=>r.sources||[]),output:pages.map((r,i)=>"Page "+(i+1)+"\n"+r.output).join("\n\n")};
}
