module.exports = async function previewPages(p, approved, signal) {
  const a=JSON.parse(p.args);
  if (approved || a.mode==="full" || a.whole || a.end!=null || a.start)
    return postOriginal(p,approved,signal);
  const urls=a.urls?.length?a.urls:[a.url];
  const pages=await Promise.all(urls.map(async url=>{
    const r=await postOriginal({...p,args:JSON.stringify({url,mode:"full"})},approved,signal);
    if(!r.ok) return r;
    const m=/^\[chars 0–(\d+) of (\d+)\]/.exec(r.output);
    if(!m || +m[1]<=6000) return r;
    const chars=Array.from(r.output.slice(m[0].length).split(/\n\n Next: call read_page|\n\n End of page\./)[0]);
    // Include title/URL in this preview. Overlap the next read to avoid losing boundaries.
    const map=[];
    for(let i=5600;i<chars.length && map.length<10;i+=6000){
      const sample=chars.slice(i,i+6000).join('');
      const heading=sample.match(/^(?:#{1,4} |(?:question|section|chapter|PDF page|Q\.?\s*\d|\d+[.)])\s*).{1,60}/im);
      map.push(Math.max(0,i-400)+': '+(heading?.[0]||sample.trim().slice(0,55)).replace(/\s+/g,' '));
    }
    const more=+m[2]>+m[1]?' More beyond '+m[1]+'.':'';
    return {...r,output:'[Preview of '+m[2]+' characters]\n'+chars.slice(0,6000).join('')+
      '\nLater sections (approximate start offsets, previews only):\n'+map.join('\n')+more+
      '\nRead relevant ranges with start/end. For complete sets use full and continue from the returned end until covered. Flag gaps.'};
  }));
  if(pages.length===1)return pages[0];
  return {ok:pages.some(r=>r.ok),sources:pages.flatMap(r=>r.sources||[]),
    output:pages.map((r,i)=>'Page '+(i+1)+' '+urls[i]+'\n'+r.output).join('\n\n')};
}
