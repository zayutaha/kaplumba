const assert=require('node:assert/strict'),vm=require('node:vm');
(async()=>{
const html=await (await fetch('http://127.0.0.1:18821/')).text();
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new vm.Script(m[1]);
assert(!/Search plausible matches before asking|your FIRST action|even if details are missing/.test(html),'unconditional search still overrides clarification');
const src=html.slice(html.indexOf('const FORMAT_REMINDED_TOOLS'),html.indexOf('function studioUserMessage('));
for(const quick of [true,false]){
 const ctx={quick,S:{search:true},HISTORY_TOOL_CHARS:64000};
 const [note,page,search]=vm.runInNewContext(src+';[studioTurnNote(false,quick,"today"),toolContent({name:"read_page",result:"partial"}),toolContent({name:"find_urls",result:"hits"})]',ctx);
 assert(note.includes('ask one') && note.includes('wait'));
 assert(page.includes('find_urls') && page.includes('missing') && search.includes('read_page'));
}
})();
