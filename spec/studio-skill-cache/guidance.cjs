const fs=require('node:fs'),file=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
const h=fs.readFileSync(file,'utf8');
const updated=h.replace(/^const STUDIO_TOOLS_SEARCH = .*;$/m,'const STUDIO_TOOLS_SEARCH = "For clear questions use find_urls then read_page unless offline. Choose chars from page length and task: set chars equal to the reported length for short relevant pages (never exceed remaining characters), a focused passage for one fact, a small sample if length or relevance is unclear. For whole lists, tables or papers cover every requested item across ranges. Continue at the returned start, or search another source for gaps. Cite read sources inline. Stop when supported.";')
.replace(/^const STUDIO_TOOL_REMINDER = .*;$/m,'const STUDIO_TOOL_REMINDER = "Choose relevant hits. Call read_page with explicit chars per URL (60000 total max). For known lengths use at most length minus start. Use separate calls for different sizes. If no hit fits, refine find_urls. Never answer from snippets.";');
if(process.argv.includes('--install')){
 fs.copyFileSync(file,file+'.pre-read-guidance-'+Date.now());
 fs.writeFileSync(file,updated);
}
require('node:assert/strict').equal(fs.readFileSync(file,'utf8').includes('Choose chars from page length and task'),true,'missing read policy');
