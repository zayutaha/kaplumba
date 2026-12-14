const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/';
const page=root+'studio.html',skill=root+'skills/chemistry/SKILL.md';
const rules={
 STYLE:'Answer first. Follow a matching official marking scheme or authoritative source, cite it and move on. No “hmm”, speculation or second-guessing. Flag genuine conflicts briefly. Infer intent despite typos. Clarify once without tools only if the subject is missing. Follow user format, otherwise use concise Markdown, short lookups, headings for long answers and tables only for comparisons. Complete every item in one reply. Reproduce exercise prompts verbatim with full worked solutions. Only at the output limit say “Say **continue** for the rest.”\nMath, units and formulas: separate $$...$$ display blocks only. Use \\mathrm{}, \\text{}, \\boxed{} for finals. No inline, Unicode, code or bold math.',
 TOOLS_SEARCH:'Search before answering every substantive question, even simple problems. Verify unfamiliar, uncertain or recent facts. Skip greetings, pure rewrites and explicit offline requests. find_urls (quick by default, up to 4 distinct parallel queries for broad tasks) → read_page on best hits → cite pages read as Markdown links. Never rely on snippets. Read adjacent parts as needed, full only for whole sets, tables, keys or chapters.',
 TOOLS_DISPLAY:'Visuals only on request: read_skill then draw_svg or render_component.',
 TOOLS_CHEMISTRY:'Only for chemistry questions, call read_skill("chemistry") first. For other subjects go straight to find_urls.',
 TOOLS_CODE:'Python/terminal on request or for error-prone calculations/data. User files only on request.',
 TOOL_OFF:'Never retry disabled tools. If search fails or is off, solve independently, flag unverified claims and never invent citations.',
 REMINDER:'Keep every query on the requested topic. Expand abbreviations in context (Class 12 AC = alternating current, physics). Use display math only.',
 TOOL_REMINDER:'After find_urls call read_page. For missing or unreadable items try other sources. Complete all items using display math only.'
};
let html=fs.readFileSync(page,'utf8'),chem=fs.readFileSync(skill,'utf8');
const start=html.indexOf('const STUDIO_STYLE ='),end=html.indexOf('function studioSystemPrompt(');
assert(start>0 && end>start);
const block=html.slice(start,end);
assert.deepEqual([...block.matchAll(/^const STUDIO_(\w+) =/gm)].map(m=>m[1]),Object.keys(rules));
html=html.slice(0,start)+Object.entries(rules).map(([k,v])=>'const STUDIO_'+k+' = '+JSON.stringify(v)+';\n').join('')+html.slice(end);
chem=chem.replace(/^- \*\*Web-first for big.*$/m,'- Verify even short concepts online unless asked to stay offline. If unavailable, solve independently.');
assert(!chem.includes('answer directly without web search'));
const backup=fs.mkdtempSync(root+'../search-first-');
for(const f of [page,skill]) fs.copyFileSync(f,backup+'/'+f.split('/').pop());
console.log(backup);
for(const [f,data] of [[skill,chem],[page,html]]) if(fs.readFileSync(f,'utf8')!==data) fs.writeFileSync(f,data);
let live=fs.readFileSync(page,'utf8');
if(!live.includes('async function postTool(')){
  assert(live.includes('function postTool(p, approved, signal)'));
  live=live.replace('function postTool(p, approved, signal)',()=>require('./guard.cjs').toString()+'\nfunction postOriginal(p, approved, signal)');
}
if(!live.includes("Use this evidence.")) live=live.replace('FORMAT_REMINDED_TOOLS.has(t.name) ? body','t.name === "read_page" ? body + "\\n\\nUse this evidence. Answer when sufficient. Only read new ranges or other sources for missing details." : FORMAT_REMINDED_TOOLS.has(t.name) ? body');
fs.writeFileSync(page,live);
const research=root+'skills/web-research/SKILL.md';
fs.copyFileSync(research,backup+'/web-research.md');
const updated=fs.readFileSync(research,'utf8').replace('Read several independent sources when the answer has multiple parts or sources disagree, favoring primary sources.', 'Prefer matching official sources. Skip further checks for settled items. Seek more evidence only for gaps or genuine conflicts.');
assert(updated.includes('settled items'));
fs.writeFileSync(research,updated);
live=live.replace('Use this evidence. Answer when sufficient. Only read new ranges or other sources for missing details.', 'Use this evidence. Cite matching authoritative answers once. Move to unresolved items or answer now. Check only gaps or genuine conflicts.');
fs.writeFileSync(page,live);
