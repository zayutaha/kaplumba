const fs=require('node:fs'),assert=require('node:assert/strict');
const page=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
let html=fs.readFileSync(page,'utf8');
const rules={
TOOLS_SEARCH:'Search first for substantive questions AND requests needing outside context, even fragments. For documents, answer keys, standards or uncertain facts, retrieve the source instead of inventing one. Infer likely typos from context. Search plausible matches before asking for missing details. Read the best hits and cite matching evidence inline. Respect offline requests.',
REMINDER:'Use display math. Keep queries on topic.',
};
for(const [key,value] of Object.entries(rules)){
 const re=new RegExp('^const STUDIO_'+key+' = .*;$','m');
 assert(re.test(html)); html=html.replace(re,()=> 'const STUDIO_'+key+' = '+JSON.stringify(value)+';');
}
const anchor='  parts.push(STUDIO_REMINDER);';
assert(html.includes(anchor));
if(!html.includes('your FIRST action') && !html.includes('For lookups and missing context'))html=html.replace(anchor,()=>`  if (S.search && !quick) parts.push("For lookups and missing context, call find_urls now, then read_page. Search even for short or misspelled requests. Skip casual chat, rewrites and requests to stay offline.");
`+anchor);
html=html.replace('Clarify only a missing subject.', 'If the subject is identifiable, act on the most likely meaning.')
.replace('Call required tools or answer directly.', 'Follow the search policy before answering.')
.replace('const fn = t.schema.function;', 'const fn = {...t.schema.function, description:"First step for any information or source request. Search the web even if details are missing: use likely terms and correct obvious typos. Up to four distinct queries. Read relevant hits with read_page."};')
.replace('For lookups and missing context, call find_urls now, then read_page. Search even for short or misspelled requests. Skip casual chat, rewrites and requests to stay offline.', 'For factual questions or requests for materials, your FIRST action is find_urls, then read_page. Missing edition, year, set or other context? Search broadly first. Clarify only if results cannot resolve it. Skip greetings, rewrites and offline requests.');
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new (require('node:vm').Script)(m[1]);
if(html!==fs.readFileSync(page,'utf8')){
 fs.copyFileSync(page,page+'.before-context-'+Date.now());
 fs.writeFileSync(page,html);
}
