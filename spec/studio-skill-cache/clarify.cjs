const fs=require('node:fs'),assert=require('node:assert/strict');
const file=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
let html=fs.readFileSync(file,'utf8');
function swap(a,b){if(html.includes(b))return;assert(html.includes(a),a);html=html.replace(a,()=>b)}
swap('If the subject is identifiable, act on the most likely meaning.', 'Use chat context. When the requested item is ambiguous, ask one specific question and stop. Never invent a substitute.');
swap('First step for any information or source request. Search the web even if details are missing: use likely terms and correct obvious typos.', 'Search for a clear target or missing evidence. Keep the topic and identifiers. Change queries when results fall short.');
swap('Search first for substantive questions AND requests needing outside context, even fragments. For documents, answer keys, standards or uncertain facts, retrieve the source instead of inventing one. Infer likely typos from context. Search plausible matches before asking for missing details. Read the best hits and cite matching evidence inline. Respect offline requests.', 'For clear questions and lookups use find_urls then read_page unless asked offline. Cite matching sources inline. Check each requested item. If coverage is incomplete, read relevant ranges or search new sources for gaps. Keep settled answers.');
swap('If search fails, solve independently and flag unverified claims.', 'When offline or useful alternatives are exhausted, label independent solutions and flag unverifiable details. Never invent official answers.');
swap('For factual questions or requests for materials, your FIRST action is find_urls, then read_page. Missing edition, year, set or other context? Search broadly first. Clarify only if results cannot resolve it. Skip greetings, rewrites and offline requests.', 'For clear factual requests your first action is find_urls, then read_page. Skip greetings, rewrites and offline requests.');
swap('  parts.push(STUDIO_REMINDER);',`  parts.push(STUDIO_REMINDER);
  parts.push("If different interpretations change the answer, ask one short question before tools and wait. An answer key needs the exact paper or questions: ask for a photo, link or identifier if missing. For clear concepts, lists and routine problems search without asking unless offline.");`);
swap('Use this evidence. Cite matching authoritative answers once. Move to unresolved items or answer now. Check only gaps or genuine conflicts.', 'Compare the evidence with every requested item. If complete, answer and cite now. If missing, read the relevant range or call find_urls with new terms for the gap and read another source. Never fill source gaps by guessing.');
swap('Read the best hits. Never answer from snippets.', 'Call read_page on relevant hits. If none match, refine find_urls for the missing evidence. Never answer from snippets.');
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new (require('node:vm').Script)(m[1]);
fs.copyFileSync(file,file+'.before-clarify-'+Date.now());
fs.writeFileSync(file,html);
