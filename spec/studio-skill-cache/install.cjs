const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.env.HOME+'/.kaplumba/',runtime=root+'studio-runtime/',page=root+'bin/stack-s93/root/server/studio.html',launcher=runtime+'python/bin/python3';
let html=fs.readFileSync(page,'utf8');
const backup=fs.mkdtempSync(root+'before-skill-cache-');
console.log(backup);
fs.copyFileSync(page,backup+'/studio.html');
fs.copyFileSync(launcher,backup+'/python3');
function sub(a,b){assert(html.includes(a),a);html=html.replace(a,()=>b)}
const catalog=fs.readFileSync('catalog.js','utf8');
sub('function refreshToolGuidance()',catalog+'\nfunction refreshToolGuidance()');
sub('TOOLS = d.tools || [];','TOOLS = d.tools || [];\n        if (!latestSkills) yield refreshCatalog().catch(()=>{});');
sub('yield refreshToolGuidance();',`yield refreshToolGuidance();
      if (!owner.skillSnapshot && caps.tools) {
        try { awaitPlaceholder refreshCatalog(); awaitPlaceholder pinCatalog(owner); }
        catch { toast("Could not snapshot skills. Using live tools."); }
      }`.replaceAll('awaitPlaceholder','yield'));
sub('memorySnapshot: frozenMemory(owner)','skillSnapshot: owner.skillSnapshot, memorySnapshot: frozenMemory(owner)');
sub('memorySnapshot: frozenMemory(chat)','skillSnapshot: chat.skillSnapshot, memorySnapshot: frozenMemory(chat)');
sub('const history = sys ? [{ role: "system", content: sys }] : [];',`const history = sys ? [{ role: "system", content: sys }] : [];
  const catalogText=skillIndex(c);
  if(catalogText) history.push({role:"system",content:catalogText});
  const prefixCount=history.length;`);
sub('budget, sys ? 1 : 0)','budget, prefixCount)');
sub('if (t.name !== "find_urls") return t.schema;',`if (t.name === "read_skill" || t.name === "read_page") return {...t.schema,function:{...t.schema.function,description:t.name==="read_skill"?"Load one relevant skill by id from the skill index. Reuse it throughout the chat.":"Read up to four page previews. Jump via start/end. For complete sets use full on one URL and continue past 60000 if needed. Cite pages read."}};
    if (t.name !== "find_urls") return t.schema;`);
sub('async function postTool(',require('./preview.cjs').toString()+'\nasync function postTool(');
sub('result = await postOriginal(request, approved, signal);','result = await previewPages(request, approved, signal);');
sub('    if (p.name === "memory") {\n      const owner = (busy',`    const localSkill=skillResult(p,busy?.owner || chat);
    if(localSkill)return localSkill;
    if (p.name === "memory") {
      const owner = (busy`);
sub('if (!deepSkillLoad) deepSkillLoad = skillsApi("/deep-research");\n  return deepSkillLoad;',`const content=pinnedSkill(busy?.owner || chat,"deep-research");
  return content ? Promise.resolve({content}) : skillsApi("/deep-research");`);
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new (require('node:vm').Script)(m[1]);
let template=fs.readFileSync(runtime+'inkling-unbound-model/tokenizer/chat_template.jinja','utf8');
const i=template.indexOf('{%- if tools -%}'),j=template.indexOf('{%- set state =',i);
assert(i>0&&j>i);
template=template.slice(0,i)+`{%- if tools and messages and messages[0].role == "system" and messages[0].content is string -%}
{{- "<|message_system|><|content_text|>" ~ messages[0].content ~ "<|end_message|>" -}}
{%- set messages = messages[1:] -%}
{%- endif -%}
`+template.slice(i);
fs.writeFileSync(runtime+'studio-inkling.jinja',template);
const sh=fs.readFileSync(launcher,'utf8');
assert(sh.startsWith('#!/bin/sh\nexec '));
fs.writeFileSync(launcher,sh.replace('exec ',`if [ "$2" = server.server ] && [ "$3" = "$HOME/.kaplumba/studio-runtime/inkling-unbound-model" ]; then
  set -- "$@" --chat-template-file "$HOME/.kaplumba/studio-runtime/studio-inkling.jinja"
fi
exec `));
fs.writeFileSync(page,html);
