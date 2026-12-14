const fs=require('node:fs'),root=process.env.HOME+'/.kaplumba/';
const page=root+'bin/stack-s93/root/server/studio.html',tpl=root+'studio-runtime/studio-inkling.jinja';
let html=fs.readFileSync(page,'utf8');
const rules={
STYLE:'Answer directly in the requested format or concise Markdown. Infer typos. Clarify only a missing subject. Complete every item with requested steps. For exercises preserve question wording. Use separate $$...$$ display blocks for math, units and formulas. No speculative self-talk.',
TOOLS_SEARCH:'Search every substantive question and unfamiliar fact unless asked offline. Use find_urls then read_page. Cite matching primary evidence inline and move on. Check only gaps or conflicts.',
TOOLS_DISPLAY:'Visuals only on request. Load the matching skill first.',
TOOLS_CODE:'Use code on request or for difficult calculations. Access user files only on request.',
TOOL_OFF:'Never retry disabled tools. If search fails, solve independently and flag unverified claims.',
REMINDER:'Keep queries on topic. Expand abbreviations in context. Use display math.',
TOOL_REMINDER:'Read the best hits. Never answer from snippets.'};
for(const [k,v] of Object.entries(rules))html=html.replace(new RegExp('^const STUDIO_'+k+' = .*;$','m'),()=> 'const STUDIO_'+k+' = '+JSON.stringify(v)+';');
html=html.replace(/^const STUDIO_TOOLS_CHEMISTRY = .*;\n/m,'').replace('    parts.push(STUDIO_TOOLS_CHEMISTRY);\n','');
fs.writeFileSync(page,html);
let t=fs.readFileSync(tpl,'utf8');
t=t.replace('{{- "<|message_system|><|content_text|>" ~ messages[0].content ~ "<|end_message|>" -}}',String.raw`{%- set split_catalog = messages[0].content.split("\n\nAvailable skills (id | name | when to use).", 1) -%}
{{- "<|message_system|><|content_text|>" ~ split_catalog[0] ~ "<|end_message|>" -}}`);
t=t.replace('{%- set state = namespace(effort_emitted=false) -%}',`{%- if split_catalog is defined and split_catalog|length == 2 -%}
{{- "<|message_system|><|content_text|>Available skills (id | name | when to use)." ~ split_catalog[1] ~ "<|end_message|>" -}}
{%- endif -%}
{%- set state = namespace(effort_emitted=false) -%}`);
fs.writeFileSync(tpl,t);
