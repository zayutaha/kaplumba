# T1b UI follow-up report

Implemented in `external/server/studio.html` only. The page now routes the completed replacement node through a scroll settling helper: it follows the bottom across animation frames and a delayed layout pass, and re-settles after any pending image load. Skills read responses continue to unwrap `{skill: ...}` and the response's `builtin` field makes editor fields read-only. Existing stable schema/policy construction, tool execution gates, preset semantics, and Skills editor flows were retained. The existing drawing and Skills CSS rules were each present once; no duplicate block needed removal. Attachment validation was not changed.

## Focused checks

Command:

```sh
node <<'NODE'
const fs=require('fs');
const html=fs.readFileSync('external/server/studio.html','utf8');
const scripts=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].map(m=>m[1]).filter(s=>s.trim());
if(!scripts.length) throw Error('no inline scripts found');
for(const s of scripts) new Function(s);
console.log(`inline JavaScript syntax: PASS (${scripts.length} script block(s))`);
const checks={
  'stable schemas and static guidance': /function toolSchemas\(\)\{ return TOOLS\.map\(t=>t\.schema\); \}/.test(html)&&/if\(toolSchemas\(\)\.length\) sys=.*TOOL_SYS/.test(html),
  'disabled policy after history and before newest user': /history\.splice\(lastUser<0\?history\.length:lastUser,0,policy\)/.test(html),
  'disabled tool gate before server request': /async function postTool\(p,approved,signal\)\{\s*const off=toolOff\(p\.name\); if\(off\) return/.test(html),
  'sampler presets set explicit/default values; preserve max tokens': /if\(!preserveValues\) for\(const f of FIELDS\) if\(f\.key!=="max_tokens"\) S\.vals\[f\.key\]=Object\.prototype\.hasOwnProperty\.call\(p,f\.key\)\?p\[f\.key\]:f\.default/.test(html),
  'paired Thinking toggle preserves sampler values': /if\(twin\) applyPreset\(twin\.id,false,true\)/.test(html),
  'Thinking and effort request fields preserved': /body\.chat_template_kwargs=\{enable_thinking:!!S\.think\}/.test(html)&&/body\.reasoning_effort=effortNow\(\)/.test(html),
  'Skills unwraps skill response and honors builtin read-only': /skill=x\.skill\|\|x/.test(html)&&/skill\.builtin\|\|sk\.builtin/.test(html),
  'final answer scroll follows replacement/layout': /scrollToLatest\(completed\)/.test(html)&&/function scrollToLatest\(node\)/.test(html)&&/setTimeout\(settle,120\)/.test(html),
  'no duplicate drawing/skills CSS': (html.match(/\.drawing\{/g)||[]).length===1&&(html.match(/#skillsBox\{/g)||[]).length===1,
};
for(const [name,ok] of Object.entries(checks)){console.log(`${ok?'PASS':'FAIL'} ${name}`);if(!ok)process.exitCode=1}
NODE
```

Results: PASS. Two inline script blocks parsed. All eight focused source checks passed: stable schemas/static guidance, policy suffix placement, pre-request off gate, normal preset defaults with Max Tokens preserved, paired Thinking preset preservation, Thinking/effort fields, Skills response/read-only behavior, final-scroll settling, and absence of duplicate drawing/Skills CSS.

Live UI/browser verification was not run, per coordinator instructions. No Studio, model, or server was started. No staging or commit was performed.

## Worktree status

`git status --short`:

```text
 M WORKER-RULES.md
?? external/
?? spec/inkling-studio-options-visuals/
?? ui_followup_worker_task.md
```

The workspace has pre-existing untracked task inputs and docs; this task's authored files are `external/server/studio.html` and this report.
