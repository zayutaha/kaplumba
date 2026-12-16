import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
const html = readFileSync(new URL('../work/server/studio.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].filter(m => m[1].trim());
const script = scripts[1][1];
const check = spawnSync(process.execPath, ['--check','-'], { input: script, encoding:'utf8' });
assert.equal(check.status, 0, check.stderr || check.stdout);
assert.match(script, /find_urls\s*>=\s*40/);
assert.match(script, /read_page\s*>=\s*60/);
assert.match(script, /deadline/);
assert.match(script, /args\.mode = \(busy == null \? void 0 : busy\.deep\) \? "deep" : "quick"/);
assert.match(script, /deepSearch/);
assert.match(script, /deep2/);
assert.match(script, /deepSkill/);
assert.match(script, /busy\?\.deep/);
// Skill injection: auto-selected deep loads the same page-cached skill and carries it into later rounds.
assert.match(script, /if \(decision\.deep\)[\s\S]*?yield loadDeepSkill\(\)[\s\S]*?if \(content\) ai\.parts\.push\(\{ type: "text", text: "Deep research skill:/);
assert.match(script, /function loadDeepSkill\(\)[\s\S]*?if \(!deepSkillLoad\) deepSkillLoad = skillsApi\("\/deep-research"\)/);
assert.match(script, /if \(S\.deepSearch\)[\s\S]*?yield loadDeepSkill\(\)/);
// Per-result remaining budget line.
assert.match(script, /busy\?\.deep && \(p\.name === "find_urls" \|\| p\.name === "read_page"\)[\s\S]*?deepBudgetLine\(busy\.deepState\)/);
assert.match(script, /function withDeepBudget\(p, result\)[\s\S]*?return result \+ \(result \? "\\n\\n" : ""\) \+ deepBudgetLine\(busy\.deepState\)/);
const source = script.match(/function searchDecision\(input\)\s*\{[\s\S]*?\n\}/)?.[0];
assert.ok(source);
const hasSearchUrl = a => [a.url,a.uri,a.href,a.link].some(v => typeof v === 'string' && v.trim());
const searchQueries = a => (Array.isArray(a.queries) ? a.queries : [a.queries]).filter(q => typeof q === 'string' && q.trim());
const decide = new Function('hasSearchUrl','searchQueries',`${source};return searchDecision;`)(hasSearchUrl,searchQueries);
assert.equal(decide({mode:'deep',queries:['x']}).deep,true);
assert.equal(decide({mode:'wide',queries:['x']}).wide,false);  // R17: wide removed
const budgetSource = script.match(/function deepBudgetDone\([\s\S]*?\n\}/)?.[0];
const done = new Function(`${budgetSource};return deepBudgetDone;`)();
assert.equal(done({calls:{find_urls:39,read_page:59},deadline:1000},999),false);
assert.equal(done({calls:{find_urls:40,read_page:0},deadline:1000},999),true);
assert.equal(done({calls:{find_urls:0,read_page:60},deadline:1000},999),true);
assert.equal(done({calls:{find_urls:0,read_page:0},deadline:1000},1000),true);
const lineSource = script.match(/function deepBudgetLine\([\s\S]*?\n\}/)?.[0];
assert.ok(lineSource);
const budgetLine = new Function(`${lineSource};return deepBudgetLine;`)();
assert.equal(budgetLine({calls:{find_urls:3,read_page:7},deadline:180000},60001), 'Deep search budget left: 37 searches, 53 page reads, 1 min.');
assert.equal(budgetLine({calls:{find_urls:40,read_page:60},deadline:1},60001), 'Deep search budget left: 0 searches, 0 page reads, 0 min.');
// Toggle path enables deep at generation start and injects skill before making the request.
assert.match(script, /research: researchTurn/);
assert.match(script, /if \(planTurn\)[\s\S]*?yield loadDeepSkill\(\)/);
console.log('deep mode checks passed');
