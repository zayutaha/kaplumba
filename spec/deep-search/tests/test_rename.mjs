import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const html = readFileSync(new URL('../work/server/studio.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].filter(m => m[1].trim());
assert.ok(scripts.length >= 2, 'expected Studio application script');
const script = scripts[1][1];
const check = spawnSync(process.execPath, ['--check', '-'], { input: script, encoding: 'utf8' });
assert.equal(check.status, 0, check.stderr || check.stdout);

assert.doesNotMatch(html, /id="wideSearchPill"/, 'removed wide-search pill must not render');
assert.match(script, /enum:\s*\["quick",\s*"deep"\]/, 'schema advertises only quick and deep');
assert.match(script, /\.slice\(0, 4\)/, 'normal search accepts up to four parallel queries');
assert.match(script, /args\.mode = \(busy == null \? void 0 : busy\.deep\) \? "deep" : "quick"/,
  'any mode outside an active deep search (incl. legacy "wide") runs as normal search');

const schemaSource = script.match(/function toolSchemas\(\)\s*\{[\s\S]*?\n\}/)?.[0];
assert.ok(schemaSource, 'toolSchemas must remain extractable');
const schemas = new Function('TOOLS', `const __spreadValues = (a, b) => Object.assign(a, b), __spreadProps = (a, b) => Object.assign(a, b); ${schemaSource}; return toolSchemas;`)([{name:'find_urls',schema:{function:{parameters:{properties:{}}}}}]);
const mode = schemas()[0].function.parameters.properties.mode;
assert.deepEqual(mode.enum, ['quick','deep']);

const decisionSource = script.match(/function searchDecision\(input\)\s*\{[\s\S]*?\n\}/)?.[0];
assert.ok(decisionSource, 'searchDecision function must be extractable');
const parseArgs = p => typeof p.args === 'string' ? JSON.parse(p.args) : p.args;
const hasSearchUrl = a => [a.url,a.uri,a.href,a.link].some(v => typeof v === 'string' && v.trim());
const searchQueries = a => {
  const batch = Array.isArray(a.queries) ? a.queries : [a.queries];
  const one = [a.query,a.q,a.search_query,a.search,a.text].find(q => typeof q === 'string' && q.trim());
  return [...new Set([one,...batch].filter(q => typeof q === 'string' && q.trim()))].slice(0,4);
};
const decide = new Function('parseArgs','hasSearchUrl','searchQueries',`${decisionSource};return searchDecision;`)(parseArgs,hasSearchUrl,searchQueries);
assert.deepEqual(decide({mode:'wide',queries:['one','two']}), {wide:false}, 'legacy wide request uses normal search');
assert.deepEqual(decide({mode:'deep',queries:['one']}), {wide:false,deep:true}, 'model-selected deep with queries enters the plan flow');
assert.deepEqual(decide({mode:'deep'}), {wide:false,deep:true}, 'model may still request the deep plan flow');
assert.equal(searchQueries({queries:['a','b','c','d','e']}).length,4);

assert.match(script, /delete S\.wideSearch; store\.set\("settings", S\)/,
  'saved wideSearch preference is discarded when loading settings');
assert.match(script, /p\.searchMode === "deep2"/);
assert.doesNotMatch(script, /wasWide \? "Wide search"|Wide searching/,
  'old wide cards use the normal search label');
assert.match(script, /m\._studioDeepSearch[\s\S]*?p\.searchMode = "wide"/,
  'old chat search tool cards are still recognized for rendering');

console.log('normal search rename and compatibility checks passed');

// R17: normal search gets the repeat guard and the 12/12 cap; the guard only looks at this turn.
assert.match(script, /const activeResearch = busy\?\.deep \? busy\.deepState : busy\?\.wideState \|\| null;/, 'normal search has the repeat guard and cap');
assert.match(script, /const prior = \(busy\?\.ai\?\.parts \|\| \[\]\)/, 'repeat guard counts only this turn');
console.log('rename/R17 checks passed');
