import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const html = readFileSync(new URL('../work/server/studio.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].filter((match) => match[1].trim());
assert.ok(scripts.length >= 2, 'expected second inline script');
const script = scripts[1][1];
const check = spawnSync(process.execPath, ['--check', '-'], { input: script, encoding: 'utf8' });
assert.equal(check.status, 0, check.stderr || check.stdout);

assert.match(script, /mode:\s*\{[^}]*enum:\s*\[[^\]]*"wide"/s, 'find_urls schema must include wide');
assert.doesNotMatch(html, /(?:aria-label|title|>)[^<"']*Deep search|Deep searching/i,
  'user-visible search labels must not say Deep search or Deep searching');

const source = script.match(/function searchDecision\(input\)\s*\{[\s\S]*?\n\}/)?.[0];
assert.ok(source, 'searchDecision function must be extractable');
const hasSearchUrl = (a) => [a.url, a.uri, a.href, a.link].some((v) => typeof v === 'string' && v.trim());
const searchQueries = (a) => (Array.isArray(a.queries) ? a.queries : [a.queries])
  .filter((q) => typeof q === 'string' && q.trim());
const searchDecision = new Function('hasSearchUrl', 'searchQueries', `${source}; return searchDecision;`)(hasSearchUrl, searchQueries);
assert.equal(searchDecision({ mode: 'deep', queries: ['topic'] }).wide, true, 'deep alias must enter wide path');
assert.equal(searchDecision({ mode: 'wide', queries: ['topic'] }).wide, true, 'wide must enter wide path');

console.log('rename checks passed');
