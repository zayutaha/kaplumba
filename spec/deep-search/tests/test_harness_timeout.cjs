const assert = require('node:assert/strict');
const fs = require('node:fs');
const driver = fs.readFileSync(new URL('../harness/drive.cjs', `file://${__filename}`), 'utf8');
assert.match(driver, /await page\.evaluate\(\(\)=>\{ void send\(\); \}\);/);
assert.match(driver, /try \{ await page\.waitForFunction\(\(\)=>!busy&&!sending,null,\{timeout:maxMs\}\); \}/);
assert.match(driver, /researchTimedOut=true/);
assert.match(driver, /saved partial transcript/);
assert.match(driver, /research_timed_out:researchTimedOut/);
console.log('harness timeout checks passed');
