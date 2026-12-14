const fs=require('node:fs'), assert=require('node:assert/strict');
const page=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
const html=fs.readFileSync(page,'utf8');
const old=html.split('\n').find(line=>line.includes('eff = turnEfforts(nextMsg'));
assert(old && html.includes('if (!quick && eff === "instant"'));
const updated=html.replace('  let eff = null;','  let eff = null, turnEffort = null;')
.replace(old,`      const turns = nextMsg ? [...(c?.msgs || []), nextMsg] : (c?.msgs || []);
      const split = turnEfforts(turns);
      const lastUser = turns.findLastIndex(m => m.role === "user");
      // Keep the template prefix cached, but scope the native limit to this turn.
      turnEffort = lastUser >= 0 ? split.of(lastUser) : eff;
      eff = split.base || eff;`)
.replace('if (!quick && eff === "instant"', 'if (!quick && (turnEffort ?? eff) === "instant"');
assert(updated.includes('let eff = null, turnEffort'));
fs.copyFileSync(page,page+'.before-effort-switch-'+Date.now());
fs.writeFileSync(page,updated);
