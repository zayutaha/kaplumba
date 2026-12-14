const fs=require('node:fs'),assert=require('node:assert/strict');
const path=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
const html=fs.readFileSync(path,'utf8');
const old='_studioNote: studioTurnNote(clarified, quick, date)';
if(html.includes('const instantDirective =')) process.exit(0);
assert(html.includes(old));
const updated=html.replace(old,'_studioNote: studioTurnNote(clarified, quick, date) + instantDirective')
.replace('  return { role: "user", content: text, _studioResearchClarified:',`  const instantDirective = effort === "instant" && !quick && /inkling/i.test(model?.id || "")
    ? " This turn only: Skip deliberation and preambles. Call required tools or answer directly. Include requested solution steps."
    : "";
  return { role: "user", content: text, _studioResearchClarified:`);
assert(updated.includes('const instantDirective ='));
fs.copyFileSync(path,path+'.before-instant-note-'+Date.now());
fs.writeFileSync(path,updated);
