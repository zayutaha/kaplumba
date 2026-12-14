const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const src=html.slice(html.indexOf('function studioTurnNote('),html.indexOf('function studioDraftMessage('));
const text='Explain each result. '.repeat(2000);
for(const [effort,quick,id,expected] of [['instant',false,'local/inkling-2-mini',true],['minimal',false,'inkling',false],['high',false,'inkling',false],['instant',true,'inkling',false],['instant',false,'other',false]]){
  const m=vm.runInNewContext(src+';studioUserMessage(null,text)',{text,model:{id},researchFollowUp:()=>false,quickAnswerEnabled:()=>quick,studioEffortId:()=>effort,STUDIO_REMINDER:'test'});
  assert.equal(m.content,text);
  assert.equal(m._studioNote.includes('Skip deliberation'),expected,effort+' '+id+' quick='+quick);
}
