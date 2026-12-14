const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/skills/';
const ids=fs.readdirSync('skills').map(f=>f.slice(0,-3));
(async()=>{
if(process.argv.includes('--install')){
 const bak=fs.mkdtempSync(root+'../skills-backup-');
 for(const id of ids){
  const dir=root+id,path=dir+'/SKILL.md';
  fs.mkdirSync(dir,{recursive:true});
  if(fs.existsSync(path))fs.copyFileSync(path,bak+'/'+id+'.md');
  fs.copyFileSync('skills/'+id+'.md',path);
 }
}
const {skills}=await (await fetch('http://127.0.0.1:18821/studio/skills')).json();
for(const id of ids)assert.equal(skills.find(s=>s.id===id)?.description,fs.readFileSync('skills/'+id+'.md','utf8').split('\n')[1],id);
})();
