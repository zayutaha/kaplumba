let latestSkills = null;
async function refreshCatalog() {
  if (!caps.tools) return;
  const {skills}=await skillsApi("");
  const rows=skills.map(({id,name,description})=>({id,name,description})).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
  latestSkills={rows};
}
function skillIndex(c) {
  const snapshot=c?.skillSnapshot || latestSkills;
  if (!snapshot?.rows.length || !TOOLS.some(t=>t.name==="read_skill")) return "";
  return "Available skills (id | name | when to use). Call read_skill once per relevant skill before answering. Reuse prior instructions. Grade submitted paper answers with cbse-checker.\n"+
    snapshot.rows.map(s=>[s.id,s.name,s.description].join(" | ")).join("\n");
}
async function pinCatalog(owner) {
  if(owner.skillSnapshot || !latestSkills) return;
  const rows=latestSkills.rows;
  const versions=await Promise.all(rows.map(async ({id})=>{
    const {skill}=await skillsApi("/"+encodeURIComponent(id));
    const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(skill.content));
    const key="skill."+Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
    if(!store.get(key,null))store.set(key,skill.content);
    return [id,key];
  }));
  owner.skillSnapshot={rows,versions:Object.fromEntries(versions)};
}
function pinnedSkill(owner,id){
  const key=owner?.skillSnapshot?.versions?.[id];
  return typeof key==="string"?store.get(key,null):null;
}
function skillResult(p,owner) {
  if(p.name==="list_skills")return {ok:true,output:skillIndex(owner)};
  if(p.name!=="read_skill")return;
  let id;
  try{id=JSON.parse(p.args).id;}catch{return;}
  const content=pinnedSkill(owner,id);
  if(!content)return;
  const seen=owner.msgs.slice(owner.win||0).some(m=>m.parts?.some(t=>t.name==="read_skill"&&t.result===content));
  return {ok:true,output:seen?"Already loaded. Use the instructions above.":content};
}
