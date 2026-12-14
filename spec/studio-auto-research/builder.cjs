// Generate the startup builder from exactly the same public functions as the UI.
const fs=require('node:fs')
const html=fs.readFileSync(process.argv[2],'utf8')
function fn(name){
 const match=html.match(new RegExp('function '+name+'\\([\\s\\S]*?\\n}'))
 if(!match) throw Error(name)
 return match[0]
}
const constants=html.slice(html.indexOf('const STUDIO_STYLE ='),html.indexOf('function studioSystemPrompt'))
const src=`module.exports=function build(TOOLS,skills,model){
const __spreadProps=Object.assign,__spreadValues=Object.assign;
const latestSkills={rows:skills.map(({id,name,description})=>({id,name,description})).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)};
${constants}
${['toolSchemas','skillIndex','studioSystemPrompt','studioCacheSalt'].map(fn).join('\n')}
const messages=[studioSystemPrompt("",null),skillIndex()].filter(Boolean).map(content=>({role:"system",content}));
messages.push({role:"user",content:"."});
return {model,messages,tools:toolSchemas(),cache_salt:studioCacheSalt(),_splash_prefill_only:true,max_tokens:1,stream:false}
}`
fs.writeFileSync(process.argv[3],src)
