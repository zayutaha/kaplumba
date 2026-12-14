const fs=require('node:fs'),assert=require('node:assert/strict');
const file=process.env.HOME+'/.kaplumba/bin/stack-s93/root/server/studio.html';
let h=fs.readFileSync(file,'utf8');
function section(from,to,replacement){
 const i=h.indexOf(from),j=h.indexOf(to,i);
 assert(i>=0&&j>i,from); h=h.slice(0,i)+replacement+h.slice(j);
}
section('async function previewPages(','function postOriginal(',fs.readFileSync('reads.js','utf8'));
section('    if(t.name==="read_page")','    if (t.name === "read_skill")',`    if(t.name==="read_page"){
      const fn=t.schema.function,{url,urls,start}=fn.parameters.properties;
      return {...t.schema,function:{...fn,description:"Choose how much to read using search lengths. Specify url or urls and chars per page. Use separate calls for different sizes. Read only relevant material. Continue missing sections with start and chars.",parameters:{type:"object",properties:{url,urls,start,chars:{type:"integer",minimum:1,maximum:60000,description:"Required character count per URL, up to 60000 total. Choose based on remaining length and evidence needed."}},required:["chars"]}}};
    }
`);
section('      } else {\n        const us = [...(Array.isArray(a.urls)', '    const limit = busy?.deep', '      }\n    }\n');
h=h.replace('start + 6000','start + (a.chars || 6000)').replace('Use full for complete sets or papers.', 'Specify chars based on the page length and evidence needed.').replace('Read relevant hits with read_page.', 'Results include extracted lengths when available. Read relevant hits with read_page and explicit chars.');
for(const m of h.matchAll(/<script>([\s\S]*?)<\/script>/g))new (require('node:vm').Script)(m[1]);
fs.copyFileSync(file,file+'.before-chars-'+Date.now());
fs.writeFileSync(file,h);
