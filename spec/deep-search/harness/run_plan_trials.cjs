const fs=require('fs'),path=require('path'),{spawn}=require('child_process');
const root=path.resolve(__dirname,'..'), qs=fs.readFileSync(path.join(root,'battery/questions.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
const ids=['school-01','school-02','multi-01','multi-02','recent-01','recent-02','technical-01','technical-02','product-01','product-02'];
const selected=ids.map(id=>qs.find(q=>q.id===id)); if(selected.some(q=>!q))throw Error('missing trial question');
let next=0,active=0,failed=0;const children=new Set();
for(const sig of ['SIGINT','SIGTERM'])process.on(sig,()=>{for(const c of children)c.kill('SIGTERM');setTimeout(()=>process.exit(130),1000).unref()});
function launch(){while(active<2&&next<selected.length){const q=selected[next++];active++;const c=spawn(process.execPath,[path.join(__dirname,'drive.cjs'),'plan',q.id,q.question],{stdio:'inherit',env:process.env});children.add(c);c.on('exit',code=>{children.delete(c);active--;if(code)failed++;if(next===selected.length&&!active)process.exit(failed?1:0);launch()})}}
launch();
