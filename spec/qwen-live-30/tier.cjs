const fs=require('fs'),assert=require('assert/strict')
const sizes=Array(24576).fill(0)
const lines=fs.readFileSync(process.env.HOME+'/.kaplumba/models/.qwen38-sc117/packed/experts.idx','utf8').trim().split('\n')
lines.forEach((l,i)=>sizes[Math.floor(i/1536)*512+i%512]+=+l.split(' ')[2])
assert(sizes.every(x=>x>1e6))
const events=fs.readFileSync(process.argv[2],'utf8').trim().split('\n').slice(1,-1).map(l=>{const {block,selected,row_contexts,verify_rows}=JSON.parse(l);return {block,selected,id:row_contexts[0][0],pos:row_contexts[0][3],v:verify_rows[0]}})
const samples=[]
for(let i=0;i<events.length-48;i+=48){
 const e=events[i], next=events[i+48]
 if(e.id!==next.id||e.id>4)continue
 const n=next.pos-e.pos
 assert(n>0&&n<=e.v)
 const layers=events.slice(i,i+48).map((a,b)=>{
  assert(a.block===b && a.v===e.v)
  return a.selected.slice(0,11*a.v).filter(x=>x<512).map(x=>512*b+x)
 })
 samples.push({id:e.id,layers,n,v:e.v})
}
assert.deepEqual([1,2,3,4].map(id=>samples.filter(s=>s.id===id).reduce((n,s)=>n+s.n,0)),[379,382,381,382],"accepted token count")
const seqs=[1,2,3,4].map(id=>samples.filter(s=>s.id===id).flatMap(s=>s.layers.flatMap(a=>Array.from(new Set(a)))))
function tier(limit){
 const lru=new Map()
 let used=0
 const get=x=>{if(!lru.delete(x))return false;lru.set(x,0);return true}
 return {get,put(x){if(get(x))return;used+=sizes[x];lru.set(x,0);while(used>limit){let y=lru.keys().next().value;used-=sizes[y];lru.delete(y)}}}
}
for (const mb of [4096,6144,8192]){
 for(const mode of ['ordinary','static','moving','exclusive']){
 const pool=tier(4322*2**20),os=tier((mb+(mode==='exclusive'?4322:0))*2**20)
 const heat=new Float64Array(24576)
 const results=[]
 for(const [i,seq] of seqs.entries()){
 let admitted=new Set()
 function refresh(){
  const indices=Array.from(heat.keys()).sort((a,b)=>heat[b]-heat[a])
  let sum=0;admitted=new Set()
  for(let x of indices){sum+=sizes[x];if(sum>4000*2**20||heat[x]===0)break;admitted.add(x)}
 }
 refresh()
 let read=0,copy=0,ops=0
 for(let x of seq){
  heat[x]++
  if(mode==='moving'&&++ops%16000===0){refresh();for(let k=0;k<heat.length;k++)heat[k]*=.8}
  if(pool.get(x))continue
  copy+=sizes[x]
  if(!os.get(x))read+=sizes[x]
  if(mode==='ordinary'){pool.put(x);os.put(x)}
  if(mode==='static'||mode==='moving'){
   if(admitted.has(x))pool.put(x);else os.put(x)
  }
  if(mode==='exclusive'){
   // Intentional unattainable control: ideal full capacity by replacement below.
   os.put(x)
  }
 }
 results.push([read,copy].map(v=>Math.round(v/1e6/samples.filter(s=>s.id===i+1).reduce((n,s)=>n+s.n,0))).join('/'))
 }
 console.log(mb,mode,results.join(' '))
 }
}
