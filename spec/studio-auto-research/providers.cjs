const assert=require('node:assert/strict'), fs=require('node:fs')
const html=fs.readFileSync(process.argv[2],'utf8')
const fn=name=>html.match(new RegExp('function '+name+'\\([\\s\\S]*?\\n}'))[0]
async function run(){
 const S={perm:'auto'},busy={deep:false},calls=[]
 const post=Function('S','busy','gatewayTool','wikipediaSearch','toolOff','skillResult','__async','chat',
 ['searchQueries','wideFindUrls','postOriginal'].map(fn).join('\n')+';return postOriginal')(S,busy,
 async(name,args)=>{calls.push(args.mode);return {ok:true,output:'web',sources:[]}},
 async q=>{calls.push(q);throw Error('unavailable')},()=>null,()=>null,
 async(self,args,gen)=>{const it=gen();let r=it.next();while(!r.done){try{r=it.next(await r.value)}catch(e){r=it.throw(e)}}return r.value},{})
 const lookup=()=>post({name:'find_urls',args:'{"queries":["one","two"]}'},false,new AbortController().signal)
 await lookup()
 assert.deepEqual(calls.splice(0),['quick'])
 busy.deep=true
 const r=await lookup()
 assert.deepEqual(calls.splice(0),['deep','one','two'])
 assert(r.ok && r.output.includes('web') && r.output.includes('coverage reduced'))
 S.perm='ask'
 assert((await lookup()).needs_approval)
 assert.equal(calls.length,0)
}
run()
