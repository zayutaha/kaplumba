const a=require('node:assert/strict'),fs=require('node:fs')
const html=fs.readFileSync(process.argv[2],'utf8')
a.equal(html.includes('deepSearchPill'),false,'Deep Search button remains')
const fn=name=>html.match(new RegExp('function '+name+'\\([\\s\\S]*?\\n}'))[0]
const decide=Function('S','quickAnswerEnabled',fn('parseArgs')+fn('hasSearchUrl')+fn('searchDecision')+';return searchDecision')
const deep={name:'find_urls',args:'{"mode":"deep"}'}, skill={name:'read_skill',args:'{"id":"deep-research"}'}, plain={name:'find_urls',args:'{}'}
for(const search of [true,false])for(const quick of [true,false]){
 const check=decide({search},()=>quick)
 for(const batch of [[plain,deep],[skill],[deep]])a.equal(check(batch),search&&!quick)
 for(const batch of [[],[plain],[{...deep,args:'{'}, {...deep,args:'{"url":"a","mode":"deep"}'}]])a.equal(check(batch),false)
}
const done=Function(fn('deepBudgetDone')+';return deepBudgetDone')()
for(const [find_urls,read_page,t,expected] of [[39,59,1,false],[40,1,1,true],[0,60,1,true],[0,0,2,true]])a.equal(done({calls:{find_urls,read_page},deadline:2},t),expected)
