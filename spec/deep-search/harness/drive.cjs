#!/usr/bin/env node
// One question per isolated Studio context. Usage: node drive.cjs VARIANT ID [QUESTION]
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PW || `${process.env.HOME}/.npm/_npx/e41f203b7505f1fb/node_modules/playwright-core`);
const ROOT = path.resolve(__dirname, '..');
const VARIANT = process.argv[2], ID = process.argv[3];
const QUESTION = process.argv[4];
if (!['nosearch','wide','deep'].includes(VARIANT) || !ID || !QUESTION) throw new Error('usage: drive.cjs nosearch|wide|deep id question');
const URL = process.env.STUDIO || 'http://127.0.0.1:18841/';
const OUT = path.join(ROOT, 'harness', 'runs', VARIANT, `${ID}.json`);
const t0 = Date.now();
let browser;
(async () => {
  browser = await chromium.launch({headless:true, executablePath:process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
  const context = await browser.newContext();
  await context.addInitScript((variant) => {
    const settings = { effort:'high', search:variant==='wide', wideSearch:variant==='wide', deepSearch:variant==='deep', tools:false, quickAnswer:false, vals:{} };
    localStorage.setItem('studio.settings', JSON.stringify(settings));
    window.__researchLog = [];
    const original = window.fetch;
    window.fetch = async (...args) => {
        const req = args[0], init = {...(args[1] || {})};
      const url = typeof req === 'string' ? req : req.url;
      const body = init.body || (req instanceof Request ? await req.clone().text() : null);
      let parsed = body ? (()=>{try{return JSON.parse(body)}catch{return body}})() : null;
      if (variant === 'nosearch' && /chat\/completions/.test(url) && parsed && typeof parsed === 'object') {
        delete parsed.tools;
        init.body = JSON.stringify(parsed);
      }
      const row = {url, started:Date.now(), request:parsed};
      const response = await original(...args);
      if (/chat\/completions/.test(url)) {
        const clone = response.clone();
        clone.text().then(text => { row.finished=Date.now(); row.status=response.status; row.response=text; window.__researchLog.push(row); }).catch(e=>{row.error=String(e);window.__researchLog.push(row)});
      } else { row.finished=Date.now(); row.status=response.status; window.__researchLog.push(row); }
      return response;
    };
  }, VARIANT);
  const page = await context.newPage();
  const errors=[]; page.on('pageerror',e=>errors.push(e.message));
  await page.goto(URL);
  await page.waitForFunction(()=>typeof ready!=='undefined'&&ready&&model, null, {timeout:15*60*1000});
  // Test gateway deliberately returns 404 for KV lease routes; do not await a lease.
  const plan = {text:null, source:null, appeared_at:null, started_at:null};
  const setEffort = async () => {
    await page.evaluate(()=>{ if (typeof S==='object') { S.effort='high'; if(typeof saveS==='function')saveS(); } });
  };
  await setEffort();
  if (VARIANT==='wide') {
    await page.evaluate(()=>{ S.search=true; S.wideSearch=true; if(typeof saveS==='function')saveS(); if(typeof syncPills==='function')syncPills(); });
  }
  if (VARIANT==='nosearch') {
    await page.evaluate(()=>{
      TOOLS = [];
      // The model may emit an unsupported tool call even when the request has
      // no schemas. Keep that malformed response local; never forward a tool.
      toolOff = () => 'No tools were offered in this nosearch run.';
    });
  }
  await page.evaluate(q=>{input.value=q;input.dispatchEvent(new Event('input',{bubbles:true}));},QUESTION);
  await page.evaluate(()=>send());
  if (VARIANT==='deep') {
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('button')).some(b=>b.textContent.trim()==='Start research'),null,{timeout:15*60*1000});
    plan.appeared_at=Date.now();
    plan.text=await page.locator('.plan-approval').evaluate(el=>el.parentElement.innerText).catch(()=>null);
    const reqs=await page.evaluate(()=>window.__researchLog.slice());
    const planReq=reqs.filter(r=>r.request?.messages).at(-1);
    plan.source=/Research plan for:/.test(plan.text||'')?'canned-fallback':'model';
    plan.started_at=Date.now();
    await page.getByRole('button',{name:'Start research'}).click();
  }
  const maxMs=15*60*1000;
  await page.waitForFunction(()=>!busy&&!sending,null,{timeout:maxMs});
  await page.waitForTimeout(1200);
  const result=await page.evaluate(()=>{
    const messages=typeof chat!=='undefined' ? (chat?.msgs||[]) : [];
    const transcript=messages.map(m=>({role:m.role,content:m.content,parts:m.parts,tool_calls:m.tool_calls,_studioPlan:m._studioPlan,_studioDeepPlan:m._studioDeepPlan,_studioDeepPlanText:m._studioDeepPlanText}));
    const answerNode=[...document.querySelectorAll('.msg.asst')].at(-1);
    const answer=answerNode?.innerText||document.querySelector('#thread')?.innerText||'';
    const citation_urls=answerNode?[...answerNode.querySelectorAll('a[href]')].map(a=>a.href):[];
    return {transcript,answer,citation_urls,visible:document.querySelector('#thread')?.innerText||'',logs:window.__researchLog||[],budgetExits:(window.__researchLog||[]).filter(r=>/budget|answer now|limit reached/i.test(r.response||'')).map(r=>r.response.slice(-1000))};
  });
  if (VARIANT==='nosearch') {
    const sentBodies=result.logs.filter(r=>/chat\/completions/.test(r.url)).map(r=>r.request);
    const hasTools=sentBodies.some(body=>body && Object.prototype.hasOwnProperty.call(body,'tools'));
    const toolEndpoint=result.logs.some(r=>/\/studio\/tool(?:\/|\?|$)/.test(r.url));
    if (hasTools || toolEndpoint) throw new Error(`nosearch invariant failed: tools_field=${hasTools} studio_tool_call=${toolEndpoint}`);
  }
  const calls=result.logs.flatMap(r=>{
    const acc=new Map();
    for(const m of (r.response||'').matchAll(/data:\s*(\{.*\})/g)) { try {
      const deltas=JSON.parse(m[1]).choices?.[0]?.delta?.tool_calls||[];
      for(const d of deltas) { const k=d.index??0, x=acc.get(k)||{name:'',args:''}; if(d.function?.name)x.name+=d.function.name; if(d.function?.arguments)x.args+=d.function.arguments; acc.set(k,x); }
    } catch {} }
    return [...acc.values()].filter(x=>x.name).map(x=>({...x,result_bytes:0}));
  });
  for(const message of result.transcript) for(const part of message.parts||[]) if(part.type==='tool') {
    const c=calls.find(x=>x.name===part.name&&x.result_bytes===0); if(c)c.result_bytes=Buffer.byteLength(String(part.result||''));
  }
  const elapsed=(Date.now()-t0)/1000;
  const usage=result.logs.map(r=>{let last=null;for(const m of (r.response||'').matchAll(/data:\s*(\{.*\})/g)){try{const u=JSON.parse(m[1]).usage;if(u)last=u}catch{}}return last});
  const output={id:ID,variant:VARIANT,nosearch_verified:VARIANT==='nosearch',question:QUESTION,started_at:new Date(t0).toISOString(),ended_at:new Date().toISOString(),elapsed_seconds:elapsed,research_elapsed_seconds:plan.started_at?(Date.now()-plan.started_at)/1000:null,plan,plan_failure:VARIANT==='deep'&&plan.source==='canned-fallback',messages:result.transcript,tool_calls:calls,request_logs:result.logs.map(r=>({...r,response_bytes:(r.response||'').length,response:r.response})),answer:result.answer,citation_urls:result.citation_urls,budget_exits:result.budgetExits,errors,usage};
  fs.mkdirSync(path.dirname(OUT),{recursive:true}); fs.writeFileSync(OUT,JSON.stringify(output,null,2));
  console.log(JSON.stringify({id:ID,variant:VARIANT,elapsed_seconds:elapsed,tool_calls:calls.length,plan_source:plan.source,output:OUT}));
  await Promise.race([browser.close().catch(()=>{}),new Promise(resolve=>setTimeout(resolve,5000))]);
  process.exit(0);
})().catch(async e=>{console.error(e);if(browser)await Promise.race([browser.close().catch(()=>{}),new Promise(resolve=>setTimeout(resolve,3000))]);process.exit(1)});
