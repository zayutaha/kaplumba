// TTFT scenarios against the REAL Splash Inkling stack (spec/studio-pdf-attachments T9). One browser, one chat.
// Run: NODE_PATH=<selenium dir> node ui_scen.cjs   (env PDF, PDF2, OUT)
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox");
const fs=require("fs"),path=require("path"),os=require("os");
const BASE="http://127.0.0.1:18821",ENG="http://127.0.0.1:9321",DL=path.join(os.homedir(),"Downloads");
const OUT=path.resolve(__dirname,"../evidence/"+(process.env.OUT||"scen")); fs.mkdirSync(OUT,{recursive:true});
const PDF=path.join(DL,process.env.PDF||"Mathematics 2/65-3-1 R.pdf"), PDF2=path.join(DL,process.env.PDF2||"Electric Charges and Fields Viva Questions.pdf");
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const stat=async()=>{const s=await (await fetch(ENG+"/status")).json();return {reused:s.cache?.reused_tokens,pfTok:s.metrics?.prefill_input_tokens}};
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1280,height:900})).build();
  const js=(f,...a)=>d.executeScript(f,...a), log=(...a)=>console.log(...a);
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return Date.now()-t;await sleep(200);}return -1;};
  const cards=()=>js("return [...document.querySelectorAll('#files > *')].map(n=>n.innerText.replace(/\\s+/g,' ').trim())");
  const attach=async f=>{await js("const i=document.querySelector('#file');i.hidden=false;i.style.display='block'");await d.findElement(By.css("#file")).sendKeys(f);};
  const ready=async name=>{const t=Date.now();const ms=await waitFor(async()=>{const c=await cards();return c.length&&c.every(x=>/Ready/.test(x))&&!(await js("return document.querySelector('#send').disabled"))},900000);log(`[${name}] attach->ready ms`,ms);};
  const ask=async(text,name)=>{const a=await stat();const t=Date.now();await d.findElement(By.css("#input")).sendKeys(text);await js("document.querySelector('#send').click()");
    await sleep(800);await waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),400000);const b=await stat();
    const bar=await js("const m=[...document.querySelectorAll('.msg.asst')].pop();return m.querySelector('.bar')?.innerText||''");
    const ttft=(bar.match(/TTFT ([\d.]+)s/)||[])[1];
    log(`[${name}] TTFT ${ttft}s | total ${Date.now()-t} ms | reused ${b.reused-a.reused} | prefilled ${b.pfTok-a.pfTok}`);return +ttft;};
  const results={};
  try{
    await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
    await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000);
    results.text1=await ask("Say hi in five words.","S1 text turn 1");
    results.text2=await ask("Now say bye in five words.","S1 text turn 2");
    await attach(PDF); await ready("S2 PDF mid-chat");
    results.q1=await ask("Summarize this PDF in two sentences.","S2 first question");
    results.q2=await ask("What is the first question in it?","S2 follow-up 1");
    results.q3=await ask("And the second question?","S2 follow-up 2");
    results.q4=await ask("Which section is question 10 in?","S2 follow-up 3");
    // effort slider
    const set=async i=>{await js("const s=document.querySelector('#effortSl');s.value=arguments[0];s.dispatchEvent(new Event('change',{bubbles:true}))",i)};
    await set(1); await sleep(+(process.env.WARM_MS||30000));
    results.eff1=await ask("What is question 3 about?","S3 after effort change + background warm-up");
    results.eff2=await ask("And question 4?","S3 next follow-up (must be fast)");
    if(process.env.STOP_AFTER_EFFORT){log('RESULTS',JSON.stringify(results));await d.quit();return;}
    // reload + reopen
    await d.get(BASE+"/"); await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000);
    await js("document.querySelector('#recents .row')?.click()"); await sleep(3000);
    log("reopened chat messages:",await js("return document.querySelectorAll('.msg').length"));
    results.reopen=await ask("What is question 5 about?","S4 reload + reopen follow-up");
    results.reopen2=await ask("And question 6?","S4 next follow-up");
    // new chat, same PDF
    await js("document.querySelector('#newChat2,#newChat')?.click()"); await sleep(800);
    await attach(PDF); await ready("S5 new chat same PDF");
    results.same=await ask("Summarize the PDF in one sentence.","S5 first question");
    // second PDF in same chat
    await attach(PDF2); await ready("S6 second PDF");
    results.two=await ask("Summarize both PDFs briefly.","S6 first question with two PDFs");
    results.two2=await ask("Which one is longer?","S6 follow-up");
  }catch(e){log("ERROR",e.stack||e);}
  log("RESULTS",JSON.stringify(results)); await d.quit();
})();
