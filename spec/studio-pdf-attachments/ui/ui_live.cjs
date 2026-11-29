// Live Firefox run of Studio against the REAL Splash Inkling stack (gateway :18821, engine :9321). No stubs.
// Run: NODE_PATH=<selenium dir> node ui_live.cjs
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox");
const fs=require("fs"),path=require("path"),os=require("os");
const BASE="http://127.0.0.1:18821",ENG="http://127.0.0.1:9321",OUT=path.resolve(__dirname,"../evidence/"+(process.env.OUT||"live")),DL=path.join(os.homedir(),"Downloads");
fs.mkdirSync(OUT,{recursive:true});
const SMALL=path.join(DL,process.env.PDF_NAME||"Electric Charges and Fields Viva Questions.pdf"), BIG=path.resolve(__dirname,"../../../class-12-physics-ray-optics-and-optical-instruments-pyq.pdf"), IMG=path.resolve(__dirname,"../evidence/ui/2-ready.png");
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const stat=async()=>{const s=await (await fetch(ENG+"/status")).json();return {kv:s.cache?.kv_hit_tokens,reused:s.cache?.reused_tokens,enc:s.images?.encodes,embReuse:s.images?.embedding_reuses,pfTok:s.metrics?.prefill_input_tokens}};
const diff=(a,b)=>Object.fromEntries(Object.keys(a).map(k=>[k,(b[k]??0)-(a[k]??0)]));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1200,height:900})).setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js=(f,...a)=>d.executeScript(f,...a), shot=async n=>fs.writeFileSync(path.join(OUT,n+".png"),await d.takeScreenshot(),"base64");
  const attach=async f=>{await js("const i=document.querySelector('#file');i.hidden=false;i.style.display='block'");await d.findElement(By.css("#file")).sendKeys(f);};
  const cards=()=>js("return [...document.querySelectorAll('#files > *')].map(n=>n.innerText.replace(/\\s+/g,' ').trim())");
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return Date.now()-t;await sleep(200);}return -1;};
  const sendDisabled=()=>js("return document.querySelector('#send').disabled");
  const log=(...a)=>console.log(...a);
  try{
    await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
    await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000);
    log("model:",await js("return document.querySelector('#modelName').textContent"));
    // PDF
    await attach(SMALL); await sleep(250); log("PDF right after attach:",JSON.stringify(await cards()),"sendDisabled",await sendDisabled()); await shot("1-pdf-preparing");
    const tA=Date.now(); let ms=await waitFor(async()=>/Ready/.test((await cards())[0]||""),600000); log("PDF fully processed (Ready) after ms:",ms,"sendDisabled",await sendDisabled()); const sAfter=await stat(); log("engine after attach:",JSON.stringify(sAfter)); await sleep(1200); await shot("2-pdf-ready");
    // too many pages
    if(!process.env.SKIP_BIG){ await attach(BIG); ms=await waitFor(async()=>(await cards()).some(c=>/1.64 pages/.test(c)),60000); log("604-page PDF error after ms:",ms,JSON.stringify(await cards()),"sendDisabled",await sendDisabled()); await shot("3-pdf-too-long");
    await js("document.querySelectorAll('#files .pdf-card')[1].querySelector('button[data-act=remove]').click()"); await waitFor(async()=>(await cards()).length===1&&/Ready/.test((await cards())[0]),600000);}
    // image
    if(process.env.NOIMG){log("(PDF-only run)");}else{const t0=Date.now(); await attach(IMG); await sleep(200); log("image sendDisabled right after attach:",await sendDisabled()); const s0=await stat();
    ms=await waitFor(async()=>!(await sendDisabled())&&(await cards()).length===2&&!/Processing/.test((await cards()).join()),600000); const s1=await stat(); log("image prefill done after ms:",ms,"engine delta",JSON.stringify(diff(s0,s1))); await shot("4-image-ready");}
    // send #1
    const ask=async(text,name)=>{const a=await stat();const t=Date.now();await d.findElement(By.css("#input")).sendKeys(text);await js("document.querySelector('#send').click()");
      await sleep(1500);const done=await waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),300000);const b=await stat();
      const info=await js("const m=[...document.querySelectorAll('.msg.asst')].pop();return {text:m.innerText.slice(0,300),bar:m.querySelector('.bar')?.innerText||''}");
      log(`--- ${name}: total ms`,Date.now()-t,"| engine delta",JSON.stringify(diff(a,b)));log("    page stats line:",info.bar.replace(/\s+/g," "));log("    answer:",info.text.replace(/\s+/g," ").slice(0,200));await shot(name);};
    
    await ask(process.env.NOIMG?"Summarize the PDF in one sentence.":"Summarize the PDF in one sentence and say what the image shows.","5-first-answer");
    await ask("What is the first topic listed in the PDF?","6-followup");
  }catch(e){log("ERROR",e.stack||e);try{await shot("error")}catch{}}
  await d.quit();
})();
