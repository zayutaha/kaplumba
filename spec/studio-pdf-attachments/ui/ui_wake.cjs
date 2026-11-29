// After the engine released its weights (idle > 30 s): TTFT with and without the typing wake-up (real Inkling, Firefox).
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox");
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const ENG="http://127.0.0.1:9321",BASE="http://127.0.0.1:18821";
const wt=async()=>{const s=await (await fetch(ENG+"/status")).json();return s.weights?.released};
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1280,height:900})).build();
  const js=(f,...a)=>d.executeScript(f,...a), log=(...a)=>console.log(...a);
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return Date.now()-t;await sleep(200);}return -1;};
  const done=()=>waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),120000);
  const ttft=()=>js("const m=[...document.querySelectorAll('.msg.asst')].pop();return (m.querySelector('.bar')?.innerText.match(/TTFT ([\\d.]+)s/)||[])[1]");
  await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
  await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000);
  const ask=async(text,how)=>{ if(how==="typed"){await d.findElement(By.css("#input")).sendKeys(text);await sleep(3000);} else {await js("const i=document.querySelector('#input');i.value=arguments[0];",text);}
    const t=Date.now();await js("document.querySelector('#send').click()");await sleep(800);await done();return ttft();};
  log("warm-up turn TTFT",await ask("Say hi.","typed"));
  for(const how of ["silent","typed","silent","typed"]){
    await waitFor(wt,120000); log(`weights released: ${await wt()}`);
    await sleep(2000);
    log(`after release, ${how==="typed"?"typing then 3 s then Send":"Send with no typing (control)"}: TTFT`,await ask("Reply with one word "+how+Math.random().toString(36).slice(2,6),how)+"s");
  }
  await d.quit();
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(1)});
