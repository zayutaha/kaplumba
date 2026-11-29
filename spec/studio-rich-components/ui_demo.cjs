// The model (real Inkling) answering prompts through the demo gateway, with screenshots of what renders.
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path");
const BASE=process.env.BASE||"http://127.0.0.1:18824", OUT=path.resolve(__dirname,"evidence/demo"+(process.env.TAG||"")); fs.mkdirSync(OUT,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const PROMPTS=(process.env.PROMPTS?JSON.parse(process.env.PROMPTS):[
 ["compare","Compare Python, Rust and Go for building a command-line tool: speed, learning curve, ecosystem."],
 ["steps","Walk me through deploying a Flask app to a Linux server, step by step."],
 ["chart","Our monthly sales in thousands were Jan 12, Feb 18, Mar 9, Apr 22, May 17, Jun 26. Show them."],
 ["flow","Show me a flowchart of how a login request is handled: check credentials, 2FA if enabled, then create a session or show an error."],
 ["stats","Give me the key numbers of the Apollo 11 mission at a glance."]]);
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1280,height:1000})).build();
  const js=(f,...a)=>d.executeScript(f,...a), log=(...a)=>console.log(...a);
  const shot=async n=>fs.writeFileSync(path.join(OUT,n+".png"),await d.takeScreenshot(),"base64");
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return 1;await sleep(300);}return 0;};
  await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
  await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),30000); await sleep(2500);
  // allow tools without approval prompts where the page asks
  for(const [name,text] of PROMPTS){
    await js("document.querySelector('#newChat2,#newChat')?.click()"); await sleep(600);
    await d.findElement(By.css("#input")).sendKeys(text); await sleep(300);
    const t=Date.now(); await js("document.querySelector('#send').click()"); await sleep(1500);
    const ok=await waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),+(process.env.TIMEOUT||240000));
    await sleep(1200);
    const info=await js("const m=[...document.querySelectorAll('.msg.asst')].pop();return {tools:[...m.querySelectorAll('.tool,.toolrow,[data-tool]')].map(n=>n.innerText.replace(/\\s+/g,' ').slice(0,90)),widget:[...m.querySelectorAll('[class*=wg],[class*=widget],[class*=rc-]')].map(n=>n.className.toString().slice(0,60)).slice(0,6),text:m.innerText.replace(/\\s+/g,' ').slice(0,260)}");
    log(`[${name}] ${ok?"done":"TIMEOUT"} in ${((Date.now()-t)/1000).toFixed(0)}s`,JSON.stringify(info)); 
    await js("const v=document.querySelector('#viewport')||document.scrollingElement;v.scrollTop=v.scrollHeight"); await sleep(500); await shot(name);
  }
  await d.quit();
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(1)});
