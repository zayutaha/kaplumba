// One short live request through the test gateway (:18822) to the already-running engine: does the real model call render_component
// and does the page draw it? Does not start a model. Usage: PROMPT="..." OUT=name node ui_live_component.cjs
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path");
const BASE=process.env.BASE||"http://127.0.0.1:18822",OUT=path.resolve(__dirname,"../evidence/live-"+(process.env.OUT||"table"));
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1100,height:900})).setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js=(f,...a)=>d.executeScript(f,...a);
  try{
    await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
    for(let i=0;i<100&&!(await js("return document.querySelector('#dot')?.classList.contains('ok')"));i++)await sleep(200);
    if(!(await js("return document.querySelector('#toolsPill').classList.contains('on')")))await js("document.querySelector('#toolsPill').click()");
    await d.findElement(By.css("#input")).sendKeys(process.env.PROMPT||"Compare PostgreSQL, MySQL and SQLite for a side project across license, setup effort and best use. Use a component if it helps."); await sleep(200);
    await js("document.querySelector('#send').click()");
    const t0=Date.now();
    for(let i=0;i<900;i++){ await sleep(500); if(await js("return !document.querySelector('.msg.asst.busy')&&!!document.querySelector('.msg.asst')&&!!document.querySelector('#send svg')")) break; if(Date.now()-t0>420000)break; }
    await sleep(500);
    const r=await js("return {rc:document.querySelectorAll('.rc:not(.rc-skel)').length,skel:document.querySelectorAll('.rc-skel').length,tools:[...document.querySelectorAll('.msg.asst .tool')].map(n=>n.className+' | '+n.textContent.slice(0,120)),text:[...document.querySelectorAll('.msg.asst .md')].map(n=>n.innerText.slice(0,300))}");
    console.log(JSON.stringify(r,null,1));
    fs.writeFileSync(OUT+".png",await d.takeScreenshot(),"base64");
  }finally{await d.quit();}
})().catch(e=>{console.log("ERROR",e.message);process.exit(1)});
