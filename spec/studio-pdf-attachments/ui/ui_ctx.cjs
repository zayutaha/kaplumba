// Context ring: value before/after a reply, with a PDF attached, hover tooltip screenshot (real stack).
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path"),os=require("os");
const OUT=path.resolve(__dirname,"../evidence/ctx"); fs.mkdirSync(OUT,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1280,height:900})).build();
  const js=(f,...a)=>d.executeScript(f,...a), log=(...a)=>console.log(...a), shot=async n=>fs.writeFileSync(path.join(OUT,n+".png"),await d.takeScreenshot(),"base64");
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return 1;await sleep(200);}return 0;};
  const ring=()=>js("const r=document.querySelector('#ctxRing'),f=r.querySelector('.fg');return {tip:r.dataset.tip,offset:f.style.strokeDashoffset,dash:f.style.strokeDasharray,cls:r.className,box:JSON.stringify(r.getBoundingClientRect())}");
  const hover=async n=>{await d.actions().move({origin:d.findElement(By.css("#ctxRing"))}).perform();await sleep(900);await shot(n)};
  await d.get("http://127.0.0.1:18821/"); await js("localStorage.clear()"); await d.get("http://127.0.0.1:18821/");
  await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000);
  log("empty chat:",JSON.stringify(await ring())); await shot("1-empty"); await hover("2-hover-empty");
  await d.findElement(By.css("#input")).sendKeys("Explain what a context window is in two sentences. "+"filler ".repeat(40)); await sleep(300);
  log("with draft:",(await ring()).tip);
  await js("document.querySelector('#send').click()"); await sleep(1500);
  await waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),120000); await sleep(500);
  const r=await ring(); log("after reply:",r.tip,"| offset",r.offset,"of",r.dash,"|",r.cls); await shot("3-after-reply"); await hover("4-hover-after-reply");
  const pdf=path.join(os.homedir(),"Downloads","Mathematics 2","65-3-1 R.pdf");
  await js("const i=document.querySelector('#file');i.hidden=false;i.style.display='block'"); await d.findElement(By.css("#file")).sendKeys(pdf);
  await waitFor(async()=>/Ready/.test((await js("return [...document.querySelectorAll('#files > *')].map(n=>n.innerText).join(' ')"))),240000);
  const r2=await ring(); log("PDF attached:",r2.tip,"| offset",r2.offset,"|",r2.cls); await shot("5-pdf-attached"); await hover("6-hover-pdf");
  await d.quit();
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(1)});
