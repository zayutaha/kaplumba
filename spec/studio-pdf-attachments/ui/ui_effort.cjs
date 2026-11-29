// Thinking-effort slider end to end (real stack): label, saved value, request body level, background re-read, TTFT of the next message.
const {Builder,By,Key}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path");
const OUT=path.resolve(__dirname,"../evidence/effort"); fs.mkdirSync(OUT,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1280,height:900})).build();
  const js=(f,...a)=>d.executeScript(f,...a), log=(...a)=>console.log(...a), shot=async n=>fs.writeFileSync(path.join(OUT,n+".png"),await d.takeScreenshot(),"base64");
  const waitFor=async(fn,ms)=>{const t=Date.now();while(Date.now()-t<ms){if(await fn())return 1;await sleep(200);}return 0;};
  await d.get("http://127.0.0.1:18821/"); await js("localStorage.clear()"); await d.get("http://127.0.0.1:18821/");
  await js(`window.__b=[];window.fetch=new Proxy(window.fetch,{apply(t,th,a){try{const u=String(a[0]),o=a[1];if(u.includes('chat/completions')&&o&&o.body){const j=JSON.parse(o.body);window.__b.push({effort:j.reasoning_effort,think:j.chat_template_kwargs&&j.chat_template_kwargs.enable_thinking,mt:j.max_tokens,n:j.messages.length,t:Date.now()})}}catch(e){}return Reflect.apply(t,th,a)}})`);
  await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"),20000); await sleep(3000);
  const done=()=>waitFor(()=>js("return !document.body.querySelector('.msg.asst.busy')&&!!document.querySelector('#send svg')"),180000);
  const ttft=()=>js("const m=[...document.querySelectorAll('.msg.asst')].pop();return (m.querySelector('.bar')?.innerText.match(/TTFT ([\\d.]+)s/)||[])[1]");
  const pill=()=>js("return document.querySelector('#effortPillName').textContent");
  const ask=async t=>{await js("window.__b.length=0");await d.findElement(By.css("#input")).sendKeys(t);await js("document.querySelector('#send').click()");await sleep(800);await done();await sleep(300);return {ttft:await ttft(),bodies:await js("return window.__b")};};
  log("initial pill:",await pill(),JSON.stringify(await js("const e=document.querySelector('#effortPill');return {hidden:e.hidden,disp:getComputedStyle(e).display,conn:document.querySelector('#connInfo').textContent.replace(/\\n/g,' | '),w:innerWidth}")));
  let r=await ask("Name one colour."); log("turn 1 (default):",JSON.stringify(r));
  const setVia=async(keys,label)=>{ await js("document.querySelector('#effortPill').scrollIntoView({block:'center'})"); await d.findElement(By.css("#effortPill")).click(); await sleep(500);
    const sl=await d.findElement(By.css("#epSl")); await sl.sendKeys(...keys); await sleep(500);
    log(label,"-> popup says:",await js("return document.querySelector('#epName').textContent"),"| pill:",await pill(),"| saved:",await js("return JSON.stringify(JSON.parse(localStorage.getItem(Object.keys(localStorage).find(k=>/settings|S$|studio/i.test(k)&&localStorage.getItem(k).includes('effort'))||'x')||'{}').effort)"));
    await shot(label.replace(/\W+/g,"_")); await d.findElement(By.css("#thread")).click(); await sleep(300); };
  await js("window.__b.length=0");
  await setVia([Key.ARROW_LEFT,Key.ARROW_LEFT],"set Low");
  await sleep(4000); log("requests fired by the slider change (background re-read):",JSON.stringify(await js("return window.__b")));
  r=await ask("Name another colour."); log("turn 2 after Low:",JSON.stringify(r));
  await setVia([Key.ARROW_RIGHT,Key.ARROW_RIGHT,Key.ARROW_RIGHT],"set Max"); await sleep(4000);
  r=await ask("Name a third colour."); log("turn 3 after Max:",JSON.stringify(r));
  await d.quit();
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(1)});
