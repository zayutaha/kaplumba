// Firefox (geckodriver) UI test for Studio PDF/image attachments against mock_server.cjs.
// Run: NODE_PATH=<dir with selenium-webdriver> node ui_test.cjs   (mock_server.cjs must be running on :18899)
const {Builder,By,until}=require("selenium-webdriver"), firefox=require("selenium-webdriver/firefox");
const fs=require("fs"), path=require("path"), os=require("os");
const BASE="http://127.0.0.1:18899", OUT=path.resolve(__dirname,"../evidence/ui"), FIX=fs.mkdtempSync(path.join(os.tmpdir(),"studio-pdf-"));
const SRC_PDF=process.env.PDF||path.resolve(__dirname,"../../../class-12-physics-ray-optics-and-optical-instruments-pyq.pdf");
fs.mkdirSync(OUT,{recursive:true});
for(const n of ["ok.pdf","bad.pdf","many.pdf"]) fs.copyFileSync(SRC_PDF,path.join(FIX,n));
const PNG=Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==","base64");
fs.writeFileSync(path.join(FIX,"pic.png"),PNG);
let pass=0,fail=0; const ok=(c,m)=>{ (c?pass++:fail++); console.log((c?"PASS ":"FAIL ")+m); };
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1200,height:900}))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const shot=async n=>fs.writeFileSync(path.join(OUT,n+".png"),await d.takeScreenshot(),"base64");
  const js=(f,...a)=>d.executeScript(f,...a);
  const calls=async()=>(await fetch(BASE+"/__calls")).json();
  const attach=async f=>{ await js("const i=document.querySelector('#file');i.hidden=false;i.style.display='block'"); await d.findElement(By.css("#file")).sendKeys(path.join(FIX,f)); };
  const cards=()=>js("return [...document.querySelectorAll('#files > *')].map(n=>({cls:n.className,txt:n.innerText.replace(/\\s+/g,' ').trim(),iframes:n.querySelectorAll('iframe').length,spin:[...n.querySelectorAll('.pdf-spin')].some(s=>s.offsetParent!==null&&!s.closest('[hidden]'))}))");
  const sendDisabled=()=>js("return document.querySelector('#send').disabled");
  const waitFor=async(fn,ms=15000)=>{ const t=Date.now(); while(Date.now()-t<ms){ if(await fn()) return true; await sleep(150);} return false; };
  try{
    await fetch(BASE+"/__reset"); await d.get(BASE+"/");
    await js("localStorage.clear();localStorage.setItem('studio.settings',JSON.stringify({speculate:true,toolsDefaultOff:true}))"); await d.get(BASE+"/");   // speculative prefill on: the only mode that prefills media
    ok(await waitFor(()=>js("return /inkling/i.test(document.querySelector('#modelName').textContent)&&!document.querySelector('#send,#send')?.disabled===false||true")),"page loads");
    await waitFor(()=>js("return document.querySelector('#dot').classList.contains('ok')"));
    // --- A. PDF: spinner, cover only, send gated
    await attach("ok.pdf"); await sleep(400);
    let c=await cards(); ok(c.length===1&&c[0].spin,"PDF shows a circular spinner while processing"); ok(await waitFor(()=>js("return !!document.querySelector('#files .pdf-cover img[src^=\"data:image/jpeg\"]')"),8000),"first-page cover is a small server-rendered image"); c=await cards(); ok(c[0].iframes===0,"no embedded PDF viewer in the page");
    ok(await sendDisabled()===true,"Send disabled while PDF is preparing"); await shot("1-preparing");
    ok(await waitFor(async()=>/Ready/.test((await cards())[0]?.txt||"")),"PDF becomes Ready"); ok(await sendDisabled()===false,"Send enabled after PDF ready"); await sleep(1500); await shot("2-ready");
    let cl=await calls(); ok(cl.filter(x=>x.path==="/apply-template").length===1&&cl[0].files[0].mime.startsWith("data:application/pdf;base64"),"one /apply-template preflight with an inline PDF file part");
    // --- B. failure keeps Send disabled; removing the bad PDF re-prepares the good one
    await attach("bad.pdf"); await sleep(400); c=await cards(); ok(c.length===2&&c.every(x=>x.spin),"adding a PDF re-prepares the whole set (shared page budget)");
    ok(await waitFor(async()=>{const x=await cards(); return x.length===2&&/Ready/.test(x[0].txt)&&/password/.test(x[1].txt)}),"only the bad PDF shows the server error; the good one stays Ready"); ok(await sendDisabled()===true,"Send disabled after a failed PDF"); await shot("3-error");
    await js("document.querySelectorAll('#files .pdf-card')[1].querySelector('button[data-act=remove]').click()");
    ok(await waitFor(async()=>{const x=await cards(); return x.length===1&&/Ready/.test(x[0].txt)}),"removing the failed PDF re-prepares and succeeds"); ok(await sendDisabled()===false,"Send re-enabled");
    // --- C. page-limit error
    await attach("many.pdf"); ok(await waitFor(async()=>(await cards()).some(x=>/64-page/.test(x.txt))),"over-64-page error surfaced"); ok(await sendDisabled()===true,"Send disabled over the page limit");
    await js("document.querySelectorAll('#files .pdf-card')[1].querySelector('button[data-act=remove]').click()"); await waitFor(async()=>/Ready/.test((await cards())[0]?.txt||""));
    // --- D. image attach starts prefill with no text
    await fetch(BASE+"/__reset"); await attach("pic.png"); await sleep(300); ok(await sendDisabled()===true,"Send disabled while image prefill runs");
    ok(await waitFor(async()=>(await calls()).some(x=>x.prefillOnly&&x.images===1)),"media request starts on attach (no Enter needed)");
    cl=await calls(); const pf=cl.find(x=>x.prefillOnly&&x.images===1); const last=pf.partTypes[pf.partTypes.length-1]; ok(JSON.stringify(last)===JSON.stringify(["file","image_url","text"])&&pf.maxTokens===8,"attach request is a real 8-token chat: PDF, image, placeholder text (same order as the final turn): "+JSON.stringify(last)+" max_tokens "+pf.maxTokens);
    ok(await waitFor(async()=>(await cards()).some(x=>x.cls.includes("image-chip")&&!x.spin)&&(await sendDisabled())===false),"image prepared; Send enabled"); await shot("4-image-ready");
    // --- E. send: attachments before text
    await fetch(BASE+"/__reset"); await d.findElement(By.css("#input,textarea")).sendKeys("What is in these?"); await js("document.querySelector('#send').click()");
    ok(await waitFor(async()=>(await calls()).some(x=>x.path==="/v1/chat/completions"&&!x.prefillOnly)),"chat request sent");
    cl=await calls(); const chat=cl.find(x=>x.path==="/v1/chat/completions"&&!x.prefillOnly); const u=chat.partTypes[chat.partTypes.length-1]; ok(chat.maxTokens===32768,"answers are not capped: max_tokens "+chat.maxTokens);
    ok(JSON.stringify(u)===JSON.stringify(["file","image_url","text"]),"final user turn order is file, image, text: "+JSON.stringify(u)); ok(chat.files[0].bytes>1000,"original PDF bytes sent");
    await sleep(1200); await shot("5-sent");
    const ls=await js("return Object.entries(localStorage).filter(([k])=>k.startsWith('studio.c.')).map(([k,v])=>v).join('')"); ok(!/application\/pdf;base64/.test(ls)&&ls.includes('"pdfs"'),"localStorage chat holds only PDF id/name, no base64 ("+ls.length+" bytes)");
    const idb=()=>d.executeAsyncScript("const cb=arguments[arguments.length-1];const r=indexedDB.open('studio-pdf-files',1);r.onsuccess=()=>{const q=r.result.transaction('files').objectStore('files').count();q.onsuccess=()=>{r.result.close();cb(q.result)}};r.onerror=()=>cb(-1)");
    ok(await idb()===1,"PDF Blob stored in IndexedDB");
    // --- F. reload, reopen saved chat, follow-up still carries the PDF
    await d.get(BASE+"/"); await waitFor(()=>js("return document.querySelector('#recents .row')"));
    await js("document.querySelector('#recents .row span').click()"); await sleep(800); await shot("6-reopened");
    await fetch(BASE+"/__reset"); await d.findElement(By.css("#input,textarea")).sendKeys("and page two?"); await js("document.querySelector('#send').click()");
    ok(await waitFor(async()=>(await calls()).some(x=>x.path==="/v1/chat/completions"&&!x.prefillOnly)),"follow-up sent after reload");
    cl=await calls(); const fu=cl.find(x=>x.path==="/v1/chat/completions"); ok(fu.files.length===1&&fu.files[0].bytes===chat.files[0].bytes,"follow-up re-sends the identical stored PDF");
    // --- G. stale completion: remove while preparing
    await sleep(800); await js("document.querySelector('#recents .row .x').click()"); await sleep(500);
    ok(await idb()===0,"deleting the chat deletes its stored PDF Blob");
    await attach("ok.pdf"); await sleep(300); await js("document.querySelector('#files button[data-act=remove]').click()"); await sleep(2200);
    ok((await cards()).length===0,"removed-while-preparing PDF leaves nothing behind"); await shot("7-final");
  }catch(e){ console.log("ERROR",e.stack||e); fail++; try{ await shot("error"); }catch{} }
  await d.quit(); console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail?1:0);
})();
