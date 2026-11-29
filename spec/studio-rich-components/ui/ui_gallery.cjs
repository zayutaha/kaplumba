// Screenshots of the standalone gallery page, one PNG per group, in light, dark and 390px wide (iframe).
// Run: NODE_PATH=<selenium> node ui_gallery.cjs <gallery.html> <outdir> [prefix]
const {Builder,By}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path");
const [,, GAL, OUT, PREFIX="gallery"]=process.argv; fs.mkdirSync(OUT,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1000,height:900})).setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js=(f,...a)=>d.executeScript(f,...a);
  const url="file://"+path.resolve(GAL);
  const host=path.resolve(OUT,"_phone.html");
  fs.writeFileSync(host,`<!doctype html><body style="margin:0;background:#777"><iframe id=ph src="${url}" style="width:390px;height:900px;border:0;display:block"></iframe></body>`);
  const names=["info","processes","structure","charts"];
  let errs=[];
  for(const [mode,theme] of [["desktop","light"],["desktop","dark"],["phone","light"],["phone","dark"]]){
    await d.switchTo().defaultContent();
    await d.get(mode==="phone"?"file://"+host:url);
    if(mode==="phone")await d.switchTo().frame(await d.findElement(By.css("#ph")));
    for(let i=0;i<150&&!(await js("return document.body.dataset.ready==='1'"));i++)await sleep(200);
    await js(`document.documentElement.className='${theme}'`); await sleep(1500);
    const bad=await js(`const o=[];for(const r of document.querySelectorAll('.rc')){if(r.scrollWidth>r.clientWidth+1&&!r.querySelector('.rc-table-wrap,.rc-scroll'))o.push(r.className+' '+r.scrollWidth+'>'+r.clientWidth);}
      if(document.documentElement.scrollWidth>innerWidth+1)o.push('page scrolls horizontally '+document.documentElement.scrollWidth+'>'+innerWidth);return o;`);
    if(bad.length)errs.push(mode+"/"+theme+": "+JSON.stringify(bad));
    const groups=await d.findElements(By.css("section.grp"));
    const tag=mode==="phone"?(theme==="light"?"mobile":"mobile-dark"):theme;
    for(let i=0;i<groups.length;i++){
      fs.writeFileSync(path.join(OUT,`${PREFIX}-${tag}-${i+1}-${names[i]}.png`),await groups[i].takeScreenshot(),"base64");
    }
    console.log(mode,theme,"done");
  }
  await d.quit(); console.log(errs.length?"OVERFLOW: "+errs.join("\n"):"no overflow outside scroll containers");
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(1)});
