const {Builder,By} = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");
const {Readable,Transform} = require("node:stream");

const upstream = "http://127.0.0.1:18821";
const html = fs.readFileSync(process.env.STUDIO_ATTACHMENT_HTML || "spec/studio-rich-components/work/studio.html");
const live = process.env.STUDIO_ATTACHMENT_LIVE === "1";
const tmp = fs.mkdtempSync(path.join(os.tmpdir(),"studio-attachment-"));
const image = path.join(tmp,"sample.png"), pdf = path.join(tmp,"sample.pdf");
fs.writeFileSync(image, Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==","base64"));
const stream = "BT /F1 22 Tf 30 130 Td (Hello Studio) Tj ET";
const objects = [
  "<< /Type /Catalog /Pages 2 0 R >>",
  "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
  "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 220 180] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
  "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`
];
let source="%PDF-1.4\n", offsets=[];
for(const [i,object] of objects.entries()){
  offsets.push(source.length);
  source+=`${i+1} 0 obj\n${object}\nendobj\n`;
}
source+=`xref\n0 6\n0000000000 65535 f \n${offsets.map(x=>String(x).padStart(10,"0")+" 00000 n \n").join("")}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${source.length}\n%%EOF\n`;
fs.writeFileSync(pdf,source);
const calls=[], pending=new Set();
const server=http.createServer(async(req,res)=>{
  try{
    if(req.url==="/"){ res.setHeader("content-type","text/html");res.end(html);return; }
    const chunks=[];for await(const chunk of req)chunks.push(chunk);
    const raw=Buffer.concat(chunks);
    let observation;
    if(req.method==="POST"&&["/apply-template","/v1/chat/completions"].includes(req.url)){
      const body=JSON.parse(raw);
      const request={path:req.url,stream:body.stream,parts:body.messages.at(-1).content,start:performance.now()};
      calls.push(request); observation=request;
      if(!live){
        if(req.url==="/apply-template"||!body.stream){
          pending.add(res);res.on("close",()=>pending.delete(res));return;
        }
        res.writeHead(200,{"content-type":"text/event-stream"});
        res.end('data: {"choices":[{"delta":{"content":"Attachment received"}}]}\n\ndata: [DONE]\n\n');
        return;
      }
    }
    const upstreamReply=await fetch(upstream+req.url,{method:req.method,headers:req.headers["content-type"]?{"content-type":req.headers["content-type"]}:{},
      body:req.method==="GET"||req.method==="HEAD"?undefined:raw});
    if(observation&&!upstreamReply.ok) observation.error=upstreamReply.status;
    res.writeHead(upstreamReply.status,{"content-type":upstreamReply.headers.get("content-type")||"application/octet-stream"});
    if(!upstreamReply.body){res.end();return;}
    const upstreamBody=Readable.fromWeb(upstreamReply.body);
    if(!observation?.stream){upstreamBody.pipe(res);return;}
    let buffer="";
    upstreamBody.pipe(new Transform({transform(chunk,_,next){
      buffer+=chunk.toString();
      let end;
      while((end=buffer.indexOf("\n"))>=0){
        const line=buffer.slice(0,end);buffer=buffer.slice(end+1);
        if(!line.startsWith("data: {")) continue;
        try{
          const event=JSON.parse(line.slice(6)), delta=event.choices?.[0]?.delta;
          if(event.error) observation.error=event.error.message;
          if(observation.first===undefined&&(delta?.content||delta?.reasoning_content)) observation.first=performance.now()-observation.start;
          if(event.timings) observation.timings=event.timings;
        }catch{}
      }
      next(null,chunk);
    }})).pipe(res);
  }catch(e){ if(!res.headersSent)res.writeHead(500);res.end(String(e)); }
});
async function main(){
  await new Promise(r=>server.listen(0,"127.0.0.1",r));
  const base=`http://127.0.0.1:${server.address().port}/`;
  const d=await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").addArguments("-headless"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  try{
    for(const [file,kind] of [[image,"image_url"],[pdf,"file"]]){
      const from=calls.length;
      await d.get(base);
      await d.executeScript('localStorage.clear();localStorage.setItem("studio.settings",JSON.stringify({vals:{max_tokens:16},toolsDefaultOff:true}));');
      await d.get(base);
      await d.wait(()=>d.executeScript("return document.querySelector('#dot').classList.contains('ok')"),15000);
      await d.executeScript(`const file=document.querySelector('#file');
        file.hidden=false; file.style.display='block'; file.addEventListener('change',()=>window.attachedAt=performance.now(),{once:true});`);
      await d.findElement(By.css("#file")).sendKeys(file);
      await d.wait(()=>d.executeScript("return !!document.querySelector('#files > *')&&!document.querySelector('#send').disabled"),15000);
      const enabledMs=await d.executeScript("return performance.now()-window.attachedAt");
      if(!live) await d.wait(()=>pending.size>0,2000,"attachment preflight should still be outstanding");
      await d.findElement(By.css("#input")).sendKeys("Describe the attachment briefly. Use no tools.");
      await d.findElement(By.css("#send")).click();
      await d.wait(()=>calls.slice(from).some(x=>x.path==="/v1/chat/completions"&&x.stream),6000);
      const actual=calls.slice(from).filter(x=>x.path==="/v1/chat/completions"&&x.stream);
      assert.equal(actual.length,1);
      const part=actual[0].parts.find(x=>x.type===kind);assert(part,`missing ${kind} in foreground request`);
      const sent=kind==="file"?part.file.file_data:part.image_url.url;
      assert.equal(sent.split(",")[1],fs.readFileSync(file).toString("base64"));
      if(live){
        await d.wait(()=>d.executeScript('return document.querySelector("#send").getAttribute("aria-label")!=="Stop"'),60000);
        assert.equal(actual[0].error,undefined);
        assert(actual[0].first>0,"foreground request returned no output");
      }
      console.log(JSON.stringify({kind,mode:live?"real_gateway":"delayed_preflight",available_ms:Math.round(enabledMs),after_send_ms:actual[0].first, timings:actual[0].timings}));
    }
  }finally{await d.quit();}
}
main().catch(e=>{console.error(e);process.exitCode=1;}).finally(()=>{
  for(const res of pending)res.destroy();
  server.closeAllConnections();server.close();fs.rmSync(tmp,{recursive:true,force:true});
});
