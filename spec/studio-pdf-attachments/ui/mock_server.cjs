// Test proxy for the Studio UI: serves the real Studio page/assets by proxying to the live gateway, but
// (a) reports vision=true and (b) STUBS /apply-template and /v1/chat/completions, recording every body.
// Neither model on disk has vision weights, so the real PDF/image server path cannot run here (see notes).
const http=require("http");
const REAL=process.env.REAL||"http://127.0.0.1:18821", PORT=+process.env.PORT||18899;
const calls=[];
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
http.createServer(async(req,res)=>{
  const chunks=[]; for await(const c of req) chunks.push(c); const raw=Buffer.concat(chunks);
  const u=req.url.split("?")[0];
  if(u==="/__calls"){ res.setHeader("content-type","application/json"); return res.end(JSON.stringify(calls)); }
  if(u==="/__reset"){ calls.length=0; return res.end("ok"); }
  if(req.method==="POST"&&(u==="/apply-template"||u==="/v1/chat/completions")){
    let body={}; try{ body=JSON.parse(raw.toString()); }catch{}
    const parts=(body.messages||[]).flatMap(m=>Array.isArray(m.content)?m.content:[]);
    calls.push({maxTokens:body.max_tokens,full:JSON.stringify(body,(k,v)=>k==='file_data'?'<'+v.length+' chars>':(k==='url'&&typeof v==='string'&&v.length>200?'<'+v.length+' chars>':v)),path:u,t:Date.now(),prefillOnly:u==='/v1/chat/completions'&&body.max_tokens<=8,
      roles:(body.messages||[]).map(m=>m.role),partTypes:(body.messages||[]).map(m=>Array.isArray(m.content)?m.content.map(p=>p.type):typeof m.content),
      files:parts.filter(p=>p.type==="file").map(p=>({name:p.file.filename,bytes:p.file.file_data.length,mime:p.file.file_data.slice(0,28)})),
      images:parts.filter(p=>p.type==="image_url").length});
    if(u==="/apply-template"){
      await sleep(+process.env.PREP_MS||1500);
      const names=parts.filter(p=>p.type==="file").map(p=>p.file.filename).join(",");
      res.setHeader("content-type","application/json");
      if(/bad/.test(names)){ res.statusCode=400; return res.end(JSON.stringify({error:{message:"PDF input is not supported: password-protected PDFs are rejected"}})); }
      if(/many/.test(names)){ res.statusCode=400; return res.end(JSON.stringify({error:{message:"documents exceed the 64-page limit"}})); }
      return res.end(JSON.stringify({prompt:"stub",covers:parts.filter(p=>p.type==="file").map(()=>"data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=")}));
    }
    if(body.max_tokens<=8){ await sleep(+process.env.PREP_MS||1500); if(parts.some(p=>p.type==="image_url"&&/FAILIMG/.test(JSON.stringify(p).slice(0,200)))){res.statusCode=500;res.setHeader("content-type","application/json");return res.end('{"error":{"message":"image prefill failed"}}');} res.setHeader("content-type","application/json"); return res.end('{"choices":[]}'); }
    res.writeHead(200,{"content-type":"text/event-stream"});
    const ev=o=>res.write("data: "+JSON.stringify(o)+"\n\n");
    ev({choices:[{delta:{content:"Stub answer."}}]}); ev({choices:[{delta:{},finish_reason:"stop"}],usage:{prompt_tokens:10,completion_tokens:3}}); res.write("data: [DONE]\n\n"); return res.end();
  }
  const r=await fetch(REAL+req.url,{method:req.method,headers:{...(req.headers["content-type"]?{"content-type":req.headers["content-type"]}:{})},body:["GET","HEAD"].includes(req.method)?undefined:raw});
  let buf=Buffer.from(await r.arrayBuffer());
  if(u==="/v1/models"){ const j=JSON.parse(buf.toString()); for(const m of j.data||[]){ m.vision=true; (m.capabilities||={}).vision=true; } buf=Buffer.from(JSON.stringify(j)); }
  res.statusCode=r.status; res.setHeader("content-type",r.headers.get("content-type")||"text/plain"); res.end(buf);
}).listen(PORT,"127.0.0.1",()=>console.log("mock on",PORT));
