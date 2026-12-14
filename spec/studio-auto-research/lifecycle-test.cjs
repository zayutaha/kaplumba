// Verify gateway startup warming is detached from browser/tab lifetime.
const assert=require('node:assert/strict')
const fs=require('node:fs'),os=require('node:os'),path=require('node:path')
const {spawnSync}=require('node:child_process')
const root=fs.mkdtempSync(path.join(os.tmpdir(),'studio-lifecycle-'))
try {
  const home=path.join(root,'home'),bin=path.join(home,'.kaplumba/bin/studio-prefix')
  fs.mkdirSync(bin,{recursive:true})
  fs.writeFileSync(path.join(bin,'warm.cjs'),`require('node:fs').appendFileSync(process.env.WARM_LOG,'warm\\n')`)
  const gateway=path.join(root,'gateway')
  fs.writeFileSync(gateway,'#!/bin/sh\nprintf "gateway\\n" >> "$GATEWAY_LOG"\n')
  fs.chmodSync(gateway,0o755)
  const script=fs.readFileSync(path.join(__dirname,'gateway.sh'),'utf8')
  fs.writeFileSync(path.join(root,'gateway.sh'),script)
  const env={...process.env,HOME:home,STUDIO_NODE:process.execPath,STUDIO_GATEWAY_EXEC:gateway,
    WARM_LOG:path.join(root,'warm.log'),GATEWAY_LOG:path.join(root,'gateway.log')}
  const run=spawnSync('/bin/sh',[path.join(root,'gateway.sh'),'--port','18821'],{env,encoding:'utf8'})
  assert.equal(run.status,0,run.stderr)
  for(let i=0;i<40&&!fs.existsSync(env.WARM_LOG);i++) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)),0,0,25)
  assert.equal(fs.readFileSync(env.WARM_LOG,'utf8'),'warm\n','one startup warm despite no browser tabs')
  assert.equal(fs.readFileSync(env.GATEWAY_LOG,'utf8'),'gateway\n','gateway startup does not wait on browser activity')
  const noStudio=spawnSync('/bin/sh',[path.join(root,'gateway.sh'),'--port','18822'],{env,encoding:'utf8'})
  assert.equal(noStudio.status,0,noStudio.stderr)
  assert.equal(fs.readFileSync(env.WARM_LOG,'utf8'),'warm\n','non-Studio gateway does not warm Studio prefix')
  console.log('PASS: Studio gateway starts one detached warm; unrelated gateway starts none')
} finally {fs.rmSync(root,{recursive:true,force:true})}
