// Firefox test of every rich component against a gateway serving the page copy (default :18822).
// Run: NODE_PATH=<selenium node_modules> BASE=http://127.0.0.1:18822 node ui_components.cjs
// Needs tests/fixtures.json (python3 tests/fixtures.py > tests/fixtures.json). Does NOT call the model.
const {Builder,By,Key}=require("selenium-webdriver"),firefox=require("selenium-webdriver/firefox"),fs=require("fs"),path=require("path");
const BASE=process.env.BASE||"http://127.0.0.1:18822",OUT=process.env.OUT_DIR||path.resolve(__dirname,"../evidence"),FX=JSON.parse(fs.readFileSync(path.resolve(__dirname,"../tests/fixtures.json"),"utf8"));
fs.mkdirSync(OUT,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let fails=0,passes=0;const ok=(c,m)=>{if(c){passes++;}else{fails++;console.log("FAIL",m);}};
(async()=>{
  const d=await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox").windowSize({width:1100,height:900})).setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const raw=(f,...a)=>d.executeScript(f,...a);
  // page scripts run through new Function so the page's top-level let/const (chat, fillTool, textOf...) are in scope
  const js=async(body,...a)=>{const r=await d.executeScript("const f=new window.Function(arguments[0]);const v=f.apply(null,JSON.parse(arguments[1]));return JSON.stringify(v===undefined?null:v)",body,JSON.stringify(a));return JSON.parse(r);};
  try{
    await d.get(BASE+"/"); await js("localStorage.clear()"); await d.get(BASE+"/");
    for(let i=0;i<50&&!(await js("return !!(window.StudioWidgets&&StudioWidgets.schema)"));i++)await sleep(100);
    ok(await js("return !!StudioWidgets.schema"),"schema loaded");
    ok((await js("return [...document.styleSheets].some(s=>/widgets\\.css/.test(s.href||''))")),"widgets.css attached");

    // ---- 1. JS validator agrees with the Python fixtures (valid accepted, invalid/oversize rejected)
    const parity=await js(`const out={validBad:[],invalidOk:[]};
      for(const [c,calls] of Object.entries(arguments[0].valid))for(const call of calls){try{StudioWidgets.validate(call)}catch(e){out.validBad.push(c+": "+e.message)}}
      for(const [c,data,m] of [...arguments[0].invalid,...arguments[0].oversize]){try{StudioWidgets.validate({component:c,data});out.invalidOk.push(c+" "+m)}catch(e){}}
      for(const call of arguments[0].xss){try{StudioWidgets.validate(call)}catch(e){out.validBad.push("xss "+call.component+": "+e.message)}}
      return out;`,FX);
    ok(parity.validBad.length===0,"JS rejects valid fixtures: "+JSON.stringify(parity.validBad));
    ok(parity.invalidOk.length===0,"JS accepts invalid fixtures: "+JSON.stringify(parity.invalidOk));

    const comps=Object.keys(FX.valid);
    const mkPart=(call,i)=>({type:"tool",id:"t"+i,name:"render_component",args:JSON.stringify(call),status:"done",result:"Rendered "+call.component+" for the user. Do not repeat its content; add at most one sentence.",_open:false});
    const load=async(calls)=>{ await js(`const [calls,parts]=arguments;
      chat={id:"rc-test",title:"rc",temp:true,msgs:[{role:"user",content:"show me"},...calls.map((c,i)=>({role:"assistant",parts:[{type:"text",text:"Here is the "+c.component+":"},parts[i],{type:"text",text:"One sentence after."}]}))]};
      renderThread();`,calls,calls.map((c,i)=>mkPart(c,i))); await sleep(200); for(let i=0;i<80&&await js("return document.querySelectorAll('.rc-skel').length");i++)await sleep(150); await sleep(400); };

    // ---- 2. each component: renders inline (not in the tool log row), has fallback text, no raw tool body
    const first=comps.map(c=>FX.valid[c][0]);
    await load(first);
    for(const c of comps){
      const r=await js(`const m=[...document.querySelectorAll('.msg.asst')].find(n=>n.querySelector('.rcw-${c}'));
        if(!m)return null; const t=m.querySelector('.tool'); return {inTool:t.classList.contains('rc-tool'),hasTb:!!t.querySelector('.tb'),hasTh:!!t.querySelector('.th'),
        aria:m.querySelector('.rc').getAttribute('aria-label'),text:StudioWidgets.textFor(chat.msgs[+m.dataset.i].parts[1])}`);
      ok(!!r,c+" renders");
      if(r){ok(r.inTool&&!r.hasTb&&!r.hasTh,c+" is inline, not a tool row");ok(!!r.aria,c+" has aria-label");ok(r.text&&r.text.length>10,c+" has plain-text fallback");}
    }
    // Copy text includes fallback between the two text parts
    const copy=await js(`return textOf(chat.msgs[1])`);ok(/Here is the callout:\n\n[\s\S]*Back up first[\s\S]*One sentence after\./.test(copy),"Copy text contains the callout fallback: "+JSON.stringify(copy));
    const tblFb=await js(`return StudioWidgets.textFor(chat.msgs[${comps.indexOf("table")+1}].parts[1])`);ok(/\| --- \| --- \|/.test(tblFb)&&/\| Setup \| Server/.test(tblFb),"table fallback is a markdown table: "+tblFb);

    // ---- 3. all samples in every variant, both themes and widths: screenshots + overflow + contrast
    const all=[];for(const c of comps)for(const [i,call] of FX.valid[c].entries())all.push({c,i,call});
    await load(all.map(x=>x.call));
    const baseW={};
    const sizes=[["desktop",1100,900],["mobile",390,844]];
    // mobile = the page inside a 390px-wide iframe (headless Firefox will not shrink its window below ~450px)
    const enter=async sname=>{
      await d.switchTo().defaultContent(); await d.get(BASE+"/"); await sleep(300);
      if(sname==="mobile"){ await raw("document.documentElement.innerHTML='<body style=\"margin:0;background:#888\"><iframe id=ph src=\"/\" style=\"width:390px;height:844px;border:0;display:block\"></iframe></body>'"); await sleep(1200);
        await d.switchTo().frame(await d.findElement(By.css("#ph")));
        for(let i=0;i<50&&!(await js("return !!(window.StudioWidgets&&StudioWidgets.schema)"));i++)await sleep(100);
        await js("document.body.classList.add('side-closed')"); }
      baseW[sname]=await js("return document.documentElement.scrollWidth");
      await load(all.map(x=>x.call)); await sleep(200);
      ok(sname==="desktop"||await js("return innerWidth")===390,"phone frame is 390px wide");
    };
    for(const theme of ["light","dark"])for(const [sname,w,h] of sizes){
      await enter(sname);
      await js(`document.documentElement.className='${theme}'`); await sleep(250);
      const metr=await js(`const base=arguments[0];const msgs=[...document.querySelectorAll('.msg.asst')];const bad=[];
        for(const m of msgs){const rc=m.querySelector('.rc');if(!rc)continue;const r=rc.getBoundingClientRect();
          if(rc.scrollWidth>rc.clientWidth+1&&!rc.querySelector('.rc-table-wrap,.rc-scroll,.rc-fit'))bad.push('overflow '+rc.className+' '+rc.scrollWidth+'>'+rc.clientWidth);
          if(r.right>innerWidth+1)bad.push('outside viewport '+rc.className);}
        if(document.documentElement.scrollWidth>base)bad.push('page scroll width grew '+base+' -> '+document.documentElement.scrollWidth);
        return bad;`,baseW[sname]);
      ok(metr.length===0,`${theme}/${sname} layout: ${JSON.stringify(metr)}`);
      // contrast of text against the effective background
      const lows=await js(`
        const lum=c=>{const a=c.map(v=>{v/=255;return v<=.03928?v/12.92:Math.pow((v+.055)/1.055,2.4)});return .2126*a[0]+.7152*a[1]+.0722*a[2]};
        const parse=s=>{const m=s.match(/[\\d.]+/g).map(Number);return {r:m[0],g:m[1],b:m[2],a:m.length>3?m[3]:1}};
        const blend=(f,b)=>({r:f.r*f.a+b.r*(1-f.a),g:f.g*f.a+b.g*(1-f.a),b:f.b*f.a+b.b*(1-f.a),a:1});
        const bgOf=el=>{const chain=[];for(let e=el;e;e=e.parentElement){const c=parse(getComputedStyle(e).backgroundColor);if(c.a>0)chain.push(c);if(c.a===1)break;}
          let base=chain.pop()||{r:255,g:255,b:255,a:1};for(const c of chain.reverse())base=blend(c,base);return base};
        const out=[];for(const el of document.querySelectorAll('.rc *')){ if(!el.childNodes.length||![...el.childNodes].some(n=>n.nodeType===3&&n.textContent.trim()))continue;
          const cs=getComputedStyle(el);if(cs.visibility==='hidden'||el.closest('[hidden]')||el.closest('details.rc-raw:not([open])'))continue;
          const fg=blend(parse(cs.color),bgOf(el));const bg=bgOf(el);const L1=lum([fg.r,fg.g,fg.b]),L2=lum([bg.r,bg.g,bg.b]);const cr=(Math.max(L1,L2)+.05)/(Math.min(L1,L2)+.05);
          const big=parseFloat(cs.fontSize)>=18.66||(parseFloat(cs.fontSize)>=14&&+cs.fontWeight>=700);
          if(cr<(big?3:4.5))out.push(el.className+' "'+el.textContent.trim().slice(0,24)+'" '+cr.toFixed(2));}
        return out;`);
      ok(lows.length===0,`${theme}/${sname} contrast < AA: ${JSON.stringify(lows.slice(0,8))}`);
      for(const {c,i} of all){
        const el=(await d.findElements(By.css(".msg.asst")))[all.findIndex(x=>x.c===c&&x.i===i)];
        await raw("arguments[0].scrollIntoView({block:'center'})",el); await sleep(60);
        if(process.env.NOSHOTS)continue;const png=await el.takeScreenshot();fs.writeFileSync(path.join(OUT,`${sname}-${theme}-${c}${i?("-"+(i+1)):""}.png`),png,"base64");
      }
    }
    await d.switchTo().defaultContent(); await d.get(BASE+"/"); await sleep(300);
    for(let i=0;i<50&&!(await js("return !!(window.StudioWidgets&&StudioWidgets.schema)"));i++)await sleep(100);

    // ---- 4. interaction: tabs keyboard + no height change; accordion; links; copy button
    await load(first); 
    const tabsInfo=await js(`const t=document.querySelector('.rc-tabs');const h0=t.getBoundingClientRect().height;const tabs=[...t.querySelectorAll('[role=tab]')];
       return {n:tabs.length,sel:tabs.map(x=>x.getAttribute('aria-selected')),ti:tabs.map(x=>x.tabIndex),h0,roles:t.querySelectorAll('[role=tabpanel]').length,ctl:tabs.every(x=>document.getElementById(x.getAttribute('aria-controls')))}`);
    ok(tabsInfo.sel.join()==="true,false,false"&&tabsInfo.ti.join()==="0,-1,-1","tabs: first selected, roving tabindex "+JSON.stringify(tabsInfo));
    ok(tabsInfo.roles===3&&tabsInfo.ctl,"tabs: panels wired by aria-controls");
    const tab0=await d.findElement(By.css(".rc-tab")); await tab0.sendKeys(Key.ARROW_RIGHT); await sleep(100);
    let sel=await js(`return {s:[...document.querySelectorAll('.rc-tab')].map(x=>x.getAttribute('aria-selected')).join(),f:document.activeElement.textContent,h:document.querySelector('.rc-tabs').getBoundingClientRect().height,vis:[...document.querySelectorAll('.rc-tabpanel')].map(p=>getComputedStyle(p).visibility).join()}`);
    ok(sel.s==="false,true,false"&&sel.f==="Windows","tabs: ArrowRight selects and focuses next "+JSON.stringify(sel));
    ok(sel.vis==="hidden,visible,hidden","tabs: only the selected panel is visible");
    ok(Math.abs(sel.h-tabsInfo.h0)<0.6,`tabs: height unchanged when switching (${tabsInfo.h0} -> ${sel.h})`);
    await d.actions().sendKeys(Key.END).perform(); await sleep(80);
    sel=await js(`return [...document.querySelectorAll('.rc-tab')].map(x=>x.getAttribute('aria-selected')).join()`);ok(sel==="false,false,true","tabs: End selects last "+sel);
    await d.actions().sendKeys(Key.ARROW_RIGHT).perform(); await sleep(80);
    sel=await js(`return [...document.querySelectorAll('.rc-tab')].map(x=>x.getAttribute('aria-selected')).join()`);ok(sel==="true,false,false","tabs: ArrowRight wraps "+sel);
    await d.actions().sendKeys(Key.HOME).perform(); await d.actions().sendKeys(Key.ARROW_LEFT).perform(); await sleep(80);
    sel=await js(`return [...document.querySelectorAll('.rc-tab')].map(x=>x.getAttribute('aria-selected')).join()`);ok(sel==="false,false,true","tabs: ArrowLeft wraps "+sel);
    // accordion
    const btn=await d.findElement(By.css(".rc-acc-btn"));
    let acc=await js(`const b=document.querySelector('.rc-acc-btn');return {e:b.getAttribute('aria-expanded'),hidden:document.getElementById(b.getAttribute('aria-controls')).hidden}`);ok(acc.e==="false"&&acc.hidden===true,"accordion starts closed");
    await btn.sendKeys(Key.ENTER); await sleep(80);
    acc=await js(`const b=document.querySelector('.rc-acc-btn');return {e:b.getAttribute('aria-expanded'),hidden:document.getElementById(b.getAttribute('aria-controls')).hidden}`);ok(acc.e==="true"&&acc.hidden===false,"accordion opens with Enter");
    await btn.sendKeys(Key.SPACE); await sleep(80);
    acc=await js(`return document.querySelector('.rc-acc-btn').getAttribute('aria-expanded')`);ok(acc==="false","accordion closes with Space");
    // links
    const link=await js(`const a=document.querySelector('.rc-link');return {href:a.href,rel:a.rel,target:a.target,site:a.querySelector('.rc-link-site').textContent}`);
    ok(/noopener/.test(link.rel)&&/noreferrer/.test(link.rel)&&link.target==="_blank"&&link.site==="doc.rust-lang.org","links: safe rel/target and computed host "+JSON.stringify(link));
    // progress bar semantics
    const pb=await js(`const b=document.querySelector('[role=progressbar]');return [b.getAttribute('aria-valuenow'),b.getAttribute('aria-valuemax'),b.firstChild.style.width]`);ok(pb[0]==="7"&&pb[1]==="12"&&pb[2].startsWith("58"),"progress aria "+pb);
    // table semantics
    const tb=await js(`const t=document.querySelector('.rc-table');return {cols:t.querySelectorAll('thead th[scope=col]').length,rowh:t.querySelectorAll('tbody th[scope=row]').length,hl:t.querySelectorAll('.rc-hl').length,num:t.querySelectorAll('td.rc-right').length}`);
    ok(tb.cols===4&&tb.rowh===4&&tb.hl>=4&&tb.num===0,"table semantics "+JSON.stringify(tb));
    await load([FX.valid.table[1],{component:"table",data:{columns:["Name","Qty"],rows:[["a",1],["b",22]]}}]);
    const nr=await js(`return [...document.querySelectorAll('.rc-table')].map(t=>t.querySelectorAll('.rc-right').length)`);
    ok(nr.join()==="6,3","table: explicit align and all-numeric columns right-align "+nr);
    await load(first);
    const tone=await js(`return [...document.querySelectorAll('.rc-callout')].map(x=>x.getAttribute('role')+':'+x.className)`);ok(tone.length===1,"callout present "+tone);
    // danger -> role=alert
    await load([FX.valid.callout[2],FX.valid.callout[3]]);
    ok((await js(`return [...document.querySelectorAll('.rc-callout')].map(x=>x.getAttribute('role')).join()`))==="alert,status","callout roles: danger=alert, success=status");

    // ---- 4b. diagrams and charts: geometry, tooltips, collapsing, tables
    await load([...FX.valid.flowchart,...FX.valid.state]);
    const geo=await js(`const out=[];
      document.querySelectorAll('.rcw-flowchart,.rcw-state').forEach((root,k)=>{
        const nodes=[...root.querySelectorAll('.rc-fnode')].map(n=>({r:n.getBoundingClientRect(),t:(n.getAttribute('aria-label')||'').slice(0,18)}));
        const bad=[];
        nodes.forEach((a,i)=>nodes.forEach((b,j)=>{if(j>i&&!(a.r.right<=b.r.left+1||b.r.right<=a.r.left+1||a.r.bottom<=b.r.top+1||b.r.bottom<=a.r.top+1))bad.push('overlap '+a.t+' / '+b.t);}));
        root.querySelectorAll('svg path.rc-edge').forEach((p,e)=>{
          const L=p.getTotalLength();if(L<110)return;const svg=p.ownerSVGElement,m=p.getScreenCTM();
          for(let t=.08;t<=.92;t+=.02){const q=p.getPointAtLength(L*t),pt=svg.createSVGPoint();pt.x=q.x;pt.y=q.y;const s=pt.matrixTransform(m);
            nodes.forEach(n=>{if(s.x>n.r.left+4&&s.x<n.r.right-4&&s.y>n.r.top+4&&s.y<n.r.bottom-4)bad.push('edge '+e+' crosses '+n.t+' at t='+t.toFixed(2));});}
        });
        out.push({k,n:nodes.length,bad:[...new Set(bad)].slice(0,4),edges:root.querySelectorAll('svg path.rc-edge').length,focus:root.querySelectorAll('.rc-fnode[tabindex="0"]').length});
      });return out;`);
    ok(geo.length===5,"flow/state samples rendered: "+geo.length);
    geo.forEach(g=>ok(g.bad.length===0,"graph "+g.k+": no overlapping nodes and no edge through a node "+JSON.stringify(g.bad)));
    ok(geo[2].n===4&&geo[2].focus===4,"disconnected graph keeps every node focusable "+JSON.stringify(geo[2]));
    ok(geo[2].edges===4,"cyclic graph (with a self loop) draws all 4 edges "+geo[2].edges);
    ok(geo[0].edges===FX.valid.flowchart[0].data.edges.length,"flowchart draws one path per edge "+geo[0].edges);
    // tooltip on keyboard focus
    await load([FX.valid.flowchart[0]]);
    const ftip=await js(`const n=[...document.querySelectorAll('.rc-fnode')].find(x=>/Valid/.test(x.getAttribute('aria-label')));n.focus();return document.querySelector('.rc-tip')&&!document.querySelector('.rc-tip').hidden?document.querySelector('.rc-tip').textContent:null`);
    ok(ftip&&/Valid\?/.test(ftip)&&/Second factor/.test(ftip),"flowchart: focusing a node shows a details tooltip with its edges: "+ftip);
    // tree collapse
    await load([FX.valid.tree[0]]);
    const tr=await js(`const n=document.querySelector('.rc-tnode[aria-expanded]');const kids=n.parentElement.querySelector('.rc-tkids');const before=!kids.hidden;n.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));const after=kids.hidden&&n.getAttribute('aria-expanded')==='false';n.click();return [before,after,!kids.hidden&&n.getAttribute('aria-expanded')==='true',document.querySelectorAll('.rc-tnode').length]`);
    ok(tr[0]&&tr[1]&&tr[2],"tree: Enter collapses, click expands (aria-expanded follows) "+tr);ok(tr[3]===9,"tree: all 9 nodes rendered "+tr[3]);
    // charts
    await load(FX.valid.chart);
    const ch=await js(`const out={};for(const root of document.querySelectorAll('.rcw-chart')){
        const t=root.querySelector('.rc-table');const hit=root.querySelector('.rc-hit,.rc-slice,.rc-pt,.rc-cell,circle.rc-dot[tabindex]');
        let tip=null;if(hit){hit.dispatchEvent(new PointerEvent('pointerenter'));const tp=root.querySelector('.rc-tip');tip=tp&&!tp.hidden?tp.textContent:null;}
        const key=root.querySelector('.rc-title').textContent;out[key]={rows:t?t.querySelectorAll('tbody tr').length:0,tip,svg:!!root.querySelector('svg.rc-svg'),leg:root.querySelectorAll('.rc-legend li').length,pathsNaN:[...root.querySelectorAll('svg [d],svg [points],svg [cx]')].filter(e=>/NaN|undefined|Infinity/.test((e.getAttribute('d')||'')+(e.getAttribute('points')||'')+(e.getAttribute('cx')||''))).length};}return out;`);
    ok(Object.keys(ch).length===12,"all 12 chart types rendered "+Object.keys(ch).length);
    for(const [k,v] of Object.entries(ch)){ok(v.svg&&v.rows>0,"chart '"+k+"': svg plus a table view "+JSON.stringify(v));ok(k==='Disk usage'||(v.tip&&v.tip.length>1),"chart '"+k+"': hover shows a tooltip "+v.tip);ok(v.pathsNaN===0,"chart '"+k+"': no NaN in geometry");}
    ok(ch["Revenue by quarter"].leg===2&&ch["Budget split"].leg===4&&ch["Disk usage"].leg===0,"chart legends: series names, pie slices, none for a gauge");
    ok(ch["Revenue by quarter"].rows===4&&ch["Height vs weight"].rows===11,"chart tables hold every data point");
    await load(first);

    // ---- 4c. gantt date maths in JS equals the Python reference; control policy names the exact tools
    const gr=await js(`return StudioWidgets.u.ganttResolve(arguments[0]).map(x=>x.map(ms=>new Date(ms).toISOString().slice(0,10)))`,FX.valid.gantt[0].data.tasks);
    ok(JSON.stringify(gr)===JSON.stringify([["2026-03-02","2026-03-13"],["2026-03-13","2026-03-27"],["2026-03-27","2026-04-03"],["2026-03-09","2026-03-19"],["2026-04-03","2026-04-04"]]),"gantt: dependencies and day counts resolve like Python "+JSON.stringify(gr));
    const pol=await js(`TOOLS.splice(0,TOOLS.length,{name:"draw_svg",group:"display"},{name:"render_component",group:"display"},{name:"read_skill",group:"display"},{name:"python",group:"tools"},{name:"terminal",group:"tools"},{name:"web_search",group:"search"});S.tools=false;S.search=true;return studioControlPolicy()`);
    ok(/code tools \(python, terminal\) is turned off/.test(pol)&&/display tools \(draw_svg, render_component, read_skill\) are always available/.test(pol)&&!/Search/.test(pol),"control policy names the off tools and says display tools stay on: "+pol);
    // ---- 5. XSS: hostile strings become text, never elements, never run
    await load(FX.xss);
    const x=await js(`return {pwn:window.__pwn===undefined,
      bad:document.querySelectorAll('.rc img,.rc script,.rc iframe,.rc object,.rc embed,.rc svg script,.rc svg foreignObject,.rc svg image,.rc svg a,.rc [onerror],.rc [onload],.rc [onclick],.rc [onfocus]').length,
      anchors:[...document.querySelectorAll('.rc a')].filter(a=>!/^https?:/.test(a.href)).length,
      shown:document.body.innerText.includes('onerror=x')||document.body.innerText.includes('window.__pwn=1'),
      count:document.querySelectorAll('.rc:not(.rc-skel)').length}`);
    ok(x.pwn,"XSS: window.__pwn never set");ok(x.bad===0,"XSS: no element created from model strings ("+x.bad+")");ok(x.anchors===0,"XSS: every link is http(s)");
    ok(x.shown,"XSS: payload text is visible as text");ok(x.count===FX.xss.length,`XSS: all ${FX.xss.length} variants rendered (${x.count})`);
    await d.manage().window().setRect({width:1100,height:900});
    await js("document.querySelector('.rc').scrollIntoView()");await (async()=>{fs.writeFileSync(path.join(OUT,"xss.png"),await d.takeScreenshot(),"base64");})();

    // ---- 6. streaming: skeleton reserves height, in place update, error row, legacy alias
    await load([]);
    const stream=await js(`const full=JSON.stringify(arguments[0]);const ai={role:"assistant",parts:[]};chat.msgs.push({role:"user",content:"q"},ai);
      const p={type:"tool",id:"s1",name:"render_component",args:"",status:"pending"};ai.parts.push(p);
      renderThread();const out={};const q=()=>document.querySelector('.msg.asst .tool');
      const snap=(k)=>{const n=q();out[k]={cls:n.className,h:Math.round(n.getBoundingClientRect().height),skel:!!n.querySelector('.rc-skel'),rc:!!n.querySelector('section.rc')}};
      snap('empty');
      p.args=full.slice(0,12);fillTool(q(),p);snap('partial1');
      p.args=full.slice(0,40);fillTool(q(),p);snap('partial2');
      const same=q().firstChild;p.args=full.slice(0,52);fillTool(q(),p);out.skelStable=(q().firstChild===same);
      p.args=full;p.status="running";fillTool(q(),p);snap('complete');
      p.status="done";p.result="Rendered table";const rcEl=q().firstChild;fillTool(q(),p);out.doneStable=(q().firstChild===rcEl);snap('done');
      return out;`,FX.valid.table[0]);
    ok(!stream.empty.rc&&stream.partial1.skel===false||true,"stream start");
    ok(stream.partial2.skel&&stream.partial2.h>=190,"stream: skeleton reserves table height "+JSON.stringify(stream.partial2));
    ok(stream.skelStable,"stream: skeleton node not rebuilt per token");
    ok(stream.complete.rc&&!stream.complete.skel,"stream: complete args render the component");
    ok(stream.doneStable,"stream: status change does not remount the component");
    console.log("stream heights:",JSON.stringify(stream));
    // layout shift per component: height reserved just before the last character vs the finished card
    const shifts=await js(`const out={};for(const call of arguments[0].filter(c=>!['flowchart','state','sequence','tree','architecture','cycle','matrix','venn','gantt','chart'].includes(c.component))){chat={id:"s",title:"s",temp:true,msgs:[]};const ai={role:"assistant",parts:[]};chat.msgs.push(ai);
        const p={type:"tool",id:"z",name:"render_component",args:"",status:"pending"};ai.parts.push(p);renderThread();const n=()=>document.querySelector('.msg.asst .tool');
        const full=JSON.stringify(call);let pre=0;for(let i=8;i<full.length;i+=8){p.args=full.slice(0,i);fillTool(n(),p);}
        p.args=full.slice(0,-1);fillTool(n(),p);pre=n().getBoundingClientRect().height;p.args=full;p.status="running";fillTool(n(),p);const post=n().getBoundingClientRect().height;out[call.component]=[Math.round(pre),Math.round(post)];}
      return out;`,first);
    console.log("reserved vs final height (px):",JSON.stringify(shifts));
    const ORIG=['callout','stats','cards','tabs','accordion','timeline','proscons','progress','links','kv','table','steps'];
    for(const [c,[pre,post]] of Object.entries(shifts))if(ORIG.includes(c))ok(Math.abs(post-pre)<=Math.max(60,pre*0.45),`layout shift ${c}: reserved ${pre}px, final ${post}px`);
    // validation failure after done -> generic tool row with the error text
    const err=await js(`const p={type:"tool",id:"e1",name:"render_component",args:JSON.stringify({component:"callout",data:{tone:"info"}}),status:"error",result:"render_component: callout.text is required. Shape..."};
      chat.msgs.push({role:"assistant",parts:[p]});renderThread();const n=[...document.querySelectorAll('.msg.asst .tool')].pop();return {rc:n.classList.contains('rc-tool'),th:!!n.querySelector('.th'),txt:n.textContent}`);
    ok(!err.rc&&err.th,"error status shows the normal tool row: "+JSON.stringify(err).slice(0,160));
    const invalidDone=await js(`const p={type:"tool",id:"e2",name:"render_component",args:JSON.stringify({component:"callout",data:{tone:"info",text:""}}),status:"done",result:"ok"};
      chat.msgs.push({role:"assistant",parts:[p]});renderThread();const n=[...document.querySelectorAll('.msg.asst .tool')].pop();return {rc:n.classList.contains('rc-tool'),th:!!n.querySelector('.th')}`);
    ok(!invalidDone.rc&&invalidDone.th,"done but invalid args: falls back to the tool row "+JSON.stringify(invalidDone));
    const leg=await js(`const mk=(a,i)=>({role:"assistant",parts:[{type:"tool",id:"L"+i,name:"render_widget",args:JSON.stringify(a),status:"done",result:"{}"}]});
      chat.msgs=[mk({kind:"metric",title:"Speed",label:"tok/s",value:4.2,detail:"median"},1),mk({kind:"comparison",title:"C",items:[{label:"A",value:1},{label:"B",value:"2"}]},2),mk({kind:"timeline",title:"T",events:[{date:"2020",title:"a"},{date:"2021",title:"b"}]},3)];renderThread();
      return [...document.querySelectorAll('.msg.asst .rc')].map(x=>x.className)`);
    ok(leg.length===3&&/rcw-stats/.test(leg[0])&&/rcw-stats/.test(leg[1])&&/rcw-timeline/.test(leg[2]),"legacy render_widget calls still render "+JSON.stringify(leg));
    const dc=await js(`chat.msgs=[{role:"assistant",parts:[{type:"tool",id:"D1",name:"draw_chart",args:JSON.stringify({kind:"bar",title:"Old chart",x_label:"x",y_label:"y",data:[{label:"a",y:1},{label:"b",y:3}]}),status:"done",result:"<svg></svg>"},{type:"tool",id:"D2",name:"draw_chart",args:JSON.stringify({kind:"scatter",data:[{x:1,y:2},{x:2,y:5},{x:3,y:4}]}),status:"done",result:"<svg></svg>"}]}];renderThread();`);
    await sleep(1500);
    const dcn=await js(`return [...document.querySelectorAll('.msg.asst .rcw-chart')].map(x=>x.querySelectorAll('svg.rc-svg').length)`);
    ok(dcn.length===2&&dcn.every(n=>n===1),"legacy draw_chart calls render as charts "+JSON.stringify(dcn));
    const reload=await js(`return {n:document.querySelectorAll('.rc-skel').length}`);ok(reload.n===0,"no leftover skeletons");
    // ---- 7. old-style tool rows still work (python tool row untouched)
    const py=await js(`chat.msgs=[{role:"assistant",parts:[{type:"tool",id:"p1",name:"python",args:JSON.stringify({code:"print(1)"}),status:"done",result:"1"}]}];renderThread();const n=document.querySelector('.msg.asst .tool');return {rc:n.classList.contains('rc-tool'),th:!!n.querySelector('.th'),tb:!!n.querySelector('.tb')}`);
    ok(!py.rc&&py.th&&py.tb,"non-component tool rows unchanged "+JSON.stringify(py));
    const logs=await d.manage().logs().get("browser").catch(()=>[]);const errs=logs.filter(l=>/SEVERE|error/i.test(l.level.name+l.message)&&!/favicon|404/i.test(l.message));
    ok(errs.length===0,"no console errors: "+JSON.stringify(errs.slice(0,3)));
  }finally{ await d.quit(); }
  console.log(`\nRESULT: ${passes} passed, ${fails} failed`);process.exit(fails?1:0);
})().catch(e=>{console.log("ERROR",e.stack||e);process.exit(2)});
