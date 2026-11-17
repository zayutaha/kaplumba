#!/usr/bin/env python3
"""Spec 62 T6c one-fresh-server harness; invoked only inside gpujob."""
import hashlib, importlib.machinery, importlib.util, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

EVIDENCE = Path('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t6c')
RUN_BENCH = '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/bench/run.py'
TAG, MODE = sys.argv[1:3]
PORT = 18876
MAX_ID = 48
MAX_FULL = 8192
start_ns = time.monotonic_ns()
FLAGS = {key: os.environ.get(key) for key in ('SPLASH_WARMUP_ALLOC_ONLY','SPLASH_SKIP_COMPOSITE_WARMUP','SPLASH_LOAD_TRACE')}
print('T6C_ENV ' + json.dumps(FLAGS, sort_keys=True), flush=True)

ldr = importlib.machinery.SourceFileLoader('splash_chat_launcher', os.path.expanduser('~/.kaplumba/bin/splash-chat'))
spec = importlib.util.spec_from_loader(ldr.name, ldr)
launcher = importlib.util.module_from_spec(spec); ldr.exec_module(launcher)
launcher.ROOT = '/Users/zayaantaha/.kaplumba/dev/wt-62'
launcher.BIN = str(EVIDENCE / 'time-splash.sh')
launcher.LOG = str(EVIDENCE / f'{TAG}.server.log')
# Variant diagnostics remove a candidate from the imported production ENGINE_ENV.
for key in os.environ.get('T6C_REMOVE_ENGINE_ENV','').split(','):
    if key: launcher.ENGINE_ENV.pop(key, None)

sys.path.insert(0, os.path.dirname(RUN_BENCH))
import run as bench

def stop_timed(srv):
    if not srv or srv.poll() is not None: return
    children = subprocess.run(['pgrep','-P',str(srv.pid)],capture_output=True,text=True).stdout.split()
    if children:
        os.kill(int(children[-1]), signal.SIGTERM)
        try: srv.wait(timeout=90); return
        except subprocess.TimeoutExpired: pass
    os.killpg(srv.pid, signal.SIGTERM)
    try: srv.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(srv.pid, signal.SIGKILL); srv.wait(timeout=30)
launcher.stop_server = stop_timed

def stream(srv, msgs, seed, ntok):
    body={'model':launcher.MODEL_ID,'messages':msgs,'max_tokens':ntok,'seed':seed,'stream':True,
          'stream_options':{'include_usage':True},'chat_template_kwargs':{'enable_thinking':False},
          **launcher.PRESETS['greedy'],'reasoning_effort':'none'}
    req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t0=time.monotonic_ns(); first=None; chunks=[]; usage=None; finish=None
    with urllib.request.urlopen(req,timeout=3600) as res:
        for raw in res:
            line=raw.decode('utf-8','replace').strip()
            if not line.startswith('data:') or line.endswith('[DONE]'): continue
            try: ev=json.loads(line[5:])
            except ValueError: continue
            usage=ev.get('usage') or usage
            for ch in ev.get('choices') or []:
                finish=ch.get('finish_reason') or finish
                d=ch.get('delta') or {}; val=d.get('content') or d.get('reasoning_content')
                if val:
                    if first is None: first=time.monotonic_ns()
                    chunks.append(val)
    if first is None: raise RuntimeError('stream ended without visible token')
    ans=''.join(chunks)
    return {'text':ans,'ttft_ms':(first-t0)/1e6,'first_token_ns':first,'chars':len(ans),
            'tokens':(usage or {}).get('completion_tokens'),'finish_reason':finish,
            'raw_md5':hashlib.md5(ans.encode()).hexdigest(),
            'identity_md5':hashlib.md5(json.dumps(ans).encode()).hexdigest()}

def prompt_mid(): return bench.paste(600,31)+'\n\nDescribe in detail, as a numbered list, what each of these excerpts does.'
def prompt_paste(n,salt): return bench.paste(n,salt)+'\n\nSummarize in three sentences what these excerpts are about.'
CHAT=['Write a one-paragraph explanation of how a log-structured merge tree works.','Compare it with a B-tree in two sentences.','Give a tiny Rust struct for a key-value store API.','List three failure modes to test.']
FOLLOW=['Thanks. In two sentences, which of those points matters most for a single-user desktop app, and why?','Good. Now give one concrete example with real numbers, and mention what could go wrong with it in practice.']
rows=[]; answers={}
srv=None
try:
    srv=launcher.start_server(PORT,16384); ready_ns=time.monotonic_ns()
    def ask(name,msgs,seed,n):
        r=stream(srv,msgs,seed,n); rows.append({'name':name,**{k:v for k,v in r.items() if k!='text'}}); return r['text'],r
    if MODE=='identity':
        t,_=ask('short',[{'role':'user','content':'Name the planets of the solar system in order.'}],1,MAX_ID); answers['short']=t
        m=[]; chat=[]
        for idx,u in enumerate(CHAT,1):
            m.append({'role':'user','content':u}); t,_=ask(f'chat4_turn{idx}',m,1,MAX_ID); chat.append(t); m.append({'role':'assistant','content':t})
        answers['chat4']=chat
        t,_=ask('mid',[{'role':'user','content':prompt_mid()}],1,MAX_ID); answers['mid']=t
        t,_=ask('paste5k',[{'role':'user','content':prompt_paste(5000,41)}],4,MAX_ID); answers['paste5k']=t
        t,_=ask('paste8k',[{'role':'user','content':prompt_paste(8000,42)}],5,MAX_ID); answers['paste8k']=t
        m=[{'role':'user','content':bench.paste(420,7001)+'\n\nSummarize in three bullet points.'}]
        out=[]
        t,_=ask('followup_turn1',m,1,MAX_ID); out.append(t); m += [{'role':'assistant','content':t},{'role':'user','content':FOLLOW[0]}]
        t,_=ask('followup_turn2',m,2,24); out.append(t); m += [{'role':'assistant','content':t},{'role':'user','content':FOLLOW[1]}]
        t,_=ask('followup_turn3',m,3,24); out.append(t); answers['followup']=out
        hashes={k:hashlib.md5(json.dumps(v).encode()).hexdigest() for k,v in answers.items()}
        rows.append({'name':'identity_md5','hashes':hashes})
    elif MODE=='launch':
        _,r=ask('short',[{'role':'user','content':'Name the planets of the solar system in order.'}],1,MAX_ID)
    elif MODE in ('paste5k_first','paste8k_first'):
        n,salt,seed=(5000,101,4) if MODE.startswith('paste5k') else (8000,201,5)
        _,r=ask(MODE,[{'role':'user','content':bench.paste(n,salt)}],seed,2)
    elif MODE=='follow':
        m=[{'role':'user','content':bench.paste(420,7001)+'\n\nSummarize in three bullet points.'}]
        t,_=ask('followup_turn1',m,1,48); m += [{'role':'assistant','content':t},{'role':'user','content':FOLLOW[0]}]
        t,r2=ask('followup_turn2',m,2,24); m += [{'role':'assistant','content':t},{'role':'user','content':FOLLOW[1]}]
        _,r3=ask('followup_turn3',m,3,24); r={'followup_turn2_ttft_ms':r2['ttft_ms'],'followup_turn3_ttft_ms':r3['ttft_ms']}
    elif MODE=='paste5k_full':
        _,r=ask('paste5k_full',[{'role':'user','content':prompt_paste(5000,41)}],4,MAX_FULL)
        if r['finish_reason']!='stop': raise RuntimeError('full decode did not end naturally: '+str(r['finish_reason']))
    else: raise ValueError('unknown mode '+MODE)
    result={'tag':TAG,'mode':MODE,'engine_env_removed':os.environ.get('T6C_REMOVE_ENGINE_ENV','').split(',') if os.environ.get('T6C_REMOVE_ENGINE_ENV') else [],'environment':FLAGS,
            'sampling':{'preset':'greedy','temperature':0.0,'top_p':1.0,'seed_fixed':True,'identity_max_tokens':MAX_ID,'full_max_tokens':MAX_FULL},
            'launch_to_ready_ms':(ready_ns-start_ns)/1e6,'launch_to_first_token_ms':(rows[0]['first_token_ns']-start_ns)/1e6 if rows and rows[0].get('first_token_ns') else None,
            'rows':rows,'answers':answers}
    (EVIDENCE/f'{TAG}.result.json').write_text(json.dumps(result,indent=2)+'\n')
    if answers: (EVIDENCE/f'{TAG}.md5').write_text(''.join(f'{hashes[k]}  {k}\n' for k in hashes))
    print('T6C_RESULT '+json.dumps(result,sort_keys=True),flush=True)
finally:
    launcher.stop_server(srv)
    try:
        lines=[x for x in open(launcher.LOG,errors='replace') if 'peak memory footprint' in x or 'maximum resident set size' in x]
        (EVIDENCE/f'{TAG}.footprint.txt').write_text(''.join(lines))
    except OSError: pass
