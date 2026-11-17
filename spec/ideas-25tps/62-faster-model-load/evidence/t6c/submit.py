#!/usr/bin/env python3
import pathlib, subprocess, sys, time
E=pathlib.Path(__file__).resolve().parent
GPU='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py'
HARNESS=str(E/'harness.py')
ROOT='/Users/zayaantaha/.kaplumba/dev/wt-62'
LOGDIR=pathlib.Path.home()/'.kaplumba/gpujobs/logs'

def run(tag, mode, arm='off', remove=''):
    before={p.name for p in LOGDIR.glob('*-l62.log')}
    cmd=[sys.executable,GPU,'l62','--timeout','3600','--','env']
    if arm=='off': cmd += ['-u','SPLASH_WARMUP_ALLOC_ONLY','-u','SPLASH_SKIP_COMPOSITE_WARMUP']
    elif arm=='on': cmd += ['SPLASH_WARMUP_ALLOC_ONLY=1','SPLASH_SKIP_COMPOSITE_WARMUP=1']
    elif arm.startswith('minus-'): cmd += ['-u','SPLASH_WARMUP_ALLOC_ONLY','-u','SPLASH_SKIP_COMPOSITE_WARMUP','T6C_REMOVE_ENGINE_ENV='+arm[6:]]
    else: raise ValueError(arm)
    cmd += ['SPLASH_LOAD_TRACE=1',sys.executable,HARNESS,tag,mode]
    print(f'SUBMIT {tag} arm={arm} mode={mode}',flush=True)
    p=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    out=p.stdout
    (E/f'{tag}.gpujob.log').write_text(out)
    time.sleep(.15)
    after=sorted((x for x in LOGDIR.glob('*-l62.log') if x.name not in before),key=lambda x:x.stat().st_mtime_ns)
    if after: (E/f'{tag}.gpujob-path.txt').write_text(str(after[-1])+'\n')
    print(out,end='' if out.endswith('\n') else '\n',flush=True)
    if p.returncode: raise SystemExit(f'gpujob failed for {tag}: rc={p.returncode}')
if __name__=='__main__':
    if len(sys.argv)<3: raise SystemExit('usage: submit.py TAG MODE [ARM] [REMOVE]')
    run(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'off',sys.argv[4] if len(sys.argv)>4 else '')
