#!/usr/bin/env python3
import json, os, glob, statistics, numpy as np
from scipy.optimize import least_squares
E="/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence"
D23=os.path.expanduser("~/.kaplumba/dev/wt-72-d23/out/abab"); D30=os.path.expanduser("~/.kaplumba/dev/wt-72-d30/out-d30/ab")
CFG={}
for a in ["iso8300","shared9200","shared8100","shared7000","shared6000","shared4950"]:
    CFG["sweep_"+a]=sorted(glob.glob(f"{E}/t2/sweep/{a}_*/result.json"))
CFG['t9_BASE']=[f"{E}/t9/tenGB/BASE_1/result.json"]; CFG['t9_TOK']=[f"{E}/t9/tenGB/TOK_1/result.json"]
CFG['t4_A']=sorted(glob.glob(f"{E}/t4/cache/A_*/result.json")); CFG['t4_B']=sorted(glob.glob(f"{E}/t4/cache/B_*/result.json"))
for k in ['A','B']: CFG['d23_'+k]=sorted(glob.glob(f"{D23}/{k}_*/result.json")); CFG['d30_'+k]=sorted(glob.glob(f"{D30}/{k}_*/result.json"))
FLAGS={c:0 for c in CFG}
for c in ['t9_BASE','t9_TOK','t4_B','d23_A','d23_B']: FLAGS[c]=1  # shipped binary w/ READ_CACHE

def gv(sd,k):return sd.get(k,0)
rows=[]
for c,paths in CFG.items():
    acc={k:0 for k in ['srh','routed','tok','bat','rb','wall']}; tgs=[]
    for p in paths:
        d=json.load(open(p))
        for st in d['steps']:
            sd=st['status_delta']
            acc['srh']+=gv(sd,'streamed_experts.decode.source_ready_hits')
            acc['routed']+=gv(sd,'streamed_experts.decode.routed')
            acc['tok']+=st['usage']['completion_tokens']
            acc['bat']+=gv(sd,'scheduler.decode_batches')
            acc['rb']+=gv(sd,'streamed_experts.decode.read_bytes')
            acc['wall']+=gv(sd,'model_timing.decode.total_wall_ms')
            if 'tgs' in st: tgs.append(st['tgs'])
    rows.append(dict(c=c, tau=acc['tok']/acc['bat'], B=acc['rb']/acc['bat']/1e6,
                     W=acc['wall']/acc['bat'], fraw=acc['srh']/acc['routed'],
                     flag=FLAGS[c], tgs=statistics.median(tgs)))
import statistics
R=4.2
# Model: wall = g*tau + (1-o)*(1 - cfit*fraw*flag)*B/R
def predict(p,row):
    g,o,cf=p
    f=min(0.95,cf*row['fraw']) if row['flag'] else 0.0
    return g*row['tau']+(1-o)*(1-f)*row['B']/R
def resid(p): return np.array([predict(p,r)-r['W'] for r in rows])
sol=least_squares(resid,[14,0.15,1.5],bounds=([0,-1,0],[100,0.95,10]))
g,o,cf=sol.x
print(f"g={g:.3f} o={o:.3f} cfit={cf:.3f} R={R}")
mx=0
for r in rows:
    pr=predict(sol.x,r); e=(pr-r['W'])/r['W']*100; mx=max(mx,abs(e))
    print(f"  {r['c']:18s} fraw={r['fraw']:.3f} f={min(.95,cf*r['fraw']) if r['flag'] else 0:.3f} W={r['W']:7.1f} pred={pr:7.1f} err={e:+6.1f}%")
print("maxerr",round(mx,2))
