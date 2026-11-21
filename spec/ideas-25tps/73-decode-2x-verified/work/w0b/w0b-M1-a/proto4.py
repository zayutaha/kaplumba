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
for c in ['t9_BASE','t9_TOK','t4_B','d23_A','d23_B']: FLAGS[c]=1
def gv(sd,k):return sd.get(k,0)
K=['srh','resident','routed','read','tok','bat','rb','wall']
rows=[]
for c,paths in CFG.items():
    a={k:0 for k in K}; tgs=[]
    for p in paths:
        d=json.load(open(p))
        for st in d['steps']:
            sd=st['status_delta']
            for k,src in [('srh','streamed_experts.decode.source_ready_hits'),('resident','streamed_experts.decode.resident_hits'),
                          ('routed','streamed_experts.decode.routed'),('read','streamed_experts.decode.read'),
                          ('rb','streamed_experts.decode.read_bytes')]: a[k]+=gv(sd,src)
            a['tok']+=st['usage']['completion_tokens']; a['bat']+=gv(sd,'scheduler.decode_batches')
            a['wall']+=gv(sd,'model_timing.decode.total_wall_ms')
            if 'tgs' in st: tgs.append(st['tgs'])
    rows.append(dict(c=c,tau=a['tok']/a['bat'],B=a['rb']/a['bat']/1e6,W=a['wall']/a['bat'],
        f_miss=a['srh']/(a['routed']-a['resident']), f_read=a['srh']/a['read'], f_raw=a['srh']/a['routed'],
        flag=FLAGS[c]))

def search(fkey, label):
    def predict(p,r,R):
        g,o,cf=p; f=min(0.98,cf*r[fkey]) if r['flag'] else 0.0
        return g*r['tau']+(1-o)*(1-f)*r['B']/R
    def fit(R):
        def resid(p): return np.array([predict(p,r,R)-r['W'] for r in rows])
        s=least_squares(resid,[12,0.1,1.0],bounds=([0,-2,0],[200,0.95,20]))
        return s.x,max(abs(predict(s.x,r,R)-r['W'])/r['W']*100 for r in rows)
    best=None
    for R in np.arange(3.2,5.61,0.1):
        p,mx=fit(R)
        if best is None or mx<best[0]:best=(mx,R,p)
    print(f"{label}: maxerr={best[0]:.2f}% R={best[1]:.2f} g={best[2][0]:.2f} o={best[2][1]:.3f} cfit={best[2][2]:.3f}")
    for r in rows:
        f=min(.98,best[2][2]*r[fkey]) if r['flag'] else 0
        print(f"   {r['c']:18s} {fkey}={r[fkey]:.3f} f={f:.3f}")
for kk,ll in [('f_miss','f=srh/(routed-resident)'),('f_read','f=srh/read'),('f_raw','f=srh/routed')]:
    search(kk,ll)
