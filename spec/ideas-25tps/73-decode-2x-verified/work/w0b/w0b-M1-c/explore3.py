#!/usr/bin/env python3
"""Fit against the exact published headline medians (the assignment's calibration points)."""
import json, statistics, numpy as np
from scipy.optimize import least_squares
D=json.load(open("extracted.json"))
FLAGS_ON={"t9BASE","t9TOK","t4B","d23A","d23B"}
R=4.84
# exact published headline medians (F4-a/b/c, FACTS.md)
ACT={"iso8300":15.13,"shared9200":13.99,"shared8100":12.60,"shared7000":10.96,
     "shared6000":9.68,"shared4950":9.59,"t9BASE":12.19,"t9TOK":11.91,
     "t4A":9.14,"t4B":10.855,"d23A":11.29,"d23B":11.68,"d30A":9.095,"d30B":9.055}
PTS=[]
for k,rs in D.items():
    m=lambda f: statistics.mean(s[f] for s in rs)
    PTS.append(dict(k=k,flags=k in FLAGS_ON,tau=m("tau"),x=m("mb_tok"),
                    p=m("srh_per_read"),act=ACT[k],
                    agg=1000/m("wall_ms_tok")))
p0=statistics.mean(p['p'] for p in PTS if not p['flags'])
for p in PTS:p['B']=p['x']*p['tau']

def predict(p,G,o,c):
    f=max(0,min(c*(p['p']-p0),0.98)) if p['flags'] else 0.0
    return G+(1-o)*p['B']*(1-f)/R,f

def fit(pts,fix_o=0.0):
    def resid(par):
        G,c=par
        return [( (G+(1-fix_o)*p['B']*(1-max(0,min(c*(p['p']-p0),0.98)))/R if p['flags']
                    else G+(1-fix_o)*p['B']/R ) - 1000*p['tau']/p['act']) / (1000*p['tau']/p['act']) for p in pts]
    best=None
    for g0 in [20,30,40,60]:
        for c0 in [1,2,3]:
            r=least_squares(resid,[g0,c0],bounds=([0,0],[200,50]))
            if best is None or np.max(np.abs(r.fun))<np.max(np.abs(best.fun)):best=r
    return best.x[0],fix_o,best.x[1]

par=fit(PTS)
print("FIT par:",par,"p0:",round(p0,4))
mx=0
for p in PTS:
    w,f=predict(p,*par);pr=1000*p['tau']/w
    e=100*(pr-p['act'])/p['act'];mx=max(mx,abs(e))
    print(f"  {p['k']:11s} f={f:.3f} B={p['B']:6.1f} pred={pr:6.3f} act={p['act']:6.3f} err={e:+5.2f}%  agg={p['agg']:6.3f}")
print("max in-sample err:",round(mx,2),"%")
print("\nLOO:")
mxl=0
for i,h in enumerate(PTS):
    pp=fit([p for j,p in enumerate(PTS) if j!=i])
    w,f=predict(h,*pp);pr=1000*h['tau']/w
    e=100*(pr-h['act'])/h['act'];mxl=max(mxl,abs(e))
    print(f"  hold {h['k']:11s} G={pp[0]:.2f} c={pp[2]:.3f} pred={pr:6.3f} act={h['act']:6.3f} err={e:+5.2f}%")
print("max LOO:",round(mxl,2),"%")
# D23 delta detail
A=[p for p in PTS if p['k']=='d23A'][0];B=[p for p in PTS if p['k']=='d23B'][0]
wa,_=predict(A,*par);wb,_=predict(B,*par)
print(f"\nD23: pred A={1000*A['tau']/wa:.3f} B={1000*B['tau']/wb:.3f} d={1000*B['tau']/wb-1000*A['tau']/wa:+.3f}; "
      f"actual d={B['act']-A['act']:+.2f}; dx={B['x']-A['x']:+.1f} MB/tok; dtau={B['tau']-A['tau']:+.3f}; "
      f"dB={B['B']-A['B']:+.1f} MB/cyc")
