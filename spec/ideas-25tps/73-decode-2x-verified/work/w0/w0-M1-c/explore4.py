#!/usr/bin/env python3
"""Lock R=4.84 GB/s (measured flags-off effective), fit F and cache scale only."""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(__file__))
from extract import CONFIGS, aggregate
import numpy as np

def steady_fb(path):
    d=json.load(open(path))
    fbs=[x.get("file_backed_bytes") for x in d.get("sysm",[]) if isinstance(x,dict) and x.get("file_backed_bytes")]
    return statistics.median(fbs[-len(fbs)//3:])/1e9 if fbs else None

PTS=[]
for name,paths in CONFIGS.items():
    a=aggregate(paths)
    fb=statistics.median([x for x in (steady_fb(p) for p in paths) if x is not None])
    flagson = name in ("t9_BASE","t9_TOK","t4_B","D23_A","D23_B")
    PTS.append(dict(name=name,tau=a["tau"],B=a["mb_per_tok"],wall=a["wall_per_tok"],
                    tgs=a["tgs_med"],on=flagson,fb=fb))

R=4.84       # GB/s = MB/ms, MEASURED-derived flags-off effective rate (F4 fit, 1/b)
k=1.0/R      # overlap o=0 -> exposed byte price 0.20661 ms/MB
FB0=2.34     # MEASURED flags-off Cached Files upper end (69ni:102-121)

# grid search scale, fit F closed form
def cfrac(p, scale):
    return min(0.95, scale*max(0.0,p["fb"]-FB0)/p["fb"]) if p["on"] else 0.0
best=None
for scale in np.arange(0,1.201,0.005):
    X=np.array([[1/p["tau"]] for p in PTS])
    y=np.array([p["wall"]-k*p["B"]*(1-cfrac(p,scale)) for p in PTS])
    F=float(np.dot(X[:,0],y)/np.dot(X[:,0],X[:,0]))
    err=max(abs(F/p["tau"]+k*p["B"]*(1-cfrac(p,scale))-p["wall"])/p["wall"]*100 for p in PTS)
    if best is None or err<best[0]: best=(err,scale,F)
err,scale,F=best
print(f"R={R} k={k:.5f} FB0={FB0} -> fitted F={F:.3f} ms/cyc, scale={scale:.3f}, maxerr={err:.2f}%")
for p in PTS:
    c=cfrac(p,scale); pred=F/p["tau"]+k*p["B"]*(1-c)
    print(f"{p['name']:10s} c={c:.3f} act={p['tgs']:.2f} pred={1000/pred:.2f} err={(pred-p['wall'])/p['wall']*100:+.2f}%")
