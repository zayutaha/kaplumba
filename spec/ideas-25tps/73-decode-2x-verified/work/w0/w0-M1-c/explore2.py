#!/usr/bin/env python3
"""Try per-config cache fraction derived from measured steady file_backed_bytes."""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(__file__))
from extract import CONFIGS, aggregate
import numpy as np

# steady file_backed GB: median of sysm file_backed_bytes over last third of snapshots
def steady_fb(path):
    d=json.load(open(path))
    fbs=[x.get("file_backed_bytes") for x in d.get("sysm",[]) if isinstance(x,dict) and x.get("file_backed_bytes")]
    if not fbs: return None
    return statistics.median(fbs[-len(fbs)//3:])/1e9

PTS=[]
for name,paths in CONFIGS.items():
    a=aggregate(paths)
    fbs=[steady_fb(p) for p in paths]
    fb=statistics.median([x for x in fbs if x is not None])
    flagson = name in ("t9_BASE","t9_TOK","t4_B","D23_A","D23_B")
    PTS.append(dict(name=name,tau=a["tau"],B=a["mb_per_tok"],wall=a["wall_per_tok"],
                    tgs=a["tgs_med"],on=flagson,fb=fb))

# c = scale*max(0, fb - fb0)/fb  (fraction grows with file-backed bytes above a floor)
# grid over baseline fb0 and scale, fit F,k linearly for each.
best=None
for fb0 in np.arange(0.0,4.01,0.2):
  for scale in np.arange(0,3.01,0.05):
    X=[];y=[]
    for p in PTS:
        c=scale*max(0.0,p["fb"]-fb0)/p["fb"] if p["on"] else 0.0
        c=min(c,0.95)
        X.append([1/p["tau"], p["B"]*(1-c)]); y.append(p["wall"])
    X=np.array(X);y=np.array(y)
    F,k=np.linalg.lstsq(X,y,rcond=None)[0]
    err=0
    for p in PTS:
        c=scale*max(0.0,p["fb"]-fb0)/p["fb"] if p["on"] else 0.0
        c=min(c,0.95)
        pred=F/p["tau"]+k*p["B"]*(1-c)
        err=max(err,abs(pred-p["wall"])/p["wall"]*100)
    if best is None or err<best[0]:
        best=(err,fb0,scale,F,k)
print("best maxerr=%.2f%% fb0=%.2f scale=%.2f F=%.2f k=%.5f"%best)
err,fb0,scale,F,k=best
for p in PTS:
    c=scale*max(0.0,p["fb"]-fb0)/p["fb"] if p["on"] else 0.0
    c=min(c,0.95)
    pred=F/p["tau"]+k*p["B"]*(1-c)
    print(f"{p['name']:10s} fb={p['fb']:.2f} c={c:.2f} act={p['tgs']:.2f} pred={1000/pred:.2f} err={(pred-p['wall'])/p['wall']*100:+.2f}%")
