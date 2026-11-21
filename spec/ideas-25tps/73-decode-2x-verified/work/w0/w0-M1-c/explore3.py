#!/usr/bin/env python3
"""Lock cache-fraction constants from measurement; fit only F and k."""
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
                    tgs=a["tgs_med"],on=flagson,fb=fb,cyc=a["cycle_ms"]))

FB0=2.34   # MEASURED: upper end of t4 flags-OFF Cached Files range 1.82-2.34 GB (69ni:102-121)
SCALE=0.5  # calibrated from t4 A/B: flags-on fb~3.8 gives c~0.20 (see report)
def cfrac(p):
    if not p["on"]: return 0.0
    return min(0.95, SCALE*max(0.0,p["fb"]-FB0)/p["fb"])

X=np.array([[1/p["tau"], p["B"]*(1-cfrac(p))] for p in PTS])
y=np.array([p["wall"] for p in PTS])
F,k=np.linalg.lstsq(X,y,rcond=None)[0]
print(f"F={F:.3f} ms/cycle k={k:.5f} ms/MB (implied 1/k={1/k:.2f} GB/s)")
mx=0
for p in PTS:
    pred=F/p["tau"]+k*p["B"]*(1-cfrac(p))
    e=(pred-p["wall"])/p["wall"]*100
    mx=max(mx,abs(e))
    print(f"{p['name']:10s} fb={p['fb']:.2f} c={cfrac(p):.3f} tau={p['tau']:.3f} "
          f"act={p['tgs']:.2f} pred={1000/pred:.2f} err={e:+.2f}%")
print(f"MAX ABS ERR = {mx:.2f}%")
