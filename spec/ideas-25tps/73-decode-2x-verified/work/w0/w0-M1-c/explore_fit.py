#!/usr/bin/env python3
"""Explore model fits. wall/tok = F/tau + k*B*(1-c). k=(1-o)/R."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from extract import CONFIGS, aggregate
import numpy as np

PTS = []
for name, paths in CONFIGS.items():
    a = aggregate(paths)
    flagson = name in ("t9_BASE", "t9_TOK", "t4_B", "D23_A", "D23_B")
    PTS.append((name, a["tau"], a["mb_per_tok"], a["wall_per_tok"], a["tgs_med"], flagson))

def fit(c_on):
    X=[]; y=[]
    for name,tau,B,wall,tgs,on in PTS:
        c = c_on if on else 0.0
        X.append([1.0/tau, B*(1-c)])
        y.append(wall)
    X=np.array(X); y=np.array(y)
    coef,res,rank,sv=np.linalg.lstsq(X,y,rcond=None)
    F,k=coef
    return F,k

def predict(F,k,c_on):
    out={}
    for name,tau,B,wall,tgs,on in PTS:
        c=c_on if on else 0.0
        p=F/tau + k*B*(1-c)
        out[name]=(1000/p, tgs, (p-wall)/wall*100)
    return out

best=None
for c in np.arange(0,0.86,0.005):
    F,k=fit(c)
    pr=predict(F,k,c)
    err=max(abs(e) for _,_,e in pr.values())
    if best is None or err<best[0]:
        best=(err,c,F,k,pr)
err,c,F,k,pr=best
print(f"best c_on={c:.3f} F={F:.3f} ms/cyc k={k:.5f} ms/MB max|err|={err:.2f}%")
print(f"{'point':10s} {'actual':>7s} {'pred':>7s} {'err%':>7s}")
for n,(p,a,e) in pr.items():
    print(f"{n:10s} {a:7.2f} {p:7.2f} {e:+7.2f}")
