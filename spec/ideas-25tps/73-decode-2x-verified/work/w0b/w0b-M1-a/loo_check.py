#!/usr/bin/env python3
import numpy as np
from scipy.optimize import minimize
exec(open("proto4.py").read().split("def search")[0])  # rows
R=4.2
def predict(p,r):
    g,o,cf=p; f=min(.98,cf*r['f_raw']) if r['flag'] else 0
    return g*r['tau']+(1-o)*(1-f)*r['B']/R
def mm(train):
    def obj(p): return max(abs(predict(p,r)-r['W'])/r['W']*100 for r in train)
    best=None
    for st in [[16,.12,1.5],[14,.1,1.35],[18,.2,1.6],[12,0,1.3]]:
        s=minimize(obj,st,method='Nelder-Mead',options={'maxiter':20000,'xatol':1e-9,'fatol':1e-9})
        if best is None or s.fun<best.fun:best=s
    return best.x
print("LOO errors (fit on 13, predict held-out):")
worst=0
for i,r in enumerate(rows):
    tr=[x for j,x in enumerate(rows) if j!=i]
    p=mm(tr); pr=predict(p,r); e=(pr-r['W'])/r['W']*100; worst=max(worst,abs(e))
    print(f"  {r['c']:18s} W={r['W']:7.1f} pred={pr:7.1f} LOOerr={e:+6.2f}%  (g={p[0]:.1f} o={p[1]:.3f} cf={p[2]:.3f})")
print("worst LOO",round(worst,2),"%")
