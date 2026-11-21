#!/usr/bin/env python3
import numpy as np
from scipy.optimize import minimize
exec(open("proto4.py").read().split("def search")[0])  # rows
R=4.2
HEAD={'sweep_iso8300':15.13,'sweep_shared9200':13.99,'sweep_shared8100':12.60,'sweep_shared7000':10.96,
 'sweep_shared6000':9.68,'sweep_shared4950':9.59,'t9_BASE':12.19,'t9_TOK':11.91,'t4_A':9.14,'t4_B':10.855,
 'd23_A':11.29,'d23_B':11.68,'d30_A':9.095,'d30_B':9.055}
def predict(p,r):
    g,o,cf=p; f=min(.98,cf*r['f_raw']) if r['flag'] else 0
    return g*r['tau']+(1-o)*(1-f)*r['B']/R
def obj(p):return max(abs(predict(p,r)-r['W'])/r['W']*100 for r in rows)
best=None
for st in [[16,.12,1.5],[14,.1,1.35],[18,.2,1.6]]:
    s=minimize(obj,st,method='Nelder-Mead',options={'maxiter':20000,'xatol':1e-9,'fatol':1e-9})
    if best is None or s.fun<best.fun:best=s
p=best.x
print("params g=%.4f o=%.4f cfit=%.4f maxWerr=%.2f%%"%(*p,best.fun))
print("config\tactual_tgs\tpred_tgs\terr%")
mx=0
for r in rows:
    pr=1000*r['tau']/predict(p,r); ac=HEAD[r['c']]; e=(pr-ac)/ac*100; mx=max(mx,abs(e))
    print(f"{r['c']}\t{ac:.3f}\t{pr:.3f}\t{e:+.2f}%")
print("max tgs err",round(mx,2))
