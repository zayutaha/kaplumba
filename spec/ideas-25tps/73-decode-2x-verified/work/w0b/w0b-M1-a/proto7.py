#!/usr/bin/env python3
import numpy as np
from scipy.optimize import minimize
exec(open("proto4.py").read().split("def search")[0])  # rows (tau,B,W,f_raw,flag,c)
HEAD={'sweep_iso8300':15.13,'sweep_shared9200':13.99,'sweep_shared8100':12.60,'sweep_shared7000':10.96,
 'sweep_shared6000':9.68,'sweep_shared4950':9.59,'t9_BASE':12.19,'t9_TOK':11.91,'t4_A':9.14,'t4_B':10.855,
 'd23_A':11.29,'d23_B':11.68,'d30_A':9.095,'d30_B':9.055}
for r in rows:
    r['mb_tok']=r['B']/r['tau']
    r['wt_target']=1000/HEAD[r['c']]       # MEASURED headline -> wall/token
    r['tgs']=HEAD[r['c']]
R=4.2
def predict_tok(p,r):  # predicted wall ms/token
    g,o,cf=p; f=min(.98,cf*r['f_raw']) if r['flag'] else 0
    return g+(1-o)*(1-f)*r['mb_tok']/R
def predict_tgs(p,r): return 1000/predict_tok(p,r)
def obj(p): return max(abs(predict_tgs(p,r)-r['tgs'])/r['tgs']*100 for r in rows)
best=None
for st in [[16,.12,1.5],[14,.1,1.35],[18,.2,1.6],[12,0,1.3]]:
    s=minimize(obj,st,method='Nelder-Mead',options={'maxiter':40000,'xatol':1e-10,'fatol':1e-10})
    if best is None or s.fun<best.fun:best=s
p=best.x
print("params g=%.4f o=%.4f cfit=%.4f  maxerr=%.2f%%"%(*p,best.fun))
print("config\tactual\tpred\terr%")
for r in rows:
    pr=predict_tgs(p,r); e=(pr-r['tgs'])/r['tgs']*100
    print(f"{r['c']:18s} {r['tgs']:7.3f} {pr:7.3f} {e:+6.2f}%")
# LOO
print("\nLOO (fit on 13, headline target):")
worst=0
for i,r in enumerate(rows):
    tr=[x for j,x in enumerate(rows) if j!=i]
    def o2(p): return max(abs(predict_tgs(p,x)-x['tgs'])/x['tgs']*100 for x in tr)
    bb=None
    for st in [p,[14,.1,1.35],[18,.2,1.6]]:
        s=minimize(o2,st,method='Nelder-Mead',options={'maxiter':40000,'xatol':1e-10,'fatol':1e-10})
        if bb is None or s.fun<bb.fun:bb=s
    pr=predict_tgs(bb.x,r); e=(pr-r['tgs'])/r['tgs']*100; worst=max(worst,abs(e))
    print(f"  {r['c']:18s} LOOerr={e:+6.2f}%")
print("worst LOO",round(worst,2))
