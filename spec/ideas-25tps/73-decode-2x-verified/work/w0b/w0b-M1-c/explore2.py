#!/usr/bin/env python3
"""Refined exploration: constrain o>=0, fit to published medians, compute LOO."""
import json, statistics, numpy as np
from scipy.optimize import least_squares
D = json.load(open("extracted.json"))
FLAGS_ON = {"t9BASE", "t9TOK", "t4B", "d23A", "d23B"}
R = 4.84  # MB/ms DERIVED from flags-off sweep fit (FACTS.md:20-21)

PTS=[]
for k,rs in D.items():
    m=lambda f: statistics.mean(s[f] for s in rs)
    PTS.append(dict(k=k, flags=k in FLAGS_ON, tau=m("tau"), x=m("mb_tok"),
        p=m("srh_per_read"), wall_tok=m("wall_ms_tok"),
        tps_agg=m("tgs_med") and 1000/m("wall_ms_tok"), tps_pub=m("tgs_med")))
p0=statistics.mean(p['p'] for p in PTS if not p['flags'])
for p in PTS: p['B']=p['x']*p['tau']

def predict(p,G,o,c):
    f=c*(p['p']-p0) if p['flags'] else 0.0
    f=max(0.0,min(f,0.98))
    return G+(1-o)*p['B']*(1-f)/R, f

def dofit(pts, target, fix_o=None):
    def resid(par):
        G,c = par[0],par[-1]
        o = fix_o if fix_o is not None else par[1]
        out=[]
        for p in pts:
            w,_=predict(p,G,o,c)
            out.append((w-1000*p['tau']/p[target])/(1000*p['tau']/p[target]))
        return out
    if fix_o is None:
        best=None
        for G0 in [20,30,40,60]:
            for c0 in [1,2,3]:
                r=least_squares(resid,[G0,0.0,c0],bounds=([0,0,0],[200,0.99,50]))
                if best is None or np.max(np.abs(r.fun))<np.max(np.abs(best.fun)): best=r
        return best.x  # G,o,c
    else:
        best=None
        for G0 in [20,30,40,60]:
            for c0 in [1,2,3]:
                r=least_squares(resid,[G0,c0],bounds=([0,0],[200,50]))
                if best is None or np.max(np.abs(r.fun))<np.max(np.abs(best.fun)): best=r
        return (best.x[0], fix_o, best.x[1])

def report(par, target="tps_pub", label=""):
    G,o,c=par
    print(f"\n### {label}: G={G:.3f} o={o:.4f} c={c:.3f} p0={p0:.4f} R={R}")
    mx=0
    for p in PTS:
        w,f=predict(p,G,o,c); pr=1000*p['tau']/w
        e_pub=100*(pr-p['tps_pub'])/p['tps_pub']; e_agg=100*(pr-p['tps_agg'])/p['tps_agg']
        mx=max(mx,abs(e_pub))
        print(f"  {p['k']:11s} f={f:.3f} pred={pr:6.3f} pub={p['tps_pub']:6.3f}({e_pub:+5.2f}%) "
              f"agg={p['tps_agg']:6.3f}({e_agg:+5.2f}%)")
    print(f"  max|err vs pub| = {mx:.2f}%")
    return mx

print("p0 =",round(p0,4))
for target in ["tps_pub","tps_agg"]:
    par=dofit(PTS,target)
    report(par,label=f"fit target={target}, o free>=0")
    par0=dofit(PTS,target,fix_o=0.0)
    report(par0,label=f"fit target={target}, o FIXED 0")

# LOO on best config: target tps_pub, o fixed 0
par0=dofit(PTS,"tps_pub",fix_o=0.0)
print(f"\n### LOO (o fixed 0, target pub), base par={par0}")
mx=0
for i,hold in enumerate(PTS):
    tr=[p for j,p in enumerate(PTS) if j!=i]
    pp=dofit(tr,"tps_pub",fix_o=0.0)
    w,f=predict(hold,*pp); pr=1000*hold['tau']/w
    e=100*(pr-hold['tps_pub'])/hold['tps_pub']; mx=max(mx,abs(e))
    print(f"  hold {hold['k']:11s} G={pp[0]:.2f} c={pp[2]:.3f} pred={pr:6.3f} pub={hold['tps_pub']:6.3f} err={e:+5.2f}%")
print("  max|LOO|=",round(mx,2),"%")
