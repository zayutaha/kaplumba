#!/usr/bin/env python3
"""Prototype fits to choose model structure. Not a deliverable."""
import json, numpy as np
from scipy.optimize import least_squares
D = json.load(open("extracted.json"))

# config means
pts = []
order = ["sweep_iso8300","sweep_shared9200","sweep_shared8100","sweep_shared7000",
         "sweep_shared6000","sweep_shared4950","t9_BASE","t9_TOK","t4_A","t4_B",
         "d23_A","d23_B","d30_A","d30_B"]
fon = {"sweep_iso8300":0,"sweep_shared9200":0,"sweep_shared8100":0,"sweep_shared7000":0,
       "sweep_shared6000":0,"sweep_shared4950":0,"t9_BASE":1,"t9_TOK":1,"t4_A":0,"t4_B":1,
       "d23_A":1,"d23_B":1,"d30_A":0,"d30_B":0}   # d30 binary lacks READ_CACHE
for c in order:
    rows = D[c]
    m = {k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}
    pts.append((c, m["tau"], m["B"], m["wall_cyc"], m["wall_tok"], m["mb_tok"], fon[c], m["tgs_med"]))

R = 4.2  # MEASURED flags-off achieved random-expert read rate (~4.0-4.25 GB/s)

# Model A: wall_cyc = g*tau + (1-o)*(1-f)*B/R
def predA(p, tau, B, f):
    g,o,fn = p
    ff = fn if f else 0.0
    return g*tau + (1-o)*(1-ff)*B/R
def residA(p):
    return np.array([predA(p,t,B,f)-W for (_,t,B,W,*_),f in zip(pts,[x[6] for x in pts])])

for R in [4.0,4.2,4.5,4.84,5.0]:
    def resid(p):
        g,o,fn=p
        return [g*t+(1-o)*(1-(fn if f else 0))*B/R - W for (_,t,B,W,*_),f in zip(pts,[x[6] for x in pts])]
    sol=least_squares(resid,[35,0.15,0.2],bounds=([0,-2,0],[200,1,0.99]))
    g,o,fn=sol.x
    errs=[(predA(sol.x,t,B,f)-W)/W*100 for (_,t,B,W,*_),f in zip(pts,[x[6] for x in pts])]
    print(f"R={R}: g={g:.2f} o={o:.3f} f_on={fn:.3f} maxerr={max(abs(e) for e in errs):.1f}%")
    if R==4.2:
        for (c,t,B,W,wt,mb,fl,tgs),e in zip(pts,errs):
            print(f"   {c:18s} tau={t:.3f} B={B:7.1f} Wmeas={W:7.1f} Wpred={predA(sol.x,t,B,fl):7.1f} err={e:+6.1f}%")
