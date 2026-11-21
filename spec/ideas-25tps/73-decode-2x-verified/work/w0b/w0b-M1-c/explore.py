#!/usr/bin/env python3
"""Exploration: which page-cache proxy + model form fits all 14 points?"""
import json, statistics, numpy as np
from scipy.optimize import least_squares

D = json.load(open("extracted.json"))

# flags classification, independently verified from binary/source:
# D30 custom build lacks SPLASH_EXPERT_READ_CACHE handler -> flags effectively OFF.
FLAGS_ON = {"t9BASE", "t9TOK", "t4B", "d23A", "d23B"}

def rep_mean(key, fld):
    return statistics.mean(s[fld] for s in D[key])

PTS = []
for k, rs in D.items():
    tau = rep_mean(k, "tau")
    x = rep_mean(k, "mb_tok")
    p = rep_mean(k, "srh_per_read")       # source_ready_hits / read  (MEASURED)
    wall_tok = rep_mean(k, "wall_ms_tok") # model_timing.decode.total_wall_ms / tokens
    B = x * tau                            # MB per cycle
    wall_cyc = wall_tok * tau              # ms per cycle (counter)
    tps_agg = 1000.0 / wall_tok            # aggregate tok/s (counter)
    tps_pub = rep_mean(k, "tgs_med")       # published median tok/s
    PTS.append(dict(k=k, flags=k in FLAGS_ON, tau=tau, x=x, p=p, B=B,
                    wall_tok=wall_tok, wall_cyc=wall_cyc,
                    tps_agg=tps_agg, tps_pub=tps_pub))
for p in PTS:
    print(f"{p['k']:11s} fl={int(p['flags'])} tau={p['tau']:.3f} x={p['x']:6.1f} "
          f"p={p['p']:.3f} B={p['B']:6.1f} wall_cyc={p['wall_cyc']:7.2f} "
          f"tps_agg={p['tps_agg']:.3f} tps_pub={p['tps_pub']:.3f}")

# measured flags-off baseline of p
p0 = statistics.mean(p['p'] for p in PTS if not p['flags'])
print("\np0 (flags-off SRH/read mean) =", round(p0, 4))

R = 4.84  # GB/s = MB/ms, DERIVED from flags-off sweep (FACTS.md:20-21)

def predict(pp, G, ks, c, mode="sub"):
    if mode == "sub":
        f = max(0.0, c * (pp['p'] - p0)) if pp['flags'] else 0.0
    elif mode == "raw":
        f = max(0.0, c * pp['p']) if pp['flags'] else 0.0
    elif mode == "fb":
        f = max(0.0, c * pp['fb']) if pp['flags'] else 0.0
    return G + ks * pp['B'] * (1 - f), f

def fit(mode, target):
    y = np.array([p[target] for p in PTS])
    tau = np.array([p['tau'] for p in PTS]); B = np.array([p['B'] for p in PTS])
    def resid(par):
        G, ks, c = par
        pred = []
        for p in PTS:
            w, _ = predict(p, G, ks, c, mode)
            pred.append(w)
        pred = np.array(pred)
        if target == "wall_cyc":
            return (pred - y) / y
        return (1000*tau/pred - y) / y
    best = None
    for G0 in [20, 30, 40, 50, 60]:
        for c0 in [1.0, 2.0, 3.0, 5.0]:
            try:
                r = least_squares(resid, [G0, 0.15, c0], bounds=([0,0.001,0],[200,1.0,50]))
                if best is None or np.max(np.abs(r.fun)) < np.max(np.abs(best.fun)):
                    best = r
            except Exception as e:
                pass
    G, ks, c = best.x
    errs = []
    for p in PTS:
        w, f = predict(p, G, ks, c, mode)
        ep = 100*(1000*p['tau']/w - p['tps_agg'])/p['tps_agg']
        errs.append((p['k'], f, 1000*p['tau']/w, p['tps_agg'], p['tps_pub'], ep))
    print(f"\nMODE={mode} target={target}  G={G:.3f} ks={ks:.5f} o={1-ks*R:.3f} c={c:.3f} "
          f"maxerr_agg={max(abs(e[5]) for e in errs):.2f}%")
    for e in errs:
        print(f"   {e[0]:11s} f={e[1]:.3f} pred={e[2]:.3f} agg={e[3]:.3f} pub={e[4]:.3f} err={e[5]:+.2f}%")
    return best

for mode in ["sub", "raw"]:
    for target in ["wall_cyc", "tps_agg"]:
        fit(mode, target)
