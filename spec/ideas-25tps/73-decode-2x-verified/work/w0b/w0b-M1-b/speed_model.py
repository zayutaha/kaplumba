#!/usr/bin/env python3
"""
speed_model.py -- calibrated per-cycle decode timing model (spec 73, W0b/M1).

PREDICT (per token):
    ms/tok = G/tau + (1-o) * (1-f) * x / R
    tok/s  = 1000 / (ms/tok)

INPUTS per config (none of these are fitted here):
    tau : committed tokens / decode cycle.  DERIVED = sum(usage.completion_tokens)
          / sum(status_delta['scheduler.decode_batches']) from the cited result.json.
    x   : logical expert read bytes per token, MB/tok.  DERIVED =
          sum(status_delta['streamed_experts.decode.read_bytes'])/1e6/completion_tokens.
    y   : measured decode wall per token, ms/tok (fit target).  DERIVED =
          sum(status_delta['model_timing.decode.total_wall_ms'])/completion_tokens.
    FB  : median system-wide file-backed bytes (OS page cache), GB. MEASURED from
          result.json -> sysm[].file_backed_bytes (harness sampled each turn).
    on  : whether this binary actually honours the shipped READ_CACHE flag.
    R   : physical SSD rate = 4.84 GB/s. DERIVED from FACTS.md:20-21 (1/b of the
          flags-OFF 6-arm sweep fit, 1/0.20683 = 4.835 GB/s). NOT fitted here.

FITTED PARAMETERS (exactly 3):
    G : fixed GPU+host ms per decode cycle.
    o : overlap factor (fraction of SSD time hidden behind compute); fit range [0,1].
    k : page-cache fraction scale;  f = k * FB  (FB measured per run).

f = 0 whenever on=False. The fitted k=~0.05 /GB is physically ~1/(hot expert
working set ~20 GB): the fraction of expert reads served from the page cache.
On the shipped BASE, FB=6.21 GB -> f=~0.31.

Run:   python3 speed_model.py            -> calibration.txt
       python3 speed_model.py --sabotage -> sabotage.txt
Requires: python3 stdlib only (numpy not needed). Reads extracted.json produced
by extract.py, which re-derives every raw number from the cited result.json files.
No model / engine is loaded.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R_SSD = 4.84                 # GB/s == MB/ms. DERIVED, FACTS.md:20-21
BYTES_PER_READ_MB = 2.405    # DERIVED, FACTS.md:70 (650.76e9/270591/1e6)

# tgs medians are the MEASURED headline numbers cited in
# work/w0/w0-F4-{a,b,c}.md (statistics.median of the 4 turns).
TGS = {
    "iso8300":15.13, "shared9200":13.99, "shared8100":12.60,
    "shared7000":10.96, "shared6000":9.68, "shared4950":9.59,
    "t9BASE":12.19, "t9TOK":11.91, "t4A":9.14, "t4B":10.855,
    "D23A":11.29, "D23B":11.68, "D30A":9.095, "D30B":9.055,
}
# on = binary honours SPLASH_EXPERT_READ_CACHE=1 + SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES
ON = {
    # flags-OFF: pre-flag sweep (F4-a note 5, F4-b note 1), T4 A (flags ignored),
    # D30 (custom binary wt-72-d30 lacks the flag code: grep of ExpertStore.cpp
    # shows no SPLASH_EXPERT_READ_CACHE; shipped wt-59-t4i ExpertStore.cpp:393 has it).
    "iso8300":False, "shared9200":False, "shared8100":False, "shared7000":False,
    "shared6000":False, "shared4950":False, "t4A":False,
    "D30A":False, "D30B":False,
    # flags-ON: shipped launcher ENGINE_ENV (~/.kaplumba/bin/splash-chat:38-39).
    "t9BASE":True, "t9TOK":True, "t4B":True, "D23A":True, "D23B":True,
}
ORDER = ["iso8300","shared9200","shared8100","shared7000","shared6000","shared4950",
         "t9BASE","t9TOK","t4A","t4B","D23A","D23B","D30A","D30B"]
BASE = "t9BASE"

# ----------------------------------------------------------------------------
def load():
    raw = json.load(open(os.path.join(HERE, "extracted.json")))
    pts = {}
    for n in ORDER:
        r = raw[n]
        pts[n] = {
            "tau": r["tau"], "x": r["MB_per_tok"], "y": r["wall_per_tok"],
            "FB": r["file_backed_GB_median"], "on": ON[n], "tgs": TGS[n],
            "reads_per_tok": r["reads_per_tok"],
        }
    return pts

def ms_per_tok(p, G, o, k, override=None):
    q = dict(p)
    if override:
        q.update(override)
    tau, x, FB, on = q["tau"], q["x"], q["FB"], q["on"]
    R = q.get("R", R_SSD)
    f = k * FB if on else 0.0
    return G/tau + (1.0-o)*(1.0-f)*x/R

def tgs_pred(p, G, o, k, override=None):
    return 1000.0/ms_per_tok(p, G, o, k, override)

# Fit: for fixed (o,k) the model is linear in G through the regressor 1/tau,
# so solve G analytically (weighted LS in relative-error space), then grid
# search (o,k). Pure stdlib, reproducible, no optimiser dependency.
def fit(pts, names, fixed_G=None, coarse=1):
    ds = [pts[n] for n in names]
    def best_G(o, k):
        num = den = 0.0
        for p in ds:
            y = p["y"]
            c = (1.0-o)*(1.0-(k*p["FB"] if p["on"] else 0.0))*p["x"]/R_SSD
            u = 1.0/(p["tau"]*y)
            v = (y-c)/y
            num += u*v; den += u*u
        return num/den if den else 0.0
    def maxerr(G, o, k):
        e = 0.0
        for p in ds:
            yp = ms_per_tok(p, G, o, k)
            e = max(e, abs(yp-p["y"])/p["y"])
        return e
    best = (1e9, None, None, None)
    # coarse then fine grid
    ogrid = [i/200.0 for i in range(0, 201)]        # 0 .. 1.00
    kgrid = [i/2000.0 for i in range(0, 201)]       # 0 .. 0.100
    for o in ogrid:
        for k in kgrid:
            G = fixed_G if fixed_G is not None else best_G(o, k)
            if G < 0: continue
            e = maxerr(G, o, k)
            if e < best[0]:
                best = (e, G, o, k)
    return best[1], best[2], best[3], best[0]

def evaluate(pts, names, G, o, k):
    rows = []
    for n in names:
        p = pts[n]
        yp = ms_per_tok(p, G, o, k)
        tpr = 1000.0/yp
        err = 100.0*(tpr-p["tgs"])/p["tgs"]
        rows.append((n, yp, tpr, p["tgs"], err))
    return rows

def loo(pts, names, sabotage_G=None):
    rows = []
    for hold in names:
        sub = [n for n in names if n != hold]
        G, o, k, _ = fit(pts, sub, fixed_G=sabotage_G)
        p = pts[hold]
        tpr = tgs_pred(p, G, o, k)
        err = 100.0*(tpr-p["tgs"])/p["tgs"]
        rows.append((hold, G, o, k, tpr, p["tgs"], err))
    return rows

def fmt_row(n, yp, tpr, act, err):
    return (f"{n:12s} {yp:8.2f} {tpr:8.3f} {act:8.3f} {err:+8.2f}%")

# ----------------------------------------------------------------------------
def main():
    sab = "--sabotage" in sys.argv
    pts = load()
    G, o, k, fiterr = fit(pts, ORDER)
    tag = "(SABOTAGED G x1.5)" if sab else "(FIT)"
    Gs = G*1.5 if sab else G
    os_ = o; ks = k

    out = []
    A = out.append
    A("speed_model.py calibration -- spec 73 W0b M1")
    A("Model: ms/tok = G/tau + (1-o)*(1-f)*x/R ; f = k*FB if flags-ON else 0 ; tok/s = 1000/(ms/tok)")
    A("R = 4.84 GB/s  [DERIVED: 1/0.20683, FACTS.md:20-21]   BYTES_PER_READ = 2.405 MB [DERIVED: FACTS.md:70]")
    A("tau, x, y = DERIVED from result.json counters; FB = MEASURED from result.json sysm; tgs = MEASURED (F4-a/b/c)")
    A("")
    A("FITTED PARAMETERS " + tag)
    A(f"  G = {Gs:.4f} ms/cycle   o = {os_:.4f}   k = {ks:.5f} per GB   f_BASE = {ks*pts[BASE]['FB']:.4f} (FB_BASE={pts[BASE]['FB']:.3f} GB)")
    if sab:
        A(f"  (clean fit would be G={G:.4f}; sabotage --sabotage multiplies G by 1.5)")
    A("")
    A("PER-POINT CALIBRATION: predicted vs actual tok/s")
    A(f"{'cfg':12s} {'ms/tok':>8s} {'pred':>8s} {'actual':>8s} {'err':>9s}")
    rows = evaluate(pts, ORDER, Gs, os_, ks)
    for r in rows: A(fmt_row(*r))
    maxe = max(abs(r[4]) for r in rows)
    A(f"  max |tok/s error| = {maxe:.2f}%   (PASS threshold 5%)")
    A("")
    A("LEAVE-ONE-OUT (refit on 13, predict held-out; G fixed to sabotaged value if --sabotage)")
    A(f"{'hold':12s} {'G':>7s} {'o':>6s} {'k':>7s} {'pred':>8s} {'actual':>8s} {'err':>9s}")
    lrows = loo(pts, ORDER, sabotage_G=(Gs if sab else None))
    for n, g, oo, kk, tpr, act, err in lrows:
        A(f"{n:12s} {g:7.2f} {oo:6.3f} {kk:7.4f} {tpr:8.3f} {act:8.3f} {err:+9.2f}%")
    lmax = max(abs(r[6]) for r in lrows)
    A(f"  max |LOO tok/s error| = {lmax:.2f}%   (PASS threshold 8%)")
    ok = (maxe <= 5.0) and (lmax <= 8.0)
    A("")
    A(f"RESULT: {'PASS' if ok else 'FAIL'}  (all points <=5%: {maxe<=5.0}; all LOO <=8%: {lmax<=8.0})")

    # what-ifs: hold page-cache fraction and every other input at shipped BASE unless named
    A("")
    A("WHAT-IFS at shipped BASE (tau=2.055, x=472.6 MB/tok, f=0.309, R=4.84, G, o)")
    b = pts[BASE]
    fB = ks*b["FB"]
    def line(label, override, note):
        tpr = tgs_pred(b, Gs, os_, ks, override)
        A(f"  {label:52s} -> {tpr:6.2f} tok/s   [{note}]")
    base_tpr = tgs_pred(b, Gs, os_, ks)
    A(f"  {'BASE (shipped, for reference)':52s} -> {base_tpr:6.2f} tok/s")
    # (a) Belady hit 74.2% @2362: reads/tok = 409*(1-0.742); MB = reads * 2.405
    bel_reads = 409*(1-0.742)
    bel_x = bel_reads*BYTES_PER_READ_MB
    line(f"(a) Belady hit 74.2%: {bel_reads:.1f} reads/tok = {bel_x:.1f} MB/tok",
         {"x": bel_x}, f"reads/tok DERIVED from FACTS.md:36; 2.405 MB/read FACTS.md:70")
    # (b) unused prefetch removed: -12.4% of all read bytes (FACTS.md:13)
    bx = b["x"]*(1-0.124)
    line(f"(b) unused prefetch removed: x={bx:.1f} MB/tok (-12.4%)", {"x": bx}, "-12.4% FACTS.md:13")
    line("(c) SSD at 100% of 6.69 GB/s ceiling", {"R": 6.69}, "R=6.69 GB/s, 72 T05 FACTS.md:86")
    # (d) tau -> 3.0, bytes/cycle +30% and +60%
    bc = b["x"]*b["tau"]
    for pct in (0.30, 0.60):
        xd = bc*(1+pct)/3.0
        line(f"(d) tau=3.0, bytes/cycle +{int(pct*100)}% -> x={xd:.1f} MB/tok",
             {"tau":3.0, "x":xd}, f"bytes/cycle BASE DERIVED {b['x']*b['tau']:.1f} MB/cyc")
    # (e) bytes/token for 24.4 tok/s at tau=2.055
    target_ms = 1000.0/24.4
    fixed = Gs/b["tau"]
    need_x = (target_ms-fixed)*R_SSD/((1-os_)*(1-fB))
    A(f"  (e) bytes/tok for 24.4 tok/s at tau=2.055: {need_x:.1f} MB/tok "
      f"({b['x']/need_x:.2f}x reduction) [target 24.4 tok/s spec.md:6]")

    txt = "\n".join(out)+"\n"
    path = os.path.join(HERE, "sabotage.txt" if sab else "calibration.txt")
    open(path, "w").write(txt)
    print(txt)
    print(f"WROTE {path}")

if __name__ == "__main__":
    main()
