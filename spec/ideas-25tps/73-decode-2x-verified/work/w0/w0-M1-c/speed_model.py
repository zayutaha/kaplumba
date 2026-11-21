#!/usr/bin/env python3
"""
speed_model.py — calibrated per-cycle decode speed model for spec 73 R2 (M1).

MODEL EQUATION (per committed token)
    wall_ms_per_token = F / tau + (1 - o) * B_per_token * (1 - c) / R
    tok_s             = 1000 / wall_ms_per_token

Equivalently per decode cycle (B_cycle = B_per_token * tau):
    cycle_ms = F + (1 - o) * B_cycle * (1 - c) / R
    tok_s    = 1000 * tau / cycle_ms

INPUTS (per config; all MEASURED from result.json unless noted)
    tau          committed tokens / decode cycle  = decode_output_tokens / decode_batches
    B_per_token  expert bytes read / token        = streamed_experts.decode.read_bytes / tokens
    c            fraction of bytes served from OS page cache (READ_CACHE flags):
                 c = 0 when flags OFF; when flags ON
                 c = CACHE_SCALE * max(0, file_backed_GB - FB0) / file_backed_GB
                 (file_backed_GB = steady sysm[].file_backed_bytes, MEASURED)
    R            SSD rate, MB/ms == GB/s.  R = 4.84 GB/s, the flags-off effective
                 random-read rate (1/b of the 6-arm sweep fit, w0-F4-a/fit.py).
                 The 6.69 GB/s T05 ceiling is used only in what-if (c).
    F            fixed GPU+host ms / cycle                    [FITTED]
    o            fraction of SSD time hidden behind compute    [FITTED, 0..1]
    CACHE_SCALE  scales file-backed GB into a hit fraction     [FITTED]

FITTED PARAMETERS: F, o, CACHE_SCALE (3, the maximum allowed).
Fixed constants from measurement: R (F4 fit), FB0 = 2.34 GB (flags-off Cached
Files upper end, 69 implementation_notes.md:102-121).

Sabotage: --sabotage multiplies F by 1.5 and re-checks PASS (must fail).
"""
import json, os, sys, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
# repo root is 6 levels above work/w0/w0-M1-c/
REPO = HERE.parents[5]
E69 = REPO / "spec/ideas-25tps/69-ten-gb-no-loss/evidence"
DEV = Path.home() / ".kaplumba/dev"
SW = E69 / "t2/sweep"; T9 = E69 / "t9/tenGB"; T4 = E69 / "t4/cache"
W23 = DEV / "wt-72-d23/out/abab"; W30 = DEV / "wt-72-d30/out-d30/ab"

# Fixed, measured constants ---------------------------------------------------
R_GBS   = 4.84    # MEASURED-derived: 1/b of flags-off 6-arm sweep fit (w0-F4-a/fit.py:23)
FB0_GB  = 2.34    # MEASURED: flags-off Cached Files upper end (69ni:102-121)

# Calibration points. `actual` tok/s are the MEASURED assignment targets:
#   sweep -> w0-F4-c.md:5-10; t9 -> FACTS.md:11 / assignment;
#   t4 -> 69ni:102-121; D23/D30 -> 72 tasks.md:17-19,30-33.
# `paths` are result.json files; tau/B/file-backed are derived from them.
PTS = [
    dict(name="iso8300",   actual=15.13, on=False, paths=[SW/f"iso8300_{i}/result.json" for i in (1,2)]),
    dict(name="shared9200",actual=13.99, on=False, paths=[SW/f"shared9200_{i}/result.json" for i in (1,2)]),
    dict(name="shared8100",actual=12.60, on=False, paths=[SW/f"shared8100_{i}/result.json" for i in (1,2)]),
    dict(name="shared7000",actual=10.96, on=False, paths=[SW/f"shared7000_{i}/result.json" for i in (1,2)]),
    dict(name="shared6000",actual=9.68,  on=False, paths=[SW/f"shared6000_{i}/result.json" for i in (1,2)]),
    dict(name="shared4950",actual=9.59,  on=False, paths=[SW/f"shared4950_{i}/result.json" for i in (1,2)]),
    dict(name="t9_BASE",   actual=12.19, on=True,  paths=[T9/"BASE_1/result.json"]),
    dict(name="t9_TOK",    actual=11.91, on=True,  paths=[T9/"TOK_1/result.json"]),
    dict(name="t4_A",      actual=9.14,  on=False, paths=[T4/f"A_{i}/result.json" for i in (1,2)]),
    dict(name="t4_B",      actual=10.855,on=True,  paths=[T4/f"B_{i}/result.json" for i in (1,2)]),
    dict(name="D23_A",     actual=11.29, on=True,  paths=[W23/f"A_{i}/result.json" for i in (1,2,3)]),
    dict(name="D23_B",     actual=11.68, on=True,  paths=[W23/f"B_{i}/result.json" for i in (1,2,3)]),
    dict(name="D30_A",     actual=9.095, on=False, paths=[W30/f"A_{i}/result.json" for i in (1,2,3)]),
    dict(name="D30_B",     actual=9.055, on=False, paths=[W30/f"B_{i}/result.json" for i in (1,2,3)]),
]

# ---- measurement extraction (read-only) ------------------------------------
def _g(d,k,default=0.0): return d.get(k,default)

def derive(path):
    d = json.load(open(path))
    sds = [s["status_delta"] for s in d["steps"]]
    S = lambda k: sum(_g(sd,k) for sd in sds)
    comp = S("metrics.decode_output_tokens")
    cyc  = S("scheduler.decode_batches")
    rb   = S("streamed_experts.decode.read_bytes")
    wall = S("model_timing.decode.total_wall_ms")
    fbs  = [x.get("file_backed_bytes") for x in d.get("sysm",[])
            if isinstance(x,dict) and x.get("file_backed_bytes")]
    fb_gb = statistics.median(fbs[-max(1,len(fbs)//3):])/1e9 if fbs else 0.0
    return dict(comp=comp, cyc=cyc, tau=comp/cyc, B=rb/comp/1e6,
                wall=wall/comp, fb_gb=fb_gb, logical_gbs=rb/wall/1e6)

def load_points():
    out=[]
    for p in PTS:
        reps=[derive(str(x)) for x in p["paths"]]
        tau = sum(r["tau"]*r["cyc"] for r in reps)/sum(r["cyc"] for r in reps)
        B   = sum(r["B"]*r["comp"] for r in reps)/sum(r["comp"] for r in reps)
        wall= sum(r["wall"]*r["comp"] for r in reps)/sum(r["comp"] for r in reps)
        fb  = statistics.median([r["fb_gb"] for r in reps])
        out.append(dict(name=p["name"], actual=p["actual"], on=p["on"],
                        tau=tau, B=B, wall=wall, fb=fb,
                        logical=rb_GBs(reps)))
    return out

def rb_GBs(reps):
    tot_b=sum(r["B"]*r["comp"] for r in reps); tot_w=sum(r["wall"]*r["comp"] for r in reps)
    return tot_b/tot_w

# ---- model ------------------------------------------------------------------
def cache_fraction(p, scale):
    return min(0.95, scale*max(0.0, p["fb"]-FB0_GB)/p["fb"]) if p["on"] else 0.0

def predict_tok_s(p, F, o, scale, R=R_GBS, tau=None, B=None, c=None):
    tau = p["tau"] if tau is None else tau
    B   = p["B"]   if B   is None else B
    c   = cache_fraction(p, scale) if c is None else c
    k = (1.0-o)/R
    wall = F/tau + k*B*(1.0-c)
    return 1000.0/wall

def fit(points, o_grid=(0.0,0.05,0.1,0.2,0.35,0.5)):
    """Grid o and CACHE_SCALE, closed-form least squares for F. Returns (F,o,scale)."""
    best=None
    for o in o_grid:
        k=(1.0-o)/R_GBS
        for scale in [i*0.005 for i in range(0,201)]:
            num=den=0.0
            for p in points:
                resid = p["wall"] - k*p["B"]*(1.0-cache_fraction(p,scale))
                invtau = 1.0/p["tau"]
                num += invtau*resid; den += invtau*invtau
            F = num/den if den else 0.0
            err = max(abs(predict_tok_s(p,F,o,scale)-p["actual"])/p["actual"]*100 for p in points)
            if best is None or err < best[0]:
                best=(err,F,o,scale)
    return best[1],best[2],best[3]

def table(points,F,o,scale):
    rows=[]
    for p in points:
        pred=predict_tok_s(p,F,o,scale)
        err=(pred-p["actual"])/p["actual"]*100
        rows.append((p["name"],p["actual"],pred,err))
    return rows

def loo(points,o_grid=(0.0,0.05,0.1,0.2,0.35,0.5)):
    rows=[]
    for i,p in enumerate(points):
        train=[q for j,q in enumerate(points) if j!=i]
        F,o,scale=fit(train,o_grid)
        pred=predict_tok_s(p,F,o,scale)
        rows.append((p["name"],p["actual"],pred,(pred-p["actual"])/p["actual"]*100))
    return rows

# ---- report -----------------------------------------------------------------
def main():
    sabotage = "--sabotage" in sys.argv
    pts = load_points()
    F,o,scale = fit(pts)
    if sabotage:
        F *= 1.5
    rows = table(pts,F,o,scale)
    lrows = loo(pts) if not sabotage else None
    out=[]
    A=out.append
    A("=== speed_model.py calibration (spec 73 R2 / M1) ===")
    A("MODEL: wall_ms/tok = F/tau + (1-o)*B*(1-c)/R ; tok_s=1000/wall_ms")
    A(f"FITTED PARAMETERS: F={F:.3f} ms/cycle, o={o:.3f}, CACHE_SCALE={scale:.3f}"
      + ("   <-- SABOTAGED F x1.5" if sabotage else ""))
    A(f"FIXED (measured): R={R_GBS} GB/s (1/b flags-off sweep fit), FB0={FB0_GB} GB (flags-off Cached Files)")
    if sabotage:
        A("(sabotage: LOO skipped; calibration re-checked with F x1.5)")
    A("")
    A(f"{'point':11s} {'tau':>6s} {'MB/tok':>7s} {'fb(GB)':>7s} {'c':>5s} "
      f"{'actual':>7s} {'pred':>7s} {'err%':>7s}  label")
    for (name,act,pred,err),p in zip(rows,pts):
        A(f"{name:11s} {p['tau']:6.3f} {p['B']:7.1f} {p['fb']:7.2f} {cache_fraction(p,scale):5.3f} "
          f"{act:7.3f} {pred:7.3f} {err:+7.2f}  MEASURED")
    A("")
    maxerr=max(abs(r[3]) for r in rows)
    A(f"MAX CALIBRATION |err| = {maxerr:.2f}%")
    if lrows is not None:
        A("")
        A("LEAVE-ONE-OUT (refit F,o,scale on other 13 points):")
        A(f"{'point':11s} {'actual':>7s} {'pred':>7s} {'LOO err%':>9s}")
        for name,act,pred,err in lrows:
            A(f"{name:11s} {act:7.3f} {pred:7.3f} {err:+9.2f}")
        maxloo=max(abs(r[3]) for r in lrows)
        A(f"MAX LOO |err| = {maxloo:.2f}%")
        passed = maxerr<=5.0 and maxloo<=8.0
    else:
        maxloo=float('nan')
        passed = maxerr<=5.0
    A("")
    A(f"PASS = {passed}  (require calibration <=5% and LOO <=8%)")
    A("")
    if not sabotage:
        A("=== WHAT-IFS (baseline t9_BASE: tau=2.055, B=472.6 MB/tok, c from fb=6.23 GB) ===")
        base = next(p for p in pts if p["name"]=="t9_BASE")
        def show(tag,tau,B,c,R=R_GBS):
            pred=predict_tok_s(base,F,o,scale,R=R,tau=tau,B=B,c=c)
            A(f"{tag:52s} -> {pred:6.2f} tok/s")
        cB=cache_fraction(base,scale)
        show("BASE (check)",base["tau"],base["B"],cB)
        # (a) Belady hit 74.2% at 2362 slots. FACTS.md:14,36:
        #     reads/token = 409*(1-hit); today 409*(1-0.520)=196.3, Belady 409*(1-0.742)=105.5
        reads_now=409.0*(1-0.520); reads_bel=409.0*(1-0.742)
        B_bel=base["B"]*reads_bel/reads_now
        show(f"(a) Belady 74.2% hit: reads/tok {reads_now:.1f}->{reads_bel:.1f}, B={B_bel:.1f} MB/tok",
             base["tau"],B_bel,cB)
        # (b) unused prefetch removed: -12.4% bytes (FACTS.md:13)
        B_b=base["B"]*(1-0.124)
        show("(b) unused prefetch removed (-12.4% bytes)",base["tau"],B_b,cB)
        # (c) SSD at 100% of 6.69 GB/s ceiling (FACTS.md:86)
        show("(c) SSD at 6.69 GB/s ceiling (R=6.69)",base["tau"],base["B"],cB,R=6.69)
        # (d) tau 2.055->3.0 with bytes/cycle +30%/+60%
        Bcyc=base["B"]*base["tau"]
        for pct in (0.30,0.60):
            Bc=Bcyc*(1+pct); Bper=Bc/3.0
            show(f"(d) tau=3.0, bytes/cycle +{pct*100:.0f}% ({Bcyc:.0f}->{Bc:.0f} MB/cyc)",3.0,Bper,cB)
        # (e) bytes/token for 24.4 tok/s at tau=2.055
        target=24.4; wall=1000.0/target; k=(1-o)/R_GBS
        Bneed=(wall-F/base["tau"])/(k*(1-cB))
        A(f"(e) bytes/token for 24.4 tok/s at tau=2.055: {Bneed:.1f} MB/tok")
    text="\n".join(out)
    print(text)
    fname = "sabotage.txt" if sabotage else "calibration.txt"
    (HERE/fname).write_text(text+"\n")
    return passed

if __name__=="__main__":
    ok=main()
    sys.exit(0 if ok else 1)
