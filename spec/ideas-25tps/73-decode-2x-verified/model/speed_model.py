#!/usr/bin/env python3
"""
W0b-M1-c calibrated decode speed model (stdlib only; numpy NOT required).

Predicts decode tok/s from physical per-config inputs:
    tau  committed tokens / decode cycle
    x    logical expert read bytes / token (MB/tok)
    B    expert bytes / cycle = x*tau (MB/cycle)
    f    fraction of B served from the OS page cache instead of the SSD
    R    SSD rate (MB/ms == GB/s)
    G    fixed GPU+host ms / cycle
    o    overlap factor (fraction of SSD time hidden behind compute)

Equation:
    wall_cycle_ms = G + (1-o) * B * (1-f) / R
    tok/s         = 1000 * tau / wall_cycle_ms

Page-cache fraction is driven by a MEASURED counter, source_ready_hits / read
(ExpertStore.cpp:1556-1558: arena-miss routes whose read-ahead batch succeeded),
relative to its MEASURED flags-OFF baseline p0:
    f = c * max(0, p - p0), capped at 0.98        (flags ON)
    f = 0                                          (flags OFF / ignored)

Inputs from measurement/derivation (NOT fitted):
    p0 = flags-OFF mean of p                    MEASURED from result.json
    R  = 4.84 GB/s = 1/0.20683 ms/MB           DERIVED (FACTS.md:20-21)
    o  = 0.0                                    MEASURED (gpu_ms/wall_ms=99.8%, F4-b:11)

Fitted parameters (<=3): G (fixed ms/cycle) and c (page-cache scale). If o is
allowed to float it pins to 0 (boundary), so it is reported as a measured input.

Run:  python3 speed_model.py            -> calibration.txt
      python3 speed_model.py --sabotage -> sabotage.txt (c *= 1.5 after fit)
"""
import json, os, glob, statistics, sys, math

ROOT = "/Users/zayaantaha/coding/kaplumba"
EV = f"{ROOT}/spec/ideas-25tps/69-ten-gb-no-loss/evidence"
W23 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab"
W30 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab"
HERE = os.path.dirname(os.path.abspath(__file__))

# Flags classification, independently verified 2026-11-21:
#  - shipped wt-59-t4i/build tree has SPLASH_EXPERT_READ_CACHE handler
#    (ExpertStore.cpp:393,1874); md5 9a8f9647...
#  - D30's binary is wt-72-d30/build-d30/splash, md5 bac6ebcb..., and its
#    runtime/model/ExpertStore.cpp has NO READ_CACHE handler -> flags ignored.
FLAGS_ON = {"t9BASE", "t9TOK", "t4B", "d23A", "d23B"}

# Published headline medians used as the calibration "actual" (MEASURED):
#   sweep F4-a:5-10 / F4-b:5-10 / F4-c:5-10 ; t9 FACTS.md:12 ; t4 F4-c:12 ;
#   D23 F4-c:13 ; D30 F4-c:14 ; see FACTS.md:7-18.
ACT = {
    "iso8300": 15.13, "shared9200": 13.99, "shared8100": 12.60,
    "shared7000": 10.96, "shared6000": 9.68, "shared4950": 9.59,
    "t9BASE": 12.19, "t9TOK": 11.91, "t4A": 9.14, "t4B": 10.855,
    "d23A": 11.29, "d23B": 11.68, "d30A": 9.095, "d30B": 9.055,
}
GROUPS = {
    "iso8300": f"{EV}/t2/sweep/iso8300_*/result.json",
    "shared9200": f"{EV}/t2/sweep/shared9200_*/result.json",
    "shared8100": f"{EV}/t2/sweep/shared8100_*/result.json",
    "shared7000": f"{EV}/t2/sweep/shared7000_*/result.json",
    "shared6000": f"{EV}/t2/sweep/shared6000_*/result.json",
    "shared4950": f"{EV}/t2/sweep/shared4950_*/result.json",
    "t9BASE": f"{EV}/t9/tenGB/BASE_1/result.json",
    "t9TOK": f"{EV}/t9/tenGB/TOK_1/result.json",
    "t4A": f"{EV}/t4/cache/A_*/result.json",
    "t4B": f"{EV}/t4/cache/B_*/result.json",
    "d23A": f"{W23}/A_*/result.json",
    "d23B": f"{W23}/B_*/result.json",
    "d30A": f"{W30}/A_*/result.json",
    "d30B": f"{W30}/B_*/result.json",
}

R_GBS = 4.84   # DERIVED: 1/0.20683 ms/MB, flags-OFF 6-arm sweep (FACTS.md:20-21)
O      = 0.0   # MEASURED: gpu_ms/wall_ms = 99.8% (F4-b:11) -> no hiding
SAB_F  = 1.5   # sabotage multiplier on c


# ---------- extraction (counter logic mirrors 69/bench/table69.py:21-48) ----------
def g(d, *path, default=0):
    key = ".".join(path)
    if isinstance(d, dict) and key in d:
        v = d[key]
        return default if v is None else v
    for p in path:
        if not isinstance(d, dict):
            return default
        d = d.get(p)
        if d is None:
            return default
    return d


def summarize(path):
    r = json.load(open(path))
    steps = r.get("steps") or []
    toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
    def sd(*path):
        return sum(g(s.get("status_delta") or {}, *path) for s in steps)
    reads  = sd("streamed_experts", "decode", "read")
    rb     = sd("streamed_experts", "decode", "read_bytes")
    batches = sd("scheduler", "decode_batches")
    wall   = sd("model_timing", "decode", "total_wall_ms")
    srh    = sd("streamed_experts", "decode", "source_ready_hits")
    n = max(toks, 1)
    return dict(
        tau=toks / batches if batches else 0.0,
        x=rb / n / 1e6,                 # MB/tok
        p=srh / reads if reads else 0.0, # source_ready_hits / read
        wall_tok=wall / n,
    )


def load_points():
    pts = []
    for k, pat in GROUPS.items():
        rs = [summarize(f) for f in sorted(glob.glob(pat))]
        m = lambda fld: statistics.mean(s[fld] for s in rs)
        tau, x, p = m("tau"), m("x"), m("p")
        pts.append(dict(k=k, flags=k in FLAGS_ON, tau=tau, x=x, p=p,
                        B=x * tau, wall_tok=m("wall_tok"), act=ACT[k],
                        agg=1000.0 / m("wall_tok")))
    return pts


# ---------- model ----------
def frac(p, c, sabotage=False):
    cc = c * SAB_F if sabotage else c
    if not p["flags"]:
        return 0.0
    return min(0.98, max(0.0, cc * (p["p"] - P0)))


def wall_cyc(p, G, c, sabotage=False):
    return G + (1 - O) * p["B"] * (1 - frac(p, c, sabotage)) / R_GBS


def tps(p, G, c, sabotage=False):
    return 1000.0 * p["tau"] / wall_cyc(p, G, c, sabotage)


def sse(par, pts, sabotage=False):
    G, c = par
    if G <= 0 or c < 0 or c > 50:
        return 1e9
    return sum(((tps(p, G, c, sabotage) - p["act"]) / p["act"]) ** 2 for p in pts)


def nelder_mead(f, x0, steps, iters=800):
    """Tiny pure-stdlib Nelder-Mead for 2-D minimisation."""
    n = len(x0)
    sim = [list(x0)]
    for i in range(n):
        q = list(x0); q[i] += steps[i]; sim.append(q)
    vals = [f(q) for q in sim]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        sim = [sim[i] for i in order]; vals = [vals[i] for i in order]
        if max(abs(sim[j][0] - sim[0][0]) for j in range(1, n + 1)) < 1e-9 and \
           max(abs(sim[j][1] - sim[0][1]) for j in range(1, n + 1)) < 1e-9:
            break
        cent = [sum(sim[j][i] for j in range(n)) / n for i in range(n)]
        xr = [cent[i] + (cent[i] - sim[n][i]) for i in range(n)]; fr = f(xr)
        if fr < vals[0]:
            xe = [cent[i] + 2 * (xr[i] - cent[i]) for i in range(n)]; fe = f(xe)
            sim[n], vals[n] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[n - 1]:
            sim[n], vals[n] = xr, fr
        else:
            xc = [cent[i] + 0.5 * (sim[n][i] - cent[i]) for i in range(n)]; fc = f(xc)
            if fc < vals[n]:
                sim[n], vals[n] = xc, fc
            else:
                for j in range(1, n + 1):
                    sim[j] = [sim[0][i] + 0.5 * (sim[j][i] - sim[0][i]) for i in range(n)]
                    vals[j] = f(sim[j])
    i = min(range(n + 1), key=lambda j: vals[j])
    return sim[i], vals[i]


def fit(pts):
    best = None
    for g0 in (20.0, 30.0, 40.0):
        for c0 in (1.0, 2.0, 3.0):
            par, v = nelder_mead(lambda q: sse(q, pts), [g0, c0], [2.0, 0.3])
            if best is None or v < best[1]:
                best = (par, v)
    return best[0]


# ---------- reporting ----------
PTS = load_points()
P0 = statistics.mean(p["p"] for p in PTS if not p["flags"])  # MEASURED flags-OFF baseline

def emit(out, sabotage=False):
    par = fit(PTS)
    G, c = par
    cs = c * SAB_F if sabotage else c
    w = out.write
    w("W0b-M1-c calibrated decode speed model\n")
    w("=" * 68 + "\n")
    w("wall_cycle_ms = G + (1-o)*B*(1-f)/R ;  tok/s = 1000*tau/wall_cycle_ms\n")
    w("f = c*max(0, p - p0), cap 0.98 (flags ON) ; f=0 (flags OFF/ignored)\n")
    w("p = source_ready_hits/read (MEASURED counter, ExpertStore.cpp:1556-1558)\n")
    w("Inputs (MEASURED/DERIVED, not fitted):\n")
    w(f"  p0 = {P0:.4f}  MEASURED mean p over {sum(not p['flags'] for p in PTS)} flags-OFF configs (20 reps)\n")
    w(f"  R  = {R_GBS} GB/s   DERIVED 1/0.20683 ms/MB (FACTS.md:20-21)\n")
    w(f"  o  = {O}      MEASURED gpu_ms/wall_ms=99.8% (F4-b:11); free fit pins to 0\n")
    w("Fitted parameters (2 <= 3):\n")
    w(f"  G  = {G:.4f} ms/cycle   FITTED fixed GPU+host cost per cycle\n")
    w(f"  c  = {c:.4f}            FITTED page-cache scale\n")
    if sabotage:
        w(f"\n*** SABOTAGE: c multiplied by {SAB_F}: {c:.4f} -> {cs:.4f} (G unchanged, no refit) ***\n")
    w("\n%-11s %-5s %6s %7s %6s %7s %7s %7s %8s\n" %
      ("config", "flags", "tau", "B MB/c", "p", "f", "pred", "actual", "err %"))
    errs = []
    for p in PTS:
        pr = tps(p, G, c, sabotage)
        e = 100 * (pr - p["act"]) / p["act"]
        errs.append((p["k"], e))
        w("%-11s %-5s %6.3f %7.1f %6.3f %7.3f %7.3f %7.3f %+8.2f\n" %
          (p["k"], "ON" if p["flags"] else "OFF", p["tau"], p["B"], p["p"],
           frac(p, c, sabotage), pr, p["act"], e))
    mx = max(abs(e) for _, e in errs)
    w(f"\nmax in-sample |tok/s error| = {mx:.2f}%  (limit 5%)\n")

    w("\nLeave-one-out (refit G,c on other 13, predict held-out):\n")
    w("%-11s %8s %8s %8s %8s\n" % ("hold", "G", "c", "pred", "err %"))
    loo = []
    for i, h in enumerate(PTS):
        pp = fit([p for j, p in enumerate(PTS) if j != i])
        gh, ch = pp
        # sabotage LOO: apply same multiplier to the held-out-fit c
        cch = ch * SAB_F if sabotage else ch
        pr = tps(h, gh, cch, False) if sabotage else tps(h, gh, ch, False)
        e = 100 * (pr - h["act"]) / h["act"]
        loo.append((h["k"], e))
        w("%-11s %8.3f %8.4f %8.3f %+8.2f\n" % (h["k"], gh, ch, pr, e))
    mxl = max(abs(e) for _, e in loo)
    w(f"max |LOO error| = {mxl:.2f}%  (limit 8%)\n")
    ok = mx <= 5.0 and mxl <= 8.0
    w(f"\nPASS/FAIL: {'PASS' if ok else 'FAIL'}  (in-sample {mx:.2f}%<=5%, LOO {mxl:.2f}%<=8%)\n")
    return G, c, ok, mx, mxl


def whatifs(out, G, c):
    w = out.write
    # shipped BASE inputs (MEASURED: FACTS.md:14-15, counter-derived)
    tau, x = 2.055, 472.6          # tok/cycle, MB/tok
    p_base = PTS[[q["k"] for q in PTS].index("t9BASE")]["p"]
    B = tau * x
    f = min(0.98, max(0, c * (p_base - P0)))
    w("\nWhat-ifs (parameters held; BASE f from its MEASURED p):\n")
    w(f"  BASE validation: tau={tau}, x={x}, B={B:.1f} MB/cyc, f={f:.3f}, "
      f"pred={1000*tau/(G+(1-O)*B*(1-f)/R_GBS):.2f} tok/s (actual 12.19)\n")

    def show(lbl, tau_, x_, f_, R_=R_GBS):
        bb = tau_ * x_
        wl = G + (1 - O) * bb * (1 - f_) / R_
        w(f"  {lbl:<52s} tau={tau_:.3f} x={x_:6.1f} f={f_:.3f} R={R_:4.2f} "
          f"-> {1000*tau_/wl:6.2f} tok/s\n")

    # (a) Belady 74.2% hit -> reads/tok = 409*(1-0.742) = 105.5 ; today 196.5 (FACTS.md:14,36)
    r_now, r_bel = 196.5, 409 * (1 - 0.742)
    show("(a) Belady 74.2% hit @2362 slots (105.5 reads/tok)", tau, x * r_bel / r_now, f)
    # (b) unused prefetch removed: -12.4% of all reads (FACTS.md:13)
    show("(b) unused prefetch removed (-12.4% bytes)", tau, x * (1 - 0.124), f)
    # (c) SSD at physical rand2m ceiling 6.69 GB/s (FACTS.md:86)
    show("(c) SSD at 6.69 GB/s ceiling", tau, x, f, 6.69)
    # (d) tau -> 3.0 with bytes/cycle +30% / +60%
    for mult in (1.30, 1.60):
        show(f"(d) tau=3.0, bytes/cycle +{int((mult-1)*100)}%", 3.0,
             B * mult / 3.0, f)
    # (e) bytes/token giving 24.4 tok/s at tau 2.055
    wl_need = 1000 * tau / 24.4
    b_need = (wl_need - G) * R_GBS / ((1 - O) * (1 - f))
    x_need = b_need / tau
    show("(e) bytes/tok for 24.4 tok/s @tau 2.055", tau, x_need, f)


if __name__ == "__main__":
    sab = "--sabotage" in sys.argv
    buf = []
    class S:
        def write(self, s): buf.append(s)
    s = S()
    G, c, ok, mx, mxl = emit(s, sab)
    if not sab:
        whatifs(s, G, c)
    text = "".join(buf)
    print(text, end="")
    name = "sabotage.txt" if sab else "calibration.txt"
    with open(os.path.join(HERE, name), "w") as f:
        f.write(text)
