#!/usr/bin/env python3
"""Fit wall_ms_per_token = a + b*MB_per_token on the 69 T2 arena sweep (6 arms,
mean of 2 reps each), then test out-of-sample pairs. Reads only."""
import glob, json, os, statistics

ROOT = "/Users/zayaantaha/coding/kaplumba"
EV = f"{ROOT}/spec/ideas-25tps/69-ten-gb-no-loss/evidence"

def g(d, *path, default=0):
    key = ".".join(path)
    if isinstance(d, dict) and key in d:
        v = d[key]
        return default if v is None else v
    for p in path:
        if not isinstance(d, dict): return default
        d = d.get(p)
        if d is None: return default
    return d

def metrics(path):
    r = json.load(open(path))
    steps = r.get("steps") or []
    toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
    rb = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","read_bytes") for s in steps)
    wall = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_wall_ms") for s in steps)
    tgs = [s["tgs"] for s in steps if s.get("tgs")]
    return dict(mb=rb/toks/1e6, wall=wall/toks, tgs_med=statistics.median(tgs), toks=toks)

def armmean(pat):
    fs = sorted(glob.glob(pat))
    ms = [metrics(f) for f in fs]
    return dict(mb=statistics.mean(m["mb"] for m in ms),
                wall=statistics.mean(m["wall"] for m in ms),
                tgs=statistics.mean(m["tgs_med"] for m in ms), n=len(fs))

def medruns(pat):
    fs = sorted(glob.glob(pat))
    ms = [metrics(f) for f in fs]
    return dict(mb=statistics.mean(m["mb"] for m in ms),
                wall=statistics.mean(m["wall"] for m in ms),
                tgs=statistics.median(m["tgs_med"] for m in ms), n=len(fs))

arms = {
 "iso8300":     armmean(f"{EV}/t2/sweep/iso8300_*/result.json"),
 "shared9200":  armmean(f"{EV}/t2/sweep/shared9200_*/result.json"),
 "shared8100":  armmean(f"{EV}/t2/sweep/shared8100_*/result.json"),
 "shared7000":  armmean(f"{EV}/t2/sweep/shared7000_*/result.json"),
 "shared6000":  armmean(f"{EV}/t2/sweep/shared6000_*/result.json"),
 "shared4950":  armmean(f"{EV}/t2/sweep/shared4950_*/result.json"),
}

xs = [a["mb"] for a in arms.values()]; ys = [a["wall"] for a in arms.values()]
print("DEBUG arms:", arms)
n = len(xs)
xbar = statistics.mean(xs); ybar = statistics.mean(ys)
Sxy = sum((x-xbar)*(y-ybar) for x,y in zip(xs,ys))
Sxx = sum((x-xbar)**2 for x in xs)
b = Sxy/Sxx; a = ybar - b*xbar
Syy = sum((y-ybar)**2 for y in ys)
R2 = Sxy**2/(Sxx*Syy)
print(f"FIT (6 arm means): xbar={xbar:.3f} MB  ybar={ybar:.3f} ms  Sxy={Sxy:.3f}  Sxx={Sxx:.3f}")
print(f"  b={b:.6f} ms/MB   a={a:.3f} ms   R2={R2:.4f}   1/b={1000/b:.3f} GB/s")
print(f"  wall_ms/token = {a:.3f} + {b:.6f} * MB/token")
print("\nIN-SAMPLE (6 arms):")
for k,v in arms.items():
    pred = a+b*v["mb"]
    print(f"  {k:12s} MB={v['mb']:7.1f} wall_meas={v['wall']:7.2f} pred={pred:7.2f} resid={v['wall']-pred:+6.2f} ms ({100*(v['wall']-pred)/v['wall']:+5.1f}%)")

def test(label, pat):
    m = medruns(pat)
    pred = a+b*m["mb"]
    print(f"  {label:26s} MB={m['mb']:7.1f} wall_meas={m['wall']:7.2f} pred={pred:7.2f} "
          f"resid={m['wall']-pred:+7.2f} ms ({100*(m['wall']-pred)/m['wall']:+6.1f}%) "
          f"tgs_meas={m['tgs']:.2f} tgs_pred={1000/pred:.2f}")

print("\nOUT-OF-SAMPLE (mean of reps; tgs_meas=median tgs):")
test("t9 BASE (flags ON)", f"{EV}/t9/tenGB/BASE_1/result.json")
test("t9 TOK (flags ON)", f"{EV}/t9/tenGB/TOK_1/result.json")
test("t4 cache A (flags off)", f"{EV}/t4/cache/A_*/result.json")
test("t4 cache B (flags on)", f"{EV}/t4/cache/B_*/result.json")
W23="/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab"
test("D23 A lend", f"{W23}/A_*/result.json")
test("D23 B lend", f"{W23}/B_*/result.json")
W30="/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab"
test("D30 A prefetch", f"{W30}/A_*/result.json")
test("D30 B prefetch", f"{W30}/B_*/result.json")

print("\nPAIRED DELTAS predicted vs actual:")
def delta(label, patA, patB):
    ma, mb = medruns(patA), medruns(patB)
    dpred = a+b*mb["mb"] - (a+b*ma["mb"])
    dmeas = mb["wall"]-ma["wall"]
    print(f"  {label:28s} dMB={mb['mb']-ma['mb']:+7.1f} dwall_pred={dpred:+6.2f} dwall_meas={dmeas:+6.2f} "
          f"dtgs_pred={1000/(a+b*mb['mb'])-1000/(a+b*ma['mb']):+6.2f} dtgs_meas={mb['tgs']-ma['tgs']:+6.2f}")
delta("t9 BASE->TOK", f"{EV}/t9/tenGB/BASE_1/result.json", f"{EV}/t9/tenGB/TOK_1/result.json")
delta("t4 A->B cache", f"{EV}/t4/cache/A_*/result.json", f"{EV}/t4/cache/B_*/result.json")
delta("D23 A->B lend", f"{W23}/A_*/result.json", f"{W23}/B_*/result.json")
delta("D30 A->B prefetch", f"{W30}/A_*/result.json", f"{W30}/B_*/result.json")
