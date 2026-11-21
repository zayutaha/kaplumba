#!/usr/bin/env python3
"""Fit wall_ms_per_token = a + b*MB_per_token on the spec-69 arena sweep (t2)."""
import json, subprocess, statistics, sys

SWEEP = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t2/sweep"
ARMS = [("iso8300",["iso8300_1","iso8300_2"]),
        ("shared9200",["shared9200_1","shared9200_2"]),
        ("shared8100",["shared8100_1","shared8100_2"]),
        ("shared7000",["shared7000_1","shared7000_2"]),
        ("shared6000",["shared6000_1","shared6000_2"]),
        ("shared4950",["shared4950_1","shared4950_2"])]

def load(path):
    out = subprocess.check_output([sys.executable,"extract.py",path]).decode()
    return [json.loads(l) for l in out.strip().splitlines()]

def fit(pts):
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]; n=len(pts)
    mx=sum(xs)/n; my=sum(ys)/n
    sxx=sum((x-mx)**2 for x in xs); sxy=sum((x-mx)*(y-my) for x,y in pts)
    b=sxy/sxx; a=my-b*mx
    yhat=[a+b*x for x in xs]
    ss_res=sum((y-yh)**2 for (_,y),yh in zip(pts,yhat))
    ss_tot=sum((y-my)**2 for _,y in pts)
    r2=1-ss_res/ss_tot
    return a,b,r2,yhat

def main():
    # arm-mean points
    armpts=[]
    print("ARM  MB/tok  wall_ms/tok  tgs_med")
    for arm,reps in ARMS:
        ms=[]
        for r in reps:
            ms+=load(f"{SWEEP}/{r}")
        mb=statistics.mean(m["mb_tok"] for m in ms)
        wall=statistics.mean(m["wall_tok_ms"] for m in ms)
        tgs=statistics.mean(m["tgs_med"] for m in ms)
        armpts.append((mb,wall))
        print(f"{arm:12s} {mb:7.1f} {wall:10.2f} {tgs:8.2f}")
    a,b,r2,yhat=fit(armpts)
    print(f"\nFIT (arm means, n={len(armpts)}): wall_ms = {a:.4f} + {b:.6f}*MB   R2={r2:.4f}")
    for (mb,wall),yh in zip(armpts,yhat):
        print(f"  MB={mb:7.1f} measured={wall:7.2f} predicted={yh:7.2f} resid={wall-yh:+6.2f} ms ({100*(wall-yh)/wall:+5.1f}%)")

    # all 12 points
    allpts=[]
    for arm,reps in ARMS:
        for r in reps:
            m=load(f"{SWEEP}/{r}")[0]; allpts.append((m["mb_tok"],m["wall_tok_ms"]))
    a2,b2,r22,_=fit(allpts)
    print(f"\nFIT (all 12 reps): wall_ms = {a2:.4f} + {b2:.6f}*MB   R2={r22:.4f}")

    # Test the ARM-MEAN fit against other A/B pairs
    print("\n=== prediction errors on other pairs (using arm-mean fit) ===")
    tests = [
      ("t9 BASE (10.7GB shipped)","/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1"),
      ("t9 TOK (token table 3)","/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/TOK_1"),
      ("t4 cache A (flags off)","/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t4/cache/A_1"),
      ("t4 cache B (flags on)","/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t4/cache/B_1"),
      ("D23 A (lend off)","/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab/A_1"),
      ("D23 B (lend on)","/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab/B_1"),
      ("D30 A (prefetch off)","/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab/A_1"),
      ("D30 B (prefetch on)","/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab/B_1"),
    ]
    for name,path in tests:
        ms=load(path)
        mb=statistics.mean(m["mb_tok"] for m in ms); wall=statistics.mean(m["wall_tok_ms"] for m in ms)
        pred=a+b*mb
        print(f"  {name:26s} MB={mb:6.1f} wall={wall:6.2f} pred={pred:6.2f} resid={wall-pred:+6.2f} ms ({100*(wall-pred)/wall:+5.1f}%)")

if __name__=="__main__": main()
