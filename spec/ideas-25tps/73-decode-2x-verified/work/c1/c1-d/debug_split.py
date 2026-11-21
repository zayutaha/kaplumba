#!/usr/bin/env python3
"""Replicate ssd_split.py:38-80 exactly and compare with csim's assignment."""
import sys, statistics as st
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import csim
pools, routes, ro, reads, aev, diag = csim.load_trace(sys.argv[1])
spans = csim.build_cycles(routes, ro)
starts = [s[0] for s in spans]
lo, hi = starts[0], spans[-1][1]
R = [r for r in reads if r["t1"] > lo and r["t0"] < hi]
rate = [r["bytes"] / max(1, r["t1"] - r["t0"]) for r in R]
fastR = [r for r, g in zip(R, rate) if g > 6.0]
slowR = [r for r, g in zip(R, rate) if g <= 6.0]
tot = sum(r["bytes"] for r in R); fb = sum(r["bytes"] for r in fastR)
print(f"R reads {len(R)} tot {tot/1e9:.3f}GB f {fb/tot:.4f}")
# exact split mb
slow_sorted = sorted((r["t0"], r["t1"], r["bytes"]) for r in slowR)
per = []
j0 = 0
for c0, c1, _ in spans:
    while j0 < len(slow_sorted) and slow_sorted[j0][1] < c0 - 5e8: j0 += 1
    mb = 0; j = j0
    while j < len(slow_sorted) and slow_sorted[j][0] < c1:
        s, f, nb = slow_sorted[j]
        if f > c0 and c0 <= s: mb += nb
        j += 1
    per.append(mb)
print(f"split-exact physical MB/cycle {st.mean(per)/1e6:.1f}")
# csim assignment
reads2 = csim.assign_reads_to_cycles(reads, spans)
rate_hit = [(r["bytes"] / max(1, r["t1"] - r["t0"])) > 6.0 for r in reads2]
per2 = []
for i in range(len(spans)):
    per2.append(sum(r["bytes"] for r, h in zip(reads2, rate_hit) if r["cyc"] == i and not h))
print(f"csim physical MB/cycle {st.mean(per2)/1e6:.1f}  cyc reads {len(reads2)}")
print(f"sum slow bytes all cycles {sum(r['bytes'] for r,h in zip(reads2,rate_hit) if not h)/1e9:.3f}GB")
print(f"sum slow bytes R {sum(r['bytes'] for r in slowR)/1e9:.3f}GB")
print("cycle  split_MB   csim_MB   diff")
for i in range(5):
    print(f"{i:5d} {per[i]/1e6:9.1f} {per2[i]/1e6:9.1f} {(per2[i]-per[i])/1e6:9.1f}")
# count slow reads assigned by each method
slow_reads2 = [r for r,h in zip(reads2,rate_hit) if not h]
print("slow reads in cycles", len(slow_reads2), "slow reads R", len(slowR))
for i in range(3):
    c0,c1,_ = spans[i]
    nsp = sum(1 for r in slowR if c0 <= r["t0"] < c1)
    ncs = sum(1 for r in slow_reads2 if r["cyc"] == i)
    print(f"cycle {i}: split-style count {nsp} csim count {ncs}")
