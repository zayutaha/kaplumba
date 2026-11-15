#!/usr/bin/env python3
"""Gap report from a SPLASH_SSD_TRACE csv. usage: gap_report.py trace.csv [decode_wall_seconds=60]
Cycle = run of layer batches starting at a demand submit of block 0 (B,D,block 0).
Reports per cycle: cycle ms, demand-wait ms (W,D), device-idle ms inside demand waits,
idle between waits, in-flight depth histogram (time-weighted) over waits and over all time,
effective GB/s, spec vs demand bytes."""
import sys, csv, statistics, collections
rows = list(csv.DictReader(open(sys.argv[1])))
decode_s = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0  # decode wall seconds (status delta): window = last decode_s s of the trace
R, B, W = [], [], []
for r in rows:
    k = r['kind']; t0 = int(r['t0_ns']); t1 = int(r['t1_ns']); b = int(r['bytes'])
    if k == 'R': R.append((t0, t1, b, r['cls'], int(r['block'])))
    elif k == 'B': B.append((t0, t1, b, r['cls'], int(r['block'])))
    elif k == 'W': W.append((t0, t1, r['cls'], int(r['block'])))
if not R: sys.exit("no reads")
t_last = max(x[0] for x in W if x[2] == 'D')
t_start = t_last - decode_s * 1e9
R = [x for x in R if x[1] <= t_last + 5e6]
R = [x for x in R if x[0] >= t_start]; W = [x for x in W if x[0] >= t_start]; B = [x for x in B if x[0] >= t_start]
t_end = max(x[1] for x in R)
R.sort()
# sweep events for depth
import bisect
RS = [x[0] for x in R]
MAXDUR = max(x[1] - x[0] for x in R)
def depth_hist(lo, hi, reads):
    ev = []
    if reads is R:
        a = bisect.bisect_left(RS, lo - MAXDUR); b = bisect.bisect_right(RS, hi)
        reads = R[a:b]
    for s, e, *_ in reads:
        if e <= lo or s >= hi: continue
        ev.append((max(s, lo), 1)); ev.append((min(e, hi), -1))
    ev.sort()
    h = collections.defaultdict(float); d = 0; last = lo
    for t, dd in ev:
        h[d] += t - last; last = t; d += dd
    h[d] += hi - last
    return h
tot = collections.defaultdict(float)
dw = [x for x in W if x[2] == 'D']
aw = [x for x in W if x[2] == 'A']
for s, e, *_ in dw:
    for d, t in depth_hist(s, e, R).items(): tot[d] += t
span = t_end - t_start
allh = depth_hist(t_start, t_end, R)
def show(h, name):
    T = sum(h.values()) or 1
    print(name, "total %.1f ms" % (T / 1e6))
    cum = 0
    for d in sorted(h):
        print("  depth %2d: %6.1f%%" % (d, 100 * h[d] / T))
    print("  idle (depth 0): %.1f%%   depth<4: %.1f%%" % (100 * h.get(0, 0) / T, 100 * sum(v for d, v in h.items() if d < 4) / T))
# cycles
starts = sorted(x[0] for x in B if x[3] == 'D' and x[4] == 0)
ncy = len(starts)
dem_wait = sum(e - s for s, e, *_ in dw); a_wait = sum(e - s for s, e, *_ in aw)
rb = sum(x[2] for x in R); db = sum(x[2] for x in R if x[3] == 'D'); sb = rb - db
print(f"window {span/1e9:.1f}s reads={len(R)} cycles~={ncy} per-cycle: {span/1e6/max(ncy,1):.1f} ms")
print(f"effective GB/s (all reads over window) {rb/span:.2f}   demand {db/span:.2f}  spec {sb/span:.2f}")
print(f"demand wait (finish) {dem_wait/1e6/max(ncy,1):.1f} ms/cycle ({100*dem_wait/span:.0f}% of window)  ahead-stall {a_wait/1e6/max(ncy,1):.1f} ms/cycle")
print(f"waits n={len(dw)} mean {dem_wait/1e6/max(len(dw),1):.2f} ms; reads/layer {len([x for x in R if x[3]=='D'])/max(len(dw),1):.1f} demand")
idle_in_wait = tot.get(0, 0)
print(f"device-idle INSIDE demand waits: {idle_in_wait/1e6/max(ncy,1):.2f} ms/cycle ({100*idle_in_wait/max(dem_wait,1):.1f}% of wait)")
show(tot, "depth during demand waits:")
show(allh, "depth over whole window:")
# per-read latency (service) and queue (start - batch submit)
for cls in 'DS':
    sv = sorted((e - s) / 1e6 for s, e, b, c, bl in R if c == cls)
    if sv: print(f"read service {cls}: n={len(sv)} p50={sv[len(sv)//2]:.2f} p90={sv[int(len(sv)*.9)]:.2f} p99={sv[int(len(sv)*.99)]:.2f} ms")
# queue time: read start minus the latest submit of its class for the same block before the read start
Bs = collections.defaultdict(list)
for s, cnt, b, c, bl in B: Bs[(c, bl)].append(s)
for v in Bs.values(): v.sort()
for cls in 'DS':
    q = []
    for s, e, b, c, bl in R:
        if c != cls: continue
        L = Bs.get((c, bl), [])
        i = bisect.bisect_right(L, s) - 1
        if i >= 0 and s - L[i] < 50e6: q.append((s - L[i]) / 1e6)
    q.sort()
    if q: print(f"queue delay {cls} (submit->start): n={len(q)} p50={q[len(q)//2]:.2f} p90={q[int(len(q)*.9)]:.2f} ms")
# where do drains occur: for each demand wait, idle time share when wait begins (first 25% of wait) vs end
early = late = 0.0
for s, e, *_ in dw:
    mid = s + (e - s) * 0.25
    early += depth_hist(s, mid, R).get(0, 0); late += depth_hist(mid, e, R).get(0, 0)
print(f"idle within waits: first 25% of wait {early/1e6:.1f} ms total, remaining 75% {late/1e6:.1f} ms total")
# gap between end of one layer wait and next layer's submit (host compute) with device idle
gaps = []
dws = sorted(dw)
for (s1, e1, *_), (s2, e2, *_) in zip(dws, dws[1:]):
    if s2 - e1 < 20e6: gaps.append(((s2 - e1) / 1e6, depth_hist(e1, s2, R).get(0, 0) / 1e6))
if gaps:
    print(f"between waits (n={len(gaps)}): mean gap {statistics.mean(g[0] for g in gaps):.2f} ms, of which device-idle {statistics.mean(g[1] for g in gaps):.2f} ms")
# device throughput inside demand waits, split by class (bytes pro-rated by overlap with the wait window)
ov = {'D': 0.0, 'S': 0.0}
for s, e, *_ in dw:
    a = bisect.bisect_left(RS, s - MAXDUR); b = bisect.bisect_right(RS, e)
    for rs, re_, rb_, rc, _bl in R[a:b]:
        o = min(re_, e) - max(rs, s)
        if o > 0 and re_ > rs: ov[rc] += rb_ * o / (re_ - rs)
wsum = sum(e - s for s, e, *_ in dw) or 1
print(f"inside demand waits: demand {ov['D']/wsum:.2f} GB/s + spec {ov['S']/wsum:.2f} GB/s = {(ov['D']+ov['S'])/wsum:.2f} GB/s (share of wait window bytes that are spec: {100*ov['S']/max(ov['D']+ov['S'],1):.0f}%)")
