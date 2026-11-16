#!/usr/bin/env python3
"""Aggregate a SPLASH_GPU_OP_TRACE file (bench/op_trace.diff): lines `name dispatches gx,gy,gz us begin_ms`.
usage: trace_agg.py trace.txt [--window MIN_MS]   -> paste window = the longest run of dispatches with gaps < 2 s.
Prints per (name, grid) totals, per-name totals, GPU busy vs span and the largest idle gaps."""
import sys, collections
rows = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) != 5: continue
    b = float(p[4])
    if b <= 0: continue
    rows.append((b, p[0], int(p[1]), p[2], float(p[3])))
rows.sort()
# split into sessions at gaps > 2000 ms
sess = []; cur = []
for r in rows:
    if cur and r[0] - (cur[-1][0] + cur[-1][4] / 1e3) > 2000: sess.append(cur); cur = []
    cur.append(r)
if cur: sess.append(cur)
w = max(sess, key=lambda s: sum(x[4] for x in s))
t0 = w[0][0]; t1 = max(x[0] + x[4] / 1e3 for x in w)
busy = sum(x[4] for x in w) / 1e3
print(f"window: {len(w)} runs, span {t1 - t0:.1f} ms, busy {busy:.1f} ms ({busy / (t1 - t0) * 100:.1f}%)")
# idle gaps
gaps = []; end = w[0][0]
for x in w:
    g = x[0] - end
    if g > 0: gaps.append((g, x[1], x[0] - t0))
    end = max(end, x[0] + x[4] / 1e3)
gaps.sort(reverse=True)
tot = sum(g for g, _, _ in gaps)
print(f"idle total {tot:.1f} ms in {len(gaps)} gaps; >1ms: {sum(g for g,_,_ in gaps if g>1):.1f} ms ({sum(1 for g,_,_ in gaps if g>1)}); 0.05-1ms: {sum(g for g,_,_ in gaps if 0.05<g<=1):.1f} ms ({sum(1 for g,_,_ in gaps if 0.05<g<=1)}); <0.05: {sum(g for g,_,_ in gaps if g<=0.05):.1f}")
# gap before which op
gb = collections.Counter(); gn = collections.Counter()
for g, n, _ in gaps: gb[n] += g; gn[n] += 1
print("idle-before-op (ms, count):", [(n, round(v, 1), gn[n]) for n, v in gb.most_common(12)])
byname = collections.defaultdict(lambda: [0.0, 0]); bygrid = collections.defaultdict(lambda: [0.0, 0])
for x in w:
    byname[x[1]][0] += x[4] / 1e3; byname[x[1]][1] += x[2]
    bygrid[(x[1], x[3])][0] += x[4] / 1e3; bygrid[(x[1], x[3])][1] += x[2]
print("\n# per op: ms dispatches us/dispatch")
for n, (ms, c) in sorted(byname.items(), key=lambda kv: -kv[1][0]):
    if ms < 1: continue
    print(f"{n:48s} {ms:9.1f} {c:6d} {ms * 1e3 / c:9.1f}")
print("\n# per (op, grid): ms dispatches us/dispatch")
for (n, g), (ms, c) in sorted(bygrid.items(), key=lambda kv: -kv[1][0])[:70]:
    print(f"{n:48s} {g:14s} {ms:9.1f} {c:6d} {ms * 1e3 / c:9.1f}")
# union busy (overlapping encoders counted once)
iv = sorted((x[0], x[0] + x[4] / 1e3) for x in w)
ub = 0.0; ce = iv[0][0]; cs = iv[0][0]
for s, e in iv:
    if s > ce: ub += ce - cs; cs = s
    ce = max(ce, e)
ub += ce - cs
print(f"\nunion busy {ub:.1f} ms of span {t1 - t0:.1f} ms ({ub / (t1 - t0) * 100:.1f}%), idle {t1 - t0 - ub:.1f} ms; summed durations {busy:.1f} (overlap {busy - ub:.1f})")
