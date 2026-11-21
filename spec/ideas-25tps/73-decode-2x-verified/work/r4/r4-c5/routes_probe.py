#!/usr/bin/env python3
"""R4c/F5: probe the raw draft/verify rows in routes.jsonl.

routes.jsonl (spec 69 t3 oracle) has 28,416 decode routes = 592 cycles of 48
blocks. Each route record carries `rows=8`, `verify_rows=[v]` (accepted rows of
the draft/verify tile) and `selected` = 8 rows x 11 entries (10 top-k experts +
a 512 sentinel per row). The rows with index >= v are REJECTED draft rows whose
expert routes were computed during verification -- the F5 "rows > accepted"
look-ahead signal. We measure whether those rejected draft rows predict the
NEXT cycle's accepted demand, vs the temporal (previous accepted) baseline.

Math mode: analysis only. No model/build/engine.
"""
import json, sys, collections, statistics

RJ = sys.argv[1] if len(sys.argv) > 1 else \
    "../../../../69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"

acc = {}     # (cycle, block) -> set of accepted experts
draft = {}   # (cycle, block) -> set of rejected-draft-row experts
allx = {}    # (cycle, block) -> all experts in all rows
vlist = []
cycle = 0
prev_block = -1
n = 0
with open(RJ) as fh:
    for line in fh:
        if '"type":"routes"' not in line and '"type": "routes"' not in line:
            continue
        d = json.loads(line)
        b = d["block"]
        if b <= prev_block:          # wrap 47 -> 0 starts a new cycle
            cycle += 1
        prev_block = b
        sel = d.get("selected", [])
        v = int(d["verify_rows"][0])
        vlist.append(v)
        rows = [sel[i*11:(i+1)*11] for i in range(8)]
        rows = [[x for x in r[:10] if x < 512] for r in rows]  # drop sentinel
        a = set(); dr = set()
        for i, r in enumerate(rows):
            if i < v: a.update(r)
            else: dr.update(r)
        acc[(cycle, b)] = a
        draft[(cycle, b)] = dr
        allx[(cycle, b)] = a | dr
        n += 1
ncyc = cycle + 1
print("routes n=%d cycles=%d verify_rows[0] mean=%.2f (accepted rows/draft tile)" %
      (n, ncyc, statistics.mean(vlist)))

def score(pred, actual):
    if not pred or not actual: return None
    inter = len(pred & actual)
    return (inter/len(pred), inter/len(actual))

def agg(name, pairs):
    if not pairs:
        print(name, "NONE"); return
    p = [x[0] for x in pairs]; r = [x[1] for x in pairs]
    print("%-42s n=%5d prec med %.3f mean %.3f | rec med %.3f mean %.3f (rand prec=%.3f)" %
          (name, len(pairs), statistics.median(p), statistics.mean(p),
           statistics.median(r), statistics.mean(r), 18/512))

# F5: rejected draft rows of (c,b) -> accepted of NEXT cycle same block
a, b = [], []
for (c, blk) in list(acc):
    if c + 1 >= ncyc: continue
    r = score(draft.get((c, blk), set()), acc.get((c+1, blk), set()))
    if r: a.append(r)
    r2 = score(acc.get((c, blk), set()), acc.get((c+1, blk), set()))
    if r2: b.append(r2)
agg("F5 rejected-draft(c,b) -> accepted(c+1,b)", a)
agg("temporal accepted(c,b) -> accepted(c+1,b)", b)

# intra-cycle next block
a2, b2 = [], []
for (c, blk) in list(acc):
    if blk + 1 >= 48: continue
    r = score(draft.get((c, blk), set()), acc.get((c, blk+1), set()))
    if r: a2.append(r)
    r2 = score(acc.get((c, blk), set()), acc.get((c, blk+1), set()))
    if r2: b2.append(r2)
agg("F5 rejected-draft(c,b) -> accepted(c,b+1)", a2)
agg("temporal accepted(c,b) -> accepted(c,b+1)", b2)

# how big are the rejected-draft sets vs accepted
print("mean |accepted| %.1f  |rejected-draft| %.1f" %
      (statistics.mean([len(x) for x in acc.values()]),
       statistics.mean([len(x) for x in draft.values()])))
