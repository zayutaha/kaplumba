#!/usr/bin/env python3
"""Diagnostic: cycle structure, same-cycle reuse, occurrence counts. Read-only."""
import sys, collections, bisect
import csim

trace = sys.argv[1]
data = csim.load(trace)
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
ncyc = len(spans)
print("ncyc", ncyc, "nreads", len(reads), "reads with cyc>=0", sum(c>=0 for c in cyc))

# cycle distribution of reads
cd = collections.Counter(cyc)
print("reads/cycle min/med/max", min(cd.values()), sorted(cd.values())[len(cd)//2], max(cd.values()))

# region occurrence: same-cycle reuse?
occ = collections.defaultdict(list)
for i,r in enumerate(reads):
    keys = [(r[5], r[6]+x, r[8], r[9]) for x in range(r[7])]
    for k in keys:
        occ[k].append(i)

same = 0; cross = 0; multiple_total = 0
for k, arr in occ.items():
    if len(arr) < 2: continue
    multiple_total += 1
    for a,b in zip(arr, arr[1:]):
        if cyc[a] >= 0 and cyc[b] >= 0 and cyc[a] == cyc[b]:
            same += 1
        else:
            cross += 1
print("keys with >=2 occ", multiple_total, "consecutive same-cycle pairs", same, "cross-cycle", cross)

# per-cycle read span in seq: are reads sorted by seq? check ordering
print("reads sorted by seq?", all(reads[i][0] <= reads[i+1][0] for i in range(len(reads)-1)))

# routes per cycle
routes = csim.ordered_decode_routes(data, spans)
rcd = collections.Counter(x[3] for x in routes)
print("routes", len(routes), "routes/cycle min/med/max", min(rcd.values()), sorted(rcd.values())[len(rcd)//2], max(rcd.values()))

# expert keys with >=2 route occurrences (arena reuse), same-cycle?
# count distinct (cycle,expert) per block to see if expert reused within cycle
ex_cyc = collections.defaultdict(set)
for _,b,route,c in routes:
    pass
# use demand sets instead
dsets = csim.demand_sets(data)
ex_cyc = collections.defaultdict(set)
for _,b,route,c in routes:
    for key in dsets.get(route, ()):
        ex_cyc[key].add(c)
reused_experts = sum(1 for k,v in ex_cyc.items() if len(v)>=2)
print("arena expert keys", len(ex_cyc), "reused across cycles", reused_experts)

# how many distinct cycles per read expert
print("DONE")
