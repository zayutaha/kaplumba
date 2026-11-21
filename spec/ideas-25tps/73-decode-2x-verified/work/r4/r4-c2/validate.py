#!/usr/bin/env python3
"""Validate pagecache_pred harness: feed LRU / Belady / random pred values and
check it reproduces csim.pagecache_sim and oracle.belady_fast."""
import sys, bisect, collections, random
import numpy as np
import csim, oracle
import temporal
from temporal import phys_split_test, C_FLOOR

trace = sys.argv[1]
data = csim.load(trace)
spans,_ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
occ = oracle.build_occ(reads)

def true_nu(i, r):
    keys,_ = oracle.region_keys(r)
    # use the lead-expert region's true next use (same convention as pred)
    k = keys[0]
    arr = occ.get(k)
    if not arr: return temporal.INF
    j = bisect.bisect_right(arr, i)-1
    return arr[j+1] if j+1 < len(arr) else temporal.INF

# LRU prediction = predict next use = now (oldest pred = LRU victim)
temporal.PRED_CACHE = collections.defaultdict(dict)
for i,r in enumerate(reads):
    temporal.PRED_CACHE[(r[5],r[6])][i] = i  # LRU
fast,_ = temporal.pagecache_pred(reads, cyc, None, C_FLOOR)
s = csim.summarize(fast, reads, cyc, "harness LRU")
dp,sp,_ = phys_split_test(fast, reads, cyc)
print("HARNESS LRU all-cycle %.3f (expect 739.528)  test %.3f" % (s["phys_mb"], dp+sp))

# Belady prediction = true next use
temporal.PRED_CACHE = collections.defaultdict(dict)
for i,r in enumerate(reads):
    temporal.PRED_CACHE[(r[5],r[6])][i] = true_nu(i,r)
fast,_ = temporal.pagecache_pred(reads, cyc, None, C_FLOOR)
s = csim.summarize(fast, reads, cyc, "harness Belady")
dp,sp,_ = phys_split_test(fast, reads, cyc)
print("HARNESS BELADY all-cycle %.3f (oracle.py 451.1)  test %.3f" % (s["phys_mb"], dp+sp))

# Random prediction (sabotage reference)
rng = random.Random(0)
temporal.PRED_CACHE = collections.defaultdict(dict)
for i,r in enumerate(reads):
    temporal.PRED_CACHE[(r[5],r[6])][i] = i + rng.random()*20000
fast,_ = temporal.pagecache_pred(reads, cyc, None, C_FLOOR)
s = csim.summarize(fast, reads, cyc, "harness random")
dp,sp,_ = phys_split_test(fast, reads, cyc)
print("HARNESS RANDOM all-cycle %.3f  test %.3f" % (s["phys_mb"], dp+sp))
