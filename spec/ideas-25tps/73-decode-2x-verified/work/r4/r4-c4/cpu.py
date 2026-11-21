#!/usr/bin/env python3
"""Measure pure-Python per-decision cost of F4 feature extraction + scoring."""
import sys, time, collections, numpy as np, csim, f4_learned as F
data = csim.load(sys.argv[1])
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
pm = F.pool_index_of(data)
d = collections.defaultdict(set)
for arr in (data["rmiss"], data["rhit"]):
    for (sq, b, e, rt, sl), c in zip(arr, csim.assign_cycles(arr, spans)):
        if c >= 0:
            d[(c, b)].add(e)
d = {k: tuple(v) for k, v in d.items()}
t = time.perf_counter_ns()
Xr = F.extract_read_features(reads, cyc, d, pm, len(spans))
dt_feat = time.perf_counter_ns() - t
w = np.random.default_rng(0).standard_normal(9)
t = time.perf_counter_ns()
z = Xr @ w
dt_score = time.perf_counter_ns() - t
t = time.perf_counter_ns()
Xa, keys, acyc, routes = F.extract_arena_features(data, spans, pm)
dt_afeat = time.perf_counter_ns() - t
print("reads", len(reads), "arena_rows", len(Xa))
print("PC feature extract %.3f us/dec" % (dt_feat / len(reads) / 1000))
print("PC linear score   %.3f us/dec" % (dt_score / len(reads) / 1000))
print("PC TOTAL          %.3f us/dec" % ((dt_feat + dt_score) / len(reads) / 1000))
print("ARENA feature extract %.3f us/dec" % (dt_afeat / len(Xa) / 1000))
