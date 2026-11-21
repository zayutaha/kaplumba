#!/usr/bin/env python3
"""Tighten the oracle admission bound: always admit real-cache hits (they are
free), and iterate the next-use-before-eviction rule to a fixed point."""
import sys, collections
import csim, oracle
from admit import (keys_of, phys_mb, build_nextuse, shadow_evict, real_evict,
                   decide_from_evict, INF)
import admit

TRACE = sys.argv[1]; C = 2.5e9
data = csim.load(TRACE)
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]; cyc = csim.assign_cycles(reads, spans, seq_idx=0)
admit._CYC = cyc; admit._NCYC = len(spans)
occ = oracle.build_occ(reads); nu = build_nextuse(reads, occ)

def sim_with_hits(reads, C, decision):
    cache = collections.OrderedDict(); used = 0
    fast = [False]*len(reads); hits = [False]*len(reads)
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        hit = all(k in cache for k in keys)
        hits[i] = hit
        if not decision[i]:
            continue
        fast[i] = hit
        for k in keys:
            if k in cache: cache.move_to_end(k)
            else: cache[k] = sz; used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False); used -= v
    return fast, hits

# start admit-all
d = [True]*len(reads)
for it in range(8):
    f, h = sim_with_hits(reads, C, d)
    p = phys_mb(f, reads, cyc)
    ev = real_evict(reads, C, d)
    d2 = decide_from_evict(reads, nu, ev, use_real_hit=True, hit_list=h)
    f2, h2 = sim_with_hits(reads, C, d2)
    p2 = phys_mb(f2, reads, cyc)
    print("it%d phys %.2f Fnocharge %.3f hits %.3f -> next phys %.2f Fnocharge %.3f" %
          (it, p, 1-sum(d)/len(d), sum(h)/len(h), p2, 1-sum(d2)/len(d2)), flush=True)
    if d2 == d:
        print("FIXED POINT %.2f" % p2, flush=True); break
    d = d2
