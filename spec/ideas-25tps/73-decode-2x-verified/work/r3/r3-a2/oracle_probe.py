#!/usr/bin/env python3
"""Diagnostics for the R3a oracle-admission bound: is 724.6 a fair upper bound?
Runs several perfect-knowledge admission rules under fixed OS LRU, C=2.5 GB.
"""
import sys, bisect, collections
import csim, oracle
from admit import (keys_of, phys_mb, sim_admit, build_nextuse, shadow_evict,
                   real_evict, decide_from_evict, INF)

TRACE = sys.argv[1]
C = 2.5e9
data = csim.load(TRACE)
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
import admit
admit._CYC = cyc; admit._NCYC = len(spans)
occ = oracle.build_occ(reads)
nu = build_nextuse(reads, occ)
f_bel = oracle.belady_fast(reads, C, occ)
p_bel = phys_mb(f_bel, reads, cyc)
p_base = phys_mb(sim_admit(reads, C, lambda *a: True), reads, cyc)
print("baseline %.2f  Belady %.2f" % (p_base, p_bel), flush=True)

# (0) primary oracle: shadow + feedback (recompute)
ev_s = shadow_evict(reads, C)
d1 = decide_from_evict(reads, nu, ev_s)
f1 = sim_admit(reads, C, lambda i, r, h, c, x: d1[i])
print("oracle shadow %.2f  F_NOCACHE share %.3f" %
      (phys_mb(f1, reads, cyc), 1 - sum(d1) / len(d1)), flush=True)
d = d1
for it in range(4):
    ev = real_evict(reads, C, d)
    d2 = decide_from_evict(reads, nu, ev)
    f2 = sim_admit(reads, C, lambda i, r, h, c, x: d2[i])
    print("  feedback it%d %.2f  F_NOCACHE share %.3f" %
          (it, phys_mb(f2, reads, cyc), 1 - sum(d2) / len(d2)), flush=True)
    if d2 == d: break
    d = d2

# (A) admit iff region is EVER reused (nu < INF), ignore eviction timing
dA = [nu[i] < INF for i in range(len(reads))]
fA = sim_admit(reads, C, lambda i, r, h, c, x: dA[i])
print("oracle A ever-reused %.2f  F_NOCACHE share %.3f" %
      (phys_mb(fA, reads, cyc), 1 - sum(dA) / len(dA)), flush=True)

# (B) admit iff Belady serves this read fast (region is in optimal cache)
dB = list(f_bel)
fB = sim_admit(reads, C, lambda i, r, h, c, x: dB[i])
print("oracle B belady-hit-only %.2f  F_NOCACHE share %.3f" %
      (phys_mb(fB, reads, cyc), 1 - sum(dB) / len(dB)), flush=True)

# (C) admit iff real hit OR Belady-hit (protect hits, skip only Belady-cold misses)
def dec_C():
    dec = [False] * len(reads)
    cache = collections.OrderedDict(); used = 0
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        hit = all(k in cache for k in keys)
        dec[i] = hit or f_bel[i]
        if not dec[i]:
            continue
        for k in keys:
            if k in cache: cache.move_to_end(k)
            else: cache[k] = sz; used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False); used -= v
    return dec
dC = dec_C()
fC = sim_admit(reads, C, lambda i, r, h, c, x: dC[i])
print("oracle C hit-or-belady %.2f  F_NOCACHE share %.3f" %
      (phys_mb(fC, reads, cyc), 1 - sum(dC) / len(dC)), flush=True)

# (D) value-aware greedy: at each miss, admit iff the LRU victims we would evict
#     have no future use while the incoming keys do. Uses nu (perfect future).
def dec_D():
    cache = collections.OrderedDict(); used = 0
    dec = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        hit = all(k in cache for k in keys)
        if hit:
            dec[i] = True
        else:
            newval = sum(1 for k in keys if nu[i] < INF)   # incoming keys reused?
            need = used + len(keys) * sz - C
            victims = []
            tmp = used
            for k in list(cache.keys()):
                if tmp <= C: break
                v = cache[k]
                victims.append((k, v)); tmp -= v
            oldval = 0
            for k, _ in victims:
                arr = occ.get(k)
                if arr:
                    j = bisect.bisect_right(arr, i) - 1
                    if j + 1 < len(arr):
                        oldval += 1
            dec[i] = newval > oldval
        if not dec[i]:
            continue
        for k in keys:
            if k in cache: cache.move_to_end(k)
            else: cache[k] = sz; used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False); used -= v
    return dec
dD = dec_D()
fD = sim_admit(reads, C, lambda i, r, h, c, x: dD[i])
print("oracle D value-aware %.2f  F_NOCACHE share %.3f" %
      (phys_mb(fD, reads, cyc), 1 - sum(dD) / len(dD)), flush=True)

# (E) per-read one-step greedy with 1-cycle lookahead under 'admit-all':
#     admit a miss iff it is used again within the same decode cycle (or any future).
dE = []
for i, r in enumerate(reads):
    keys, _ = keys_of(r)
    # next use within next 1728 reads (~one cycle) or INF
    best = INF
    for k in keys:
        arr = occ.get(k)
        if arr:
            j = bisect.bisect_right(arr, i) - 1
            if j + 1 < len(arr) and arr[j + 1] - i <= 1728:
                best = min(best, arr[j + 1])
    dE.append(best < INF)
fE = sim_admit(reads, C, lambda i, r, h, c, x: dE[i])
print("oracle E next-use-in-cycle %.2f  F_NOCACHE share %.3f" %
      (phys_mb(fE, reads, cyc), 1 - sum(dE) / len(dE)), flush=True)
