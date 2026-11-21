#!/usr/bin/env python3
"""Microbenchmark of the F3 decision cost and ONLINE predictor RAM.
Does not load the trace. Numbers are MEASURED (python time) / DERIVED (C++ guess)."""
import random, time, json, collections

rng = random.Random(7)
# ONLINE state sizes observed in the full run (result_n2.json values):
#   topsucc entries 12082 (per (block,expert) top-8 successors)
#   gap_hist similar cardinality (~12k (block,expert) keys x ~16 gap buckets)
#   predcycle OFFLINE table ~1M entries (sim artifact, NOT engine state)
NTOK = 12082
NSUCC = 8
first_route = [i * 48 for i in range(367)]
bpos = list(range(48))
pred = {(c, b, e): c + rng.randint(1, 16)
        for c in range(183, 366) for b in range(48) for e in rng.sample(range(512), 20)}

# ONLINE RAM estimate (bytes): topsucc: (b,e)->list[(f,w)]; gap_hist: (b,e)->dict[g->count]
topsucc_bytes = NTOK * (NSUCC * (4 + 8) + 56)          # list overhead + tuples
gaphist_bytes = NTOK * (16 * (8 + 8) + 56)             # ~16 gap buckets
lastsets_bytes = 48 * 8 * 20 * 8                        # last-8 sets/block * ~20 experts
online_mb = (topsucc_bytes + gaphist_bytes + lastsets_bytes) / 1e6
offline_mb = len(pred) * 12 / 1e6

# decision microbenchmark: predcycle.get + first_route lookup + block pos
keys = list(pred.keys())
N = 2000000
t0 = time.time()
acc = 0
for i in range(N):
    b, e = divmod(rng.randrange(48 * 512), 512)
    c = rng.randrange(183, 366)
    pc = pred.get((c, b, e), c + 64)
    fr = first_route[pc] if pc < 367 else 9999
    acc += fr + bpos[b]
dt = time.time() - t0
py_us = dt / N * 1e6
cpp_us_guess = py_us / 75.0   # same Python->C++ factor used in r3-a1.md:127-130

out = dict(
    online_predictor_RAM_MB_est=round(online_mb, 3),
    offline_predcycle_table_MB=round(offline_mb, 2),
    python_decision_us=round(py_us, 4),
    cpp_decision_us_GUESS=round(cpp_us_guess, 5),
    budget_us=5.0,
    meets_budget_guess=(cpp_us_guess < 5.0),
    note="C++ estimate uses ~75x python/cpp factor (GUESS, r3-a1.md:127-130); "
         "decision = one dict lookup + index, O(1).  "
         "ONLINE state excludes the offline predcycle table, which the engine "
         "would compute on the fly and not store for all (cycle,block,expert).")
print(json.dumps(out, indent=1))
open('cpu_ram_result.json', 'w').write(json.dumps(out, indent=1))
