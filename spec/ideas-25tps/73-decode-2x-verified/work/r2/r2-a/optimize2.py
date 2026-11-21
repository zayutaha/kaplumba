#!/usr/bin/env python3
"""Corrected slot allocator: for each lambda, each pool picks the GLOBAL
argmin of misses(k) + lam*k*slot_bytes (argmax for the inverse sabotage).
Binary search lambda, then local exchange refinement to satisfy byte budget."""
import pickle, sys
sys.path.insert(0, "work/r2/r2-a")
import r2a

S = pickle.load(open("work/r2/r2-a/state.pkl", "rb"))
curves = S["curves"]; pools = S["pools"]; sb = S["slot_bytes"]
TB = S["total_bytes"]; base = S["base_slots"]

def mc(p, c):
    return r2a.misses_curve(curves, p, c)

MAXN = {p: min(curves[p]["distinct"] + 5, 2500) for p in pools}
# precompute miss(k) for all k per pool (dict lookup is cheap)
MISS = {p: [mc(p, k) for k in range(MAXN[p] + 1)] for p in pools}

def cost(n):
    return sum(n[p] * sb[p] for p in pools)
def totmiss(n):
    return sum(MISS[p][n[p]] for p in pools)

def alloc(lam, maximize=False, min_slots=1):
    n = {}
    for p in pools:
        vals = [MISS[p][k] + (lam * sb[p] * k) * (-1 if maximize else 1)
                for k in range(min_slots, MAXN[p] + 1)]
        # maximize: want max(MISS - lam*sb*k); minimize: min(MISS + lam*sb*k)
        j = (max if maximize else min)(range(len(vals)), key=lambda i: vals[i])
        n[p] = min_slots + j
    return n

def optimize(maximize=False, min_slots=1):
    # scan lambda on log grid, keep feasible (cost<=TB) allocation with min slack
    lams = [-10 ** (-8 + 11 * i / 3000) for i in range(3001)] if maximize else \
           [10 ** (-8 + 11 * i / 3000) for i in range(3001)]
    best = None
    for lam in lams:
        n = alloc(lam, maximize, min_slots)
        c = cost(n)
        if c <= TB + 1e-6:
            slack = TB - c
            if best is None or slack < best[0]:
                best = (slack, dict(n))
    n = best[1]
    # local exchange refinement: single-slot transfers, cost<=TB, improve objective
    sign = -1 if maximize else 1
    improved = True
    while improved:
        improved = False
        obj = totmiss(n)
        for a in pools:
            for r in pools:
                if a == r or n[r] <= min_slots or n[a] >= MAXN[a]:
                    continue
                if cost(n) + sb[a] - sb[r] > TB + 1e-6:
                    continue
                trial = dict(n); trial[a] += 1; trial[r] -= 1
                if sign * (totmiss(trial) - obj) < -1e-9:
                    n = trial; improved = True; break
            if improved: break
    # spend leftover bytes on best marginal gain (or worst for sabotage)
    improved = True
    while improved:
        improved = False
        order = sorted(pools, key=lambda q: (MISS[q][n[q]] - MISS[q][n[q]+1])
                       * (1 if maximize else -1))
        for p in order:
            if n[p] < MAXN[p] and cost(n) + sb[p] <= TB + 1e-6:
                n[p] += 1; improved = True; break
    return n

if __name__ == "__main__":
    print("baseline miss", totmiss(base), "cost", cost(base))
    bn = optimize(False)
    print("BEST   ", [bn[p] for p in pools], "cost", round(cost(bn)),
          "miss", totmiss(bn), "delta", round(100*(totmiss(bn)/totmiss(base)-1),2), "%")
    inv = optimize(True)
    print("INVERSE", [inv[p] for p in pools], "cost", round(cost(inv)),
          "miss", totmiss(inv), "delta", round(100*(totmiss(inv)/totmiss(base)-1),2), "%")
    # save for r2a.py to import
    pickle.dump(dict(best=bn, inv=inv, base_miss=totmiss(base),
                     best_miss=totmiss(bn), inv_miss=totmiss(inv)),
                open("work/r2/r2-a/split.pkl", "wb"))
