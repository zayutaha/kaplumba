import numpy as np

# Reuse-distance-gated tier admission (T10-w01-s2, theme ENGINE FEASIBILITY).
# Arena logic and tier victim logic are EXACTLY Today; only tier_keep changes.
# We keep an arena-evictee in the OS tier iff its predicted remaining reuse
# distance is short: (EMA inter-arrival gap - age since last use) <= H.
# Uses only past/present cycles observed by observe(). O(1) per eviction.
BETA = 0.3        # weight of the newest inter-arrival sample in the EWMA
H = 10.0           # tier retention horizon, in cycles (tunable)
PRIOR = 16.0      # gap prior before any inter-arrival is observed
MODE = "horizon"  # "horizon" | "abs" | "ratio"


class Policy:
    """Today's arena (decayed count, evict lowest) + Today's tier LRU victims,
    but admit an arena-evicted expert to the OS tier only if its observed reuse
    interval predicts a near-term return (short remaining reuse distance)."""

    def __init__(self, S, T):
        self.c = {}     # Today arena decayed count, per layer
        self.tl = {}    # tier last-admission time -> LRU victim ordering
        self.last = {}  # (L, e) -> cycle of most recent reference
        self.ema = {}   # (L, e) -> EWMA inter-arrival gap
        self.lastg = {} # e -> cycle of most recent reference anywhere
        self.emag = {}  # e -> global (across-layer) EWMA gap

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is not None:
                g = t - prev
                old = self.ema.get(key)
                self.ema[key] = g if old is None else (1.0 - BETA) * old + BETA * g
            self.last[key] = t
            prevg = self.lastg.get(e)
            if prevg is not None:
                g = t - prevg
                oldg = self.emag.get(e)
                self.emag[e] = g if oldg is None else (1.0 - BETA) * oldg + BETA * g
            self.lastg[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        key = (L, e)
        g = self.ema.get(key)
        if g is None:
            g = self.emag.get(e, PRIOR)
        lu = self.last.get(key)
        age = (t - lu) if lu is not None else PRIOR
        if MODE == "abs":
            keep = g <= H
        elif MODE == "ratio":
            keep = age <= H * g
        else:  # horizon: predicted remaining reuse distance g - age is short
            keep = (g - age) <= H
        if keep:
            self.tl[(L, e)] = t
        return keep

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
