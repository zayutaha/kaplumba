"""T05-w01-s4: long-horizon predicted-next-use TIER EVICTION (arena unchanged).

For each (layer, expert) an EWMA of the inter-use gap is learned from fit(train)
and updated online in observe(). Tier victims are ranked by

    score(e) = age_since_last_use(e) + BETA * EWMA_gap(e)

and the LARGEST scores are evicted (Belady-like: experts whose long-run reuse
interval is large are predicted to be needed far in the future, even if used
recently). Arena decayed-count observe/arena_victims are replicated verbatim
from Today because the scorer's Mixed wrapper replaces Today.observe whenever
a policy defines observe(); this keeps arena eviction exactly as Today.

Tuned by --quick sweeps: BETA=0.8, G0=16, ALPHA=0.10.
"""
import numpy as np

class Policy:
    ALPHA = 0.10
    G0 = 16.0
    GAPCAP = 40.0
    BETA = 0.80

    def __init__(self, S, T):
        self.c = {}
        self.last = {}
        self.gap = {}
        self.fit_last = {}
        self.fit_gap = {}

    def fit(self, train):
        for L, cyc in train.items():
            for t, (sel, dec, stats) in enumerate(cyc):
                for e in sel:
                    key = (L, e)
                    prev = self.fit_last.get(key)
                    if prev is not None:
                        g = t - prev
                        if 0 < g < 200:
                            old = self.fit_gap.get(key, float(g))
                            self.fit_gap[key] = (1 - self.ALPHA) * old + self.ALPHA * g
                    self.fit_last[key] = t
        self.gap.update(self.fit_gap)

    def observe(self, L, t, sel, dec, stats):
        # verbatim Today decayed-count arena state (arena eviction unchanged)
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        # long-horizon reuse statistics from the online half
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is not None:
                g = t - prev
                if 0 < g < 200:
                    old = self.gap.get(key, float(g))
                    self.gap[key] = (1 - self.ALPHA) * old + self.ALPHA * g
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_victims(self, L, t, cands, k):
        last, gap = self.last, self.gap
        b, gp0, cap = self.BETA, self.G0, self.GAPCAP
        def score(e):
            key = (L, e)
            return (t - last.get(key, t)) + b * min(gap.get(key, gp0), cap)
        return sorted(cands, key=score, reverse=True)[:k]
