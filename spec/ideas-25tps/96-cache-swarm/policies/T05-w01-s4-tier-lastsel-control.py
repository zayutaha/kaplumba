"""T05-w01-s4 CONTROL: tier victims by age since last SELECTION (pure LRU-ish),
arena = verbatim Today. Tests that arena replication is faithful.
"""
import numpy as np

class Policy:
    def __init__(self, S, T):
        self.c = {}; self.last = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        for e in sel:
            self.last[(L, e)] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_victims(self, L, t, cands, k):
        last = self.last
        return sorted(cands, key=lambda e: t - last.get((L, e), t), reverse=True)[:k]
