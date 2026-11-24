import numpy as np

class Policy:
    DECAY = 0.99
    GSCALE = 10.0
    BETA = 0.05

    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.m = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        m = self.m.setdefault(L, np.zeros(513)); m *= self.DECAY
        if dec and stats is not None and isinstance(stats, np.ndarray) and stats.ndim == 2:
            m[sel] += self.GSCALE * stats[1][sel] + self.BETA

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        m = self.m.get(L)
        if m is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (m[e], self.tl.get((L, e), -1)))[:k]
