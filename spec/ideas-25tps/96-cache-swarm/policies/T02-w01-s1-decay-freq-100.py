import numpy as np

DECAY = 1.0


class Policy:
    """Quick-sweep variant: decay-freq with DECAY=1.0 (pure cumulative count)."""

    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.freq = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.freq.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True

    def tier_victims(self, L, t, cands, k):
        f = self.freq.get(L)
        if f is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (f[e], self.tl.get((L, e), -1)))[:k]
