"""T07-w01-s5: selective tier admission that adapts to tier size T.

Idea: the smaller the tier, the stricter it should be about which arena
evictions it admits. One-off experts (decayed count c ~ 1) pollute a small
tier; filtering them frees slots for genuinely reusable (hot) experts.
Hypothesis (DERIVED): the optimal admission threshold scales inversely with T.

Implementation:
  c[L]  decayed-count score per expert at layer L (0.5 decay per cycle)
  observe:   c[L] *= 0.5; c[L][sel] += 1 + 2*row0  (with stats), else + 1
  arena victims / tier victims: lowest c first
  tier_keep: admit only if c[L][e] >= theta, theta = 30.0 / max(1, self.T)
             (T=20 -> 1.5 strict, T=30 -> 1.0, T=40 -> 0.75 lenient)
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}

    def _row(self, L):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
        return c

    def observe(self, L, t, sel, dec, stats):
        c = self._row(L)
        c *= 0.5
        if isinstance(stats, np.ndarray):
            c[sel] += 1.0 + 2.0 * stats[2][sel]
        else:
            c[sel] += 1.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        theta = 30.0 / max(1, self.T)
        return bool(self.c[L][e] >= theta)

    def tier_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]
