"""T02-w01-s3 control: identical replicated bookkeeping, Today's exact tier LRU."""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.g = {}
        self.now = 0

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            self.g[e] = self.now

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
