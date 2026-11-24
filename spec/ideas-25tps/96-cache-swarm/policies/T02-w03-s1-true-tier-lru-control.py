"""T02-w03-s1 CONTROL: exact shadow bookkeeping, but NO re-stamping on tier hits.

Mirrors score2t's real arena/tier sets in self.A / self.TI:
  - observe() is called by the scorer AFTER `ti -= s; a |= s`, so the shadow TI
    still holds the previous cycle's residents; sel members found there are tier
    hits. Control does NOT re-stamp tl for them (Today behaviour).
  - arena_victims() drops evictees from A; tier_keep() adds to TI; tier_victims()
    drops evictees from TI. This keeps the shadow sets exactly equal to the
    scorer's a/ti at every method boundary.
Arena eviction, tier_keep and tier victim ORDER are byte-for-byte Today's.
"""
import numpy as np


class Policy:
    RESTAMP = False

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.A = {}
        self.TI = {}

    def observe(self, L, t, sel, dec, stats):
        A = self.A.setdefault(L, set())
        TI = self.TI.setdefault(L, set())
        if self.RESTAMP:
            for e in sel:
                if e in TI:
                    self.tl[(L, e)] = t
        TI.difference_update(sel)
        A.update(sel)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.A.setdefault(L, set()).difference_update(v)
        return v

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.TI.setdefault(L, set()).add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        self.TI.setdefault(L, set()).difference_update(v)
        return v
