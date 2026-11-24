"""T02-w03-s1: TRUE per-expert tier LRU.

Today's tier "LRU" stamps tl[(L,e)] only when an expert moves arena->tier, so a
tier HIT never refreshes its recency. Here, observe() detects tier hits using an
exact shadow of the scorer's tier set (self.TI) and re-stamps tl[(L,e)] = t for
every selected expert that is currently tier-resident. Arena eviction, tier
admission and the tier victim ORDER are otherwise byte-for-byte Today's.

Shadow-set invariant (scorer calls observe AFTER `ti -= s; a |= s`):
  observe(): hits = sel & TI (TI still holds last cycle's residents), then
             TI -= sel; A |= sel
  arena_victims(): A -= returned victims (scorer discards them from a)
  tier_keep():     TI.add(e) (scorer adds kept e to ti right after this call)
  tier_victims():  TI -= returned victims (scorer removes them from ti)
So the shadow TI equals the real tier set at every method boundary.
"""
import numpy as np


class Policy:
    RESTAMP = True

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
