"""Redundancy-aware arena eviction: prefer arena victims the OS tier already holds.

Mirrors the engine's exclusive-tier bookkeeping with one compact bitmask per
layer.  Bitmap mirrors the scorer's tier set exactly:
  - observe(): clear the bits of this cycle's routed experts (scorer does ti -= s)
  - tier_keep(): set the bit of the expert just dropped from the arena
  - tier_victims(): clear the bits of the experts dropped from the tier
Membership test is O(1): (mask >> e) & 1.

All four methods are defined explicitly because Mixed() copies only methods the
Policy defines; Today's observe()/tier_keep() would otherwise read an
unpopulated self.c / self.tl.
"""
import numpy as np

BONUS = 1.0  # bounded bonus, relative to the 0.5-per-cycle decayed counts


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}       # layer -> decayed frequency counts (today semantics)
        self.tl = {}      # (layer, expert) -> last tier-keep time (today tier LRU)
        self.tmask = {}   # layer -> bitmask of tier-resident experts

    def observe(self, L, t, sel, dec, stats):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
        c *= 0.5
        c[sel] += 1
        # The scorer removes routed experts from the tier before observe.
        m = self.tmask.get(L, 0)
        for e in sel:
            m &= ~(1 << e)
        self.tmask[L] = m

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        m = self.tmask.get(L, 0)
        # A tier-resident candidate is free to drop: the tier copy keeps
        # coverage.  BONUS lifts it above non-resident candidates of similar
        # decayed frequency; decayed count still breaks ties / protects hot ones.
        return sorted(cands, key=lambda e: c[e] + (BONUS if (m >> e) & 1 else 0.0))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.tmask[L] = self.tmask.get(L, 0) | (1 << e)
        return True

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        m = self.tmask.get(L, 0)
        for e in v:
            m &= ~(1 << e)
        self.tmask[L] = m
        return v
