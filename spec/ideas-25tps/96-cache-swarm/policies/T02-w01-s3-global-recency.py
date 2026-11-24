"""T02-w01-s3: cross-layer GLOBAL last-use tier eviction ordering.

Arena eviction is byte-for-byte Today's decayed-count rule (replicated locally
because overriding observe() replaces Today's observe in the Mixed wrapper).
Tier keep is also Today.  Only the tier victim ORDER changes: instead of the
frozen (L,e) time at which an expert was moved arena->tier, rank tier residents
by the last cycle in which that expert was used IN ANY LAYER (time-major
monotonic clock), with Today's frozen local timestamp as tie-break.
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}          # Today's arena decayed counts
        self.tl = {}         # Today's (layer, expert) -> arena->tier move time
        self.g = {}          # expert -> global last-use time (all layers)
        self.now = 0         # time-major monotonic observe counter

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        now = self.now
        # EXACT Today arena bookkeeping
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        g = self.g
        for e in sel:
            g[e] = now

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        g = self.g
        tl = self.tl
        return sorted(cands, key=lambda e: (g.get(e, -1), tl.get((L, e), -1)))[:k]
