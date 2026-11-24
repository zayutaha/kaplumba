"""T02-w01-s3 variant B: GLOBAL last-use + per-(layer,expert) reuse-gap EMA.

Same exact Today arena/tier bookkeeping as variant A.  Tier victim order ranks
by predicted next-use = global last use + EMA of this layer's reuse interval;
largest predicted time evicted first.  Today's timestamp breaks ties.
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}          # Today's arena decayed counts
        self.tl = {}         # Today's (layer, expert) -> arena->tier move time
        self.g = {}          # expert -> global last-use time (all layers)
        self.last = {}       # (layer, expert) -> last local use time
        self.eg = {}         # (layer, expert) -> EMA reuse gap
        self.now = 0

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        now = self.now
        # EXACT Today arena bookkeeping
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        g = self.g; last = self.last; eg = self.eg
        for e in sel:
            key = (L, e)
            prev = last.get(key)
            if prev is not None:
                gap = now - prev
                old = eg.get(key)
                eg[key] = gap if old is None else 0.5 * old + 0.5 * gap
            last[key] = now
            g[e] = now

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        g = self.g; eg = self.eg; tl = self.tl
        return sorted(cands, key=lambda e: (-(g.get(e, -1) + eg.get((L, e), 0.0)), tl.get((L, e), -1)))[:k]
