import numpy as np

# Decayed per-(layer, expert) usage count for tier eviction ordering (LFU-style).
DECAY = 0.95


class Policy:
    """Today's arena eviction / tier_keep unchanged; tier victims = lowest decayed usage count,
    ties broken by LRU (self.tl last-touch maintained by Today's tier_keep)."""

    def __init__(self, S, T):
        self.c = {}       # today's arena decayed count (decay 0.5) -- untouched
        self.tl = {}      # today's tier last-touch -- untouched
        self.freq = {}    # decayed long-run usage count for tier ordering

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (keeps arena_victims identical to baseline)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # NEW: decayed usage count for tier eviction ordering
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
