"""T01-w01-s2: recency-window admission gate for the OS-cache tier.

Arena = Today (decayed-count, factor 0.5, evict lowest). Tier = LRU insertion time.
Only change vs Today: an arena-evicted expert is admitted to the tier iff it was
referenced within the last W cycles (primary W=64). Stale evictees are dropped.

Safe pattern: implement ALL four hooks with our own state so the Mixed wrapper
never falls back to Today's methods on its empty self.tl / self.c.
"""
import numpy as np

W = 64  # recency window in cycles (primary setting)


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}       # decayed reference counts, per layer (Today arena)
        self.tl = {}      # tier insertion time, per (layer, expert) (Today tier LRU)
        self.last = {}    # last reference cycle, per layer -> {expert: t}

    def observe(self, L, t, sel, dec, stats):
        # Today's arena observation.
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        # Record recency for every expert referenced this cycle (prefill + decode).
        last = self.last.setdefault(L, {})
        for e in sel:
            last[e] = t

    def arena_victims(self, L, t, cands, k):
        # Today's arena: evict the lowest decayed-count candidates.
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        # Admit only if referenced within the last W cycles.
        last_e = self.last.get(L, {}).get(e, -10**9)
        if t - last_e <= W:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        # Today's tier: evict oldest tier-insertion time.
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
