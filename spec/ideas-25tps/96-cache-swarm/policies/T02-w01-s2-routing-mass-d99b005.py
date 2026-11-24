import numpy as np

class Policy:
    """Tier eviction by decayed routing/gating-weight mass (lowest mass first).

    Arena eviction is EXACTLY Today's decayed-count (0.5) policy; tier keep is
    Today's (keep all, LRU timestamps).  Only tier_victims changes: instead of
    pure LRU, evict the k candidates with the smallest decayed mass of routing
    weight accumulated on decode cycles, with LRU as tie-break.
    """
    DECAY = 0.99

    def __init__(self, S, T):
        self.c = {}   # Today's decayed pick counts (arena only)
        self.tl = {}  # Today's tier LRU timestamps
        self.m = {}   # decayed routing-weight mass, one vector per layer

    def observe(self, L, t, sel, dec, stats):
        # ---- EXACT Today bookkeeping (arena must not change) ----
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # ---- decayed routing-weight mass ----
        m = self.m.setdefault(L, np.zeros(513)); m *= self.DECAY
        if dec and stats is not None and isinstance(stats, np.ndarray) and stats.ndim == 2:
            m[sel] += stats[1][sel] + 0.05

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        m = self.m.get(L)
        if m is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (m[e], self.tl.get((L, e), -1)))[:k]
