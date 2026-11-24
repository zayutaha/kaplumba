import numpy as np

# T02-w03-s2: recency-gated decayed frequency tier victim ordering.
# Arena path is byte-for-byte Today; only tier_victims changes.
DECAY = 0.95
FRAC = 0.875


class Policy:
    """Sort tier candidates by frozen tier-entry time (oldest first), take the G oldest,
    then evict the k lowest decayed-frequency entries within that oldest pool.
    FRAC=1.0 => pure LFU (T02-w01-s1). FRAC->0 with G=k => pure LRU (Today)."""

    def __init__(self, S, T):
        self.c = {}       # today's arena decayed count (0.5) -- untouched
        self.tl = {}      # today's tier last-touch -- untouched
        self.freq = {}    # decayed long-run usage count for tier ordering

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.freq.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True

    def tier_victims(self, L, t, cands, k):
        f = self.freq.get(L)
        if f is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        oldest = sorted(cands, key=lambda e: self.tl.get((L, e), -1))
        G = max(k, int(FRAC * len(cands)))
        pool = oldest[:G]
        return sorted(pool, key=lambda e: (f[e], self.tl.get((L, e), -1)))[:k]
