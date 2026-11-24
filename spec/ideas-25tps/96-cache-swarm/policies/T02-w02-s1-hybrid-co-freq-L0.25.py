import numpy as np

# Rank-blend of the two best wave01 tier signals:
#   affinity = sum(co[L][cand][sel] for sel in current cycle's active experts)  (T02-w01-s4)
#   decayed usage frequency f[L][e]                                            (T02-w01-s1)
# Scales differ, so both are converted to ascending ranks WITHIN the candidate set,
# then combined into victim key = ra + LAMBDA*rf (smallest key evicted first).
DECAY = 0.95
LAMBDA = 0.25


class Policy:
    """Tier victims by rank-blend of co-occurrence affinity and decayed usage frequency.
    Arena eviction and tier_keep are byte-for-byte Today's rules; only tier_victims changes."""

    def __init__(self, S, T):
        self.c = {}      # Today's arena decayed count (0.5) -- untouched
        self.tl = {}     # Today's tier last-touch -- untouched
        self.co = None   # (L, 512, 512) float32 co-selection counts, per layer
        self.cur = {}    # layer -> np.int32 array of currently selected experts
        self.f = {}      # decayed usage-frequency vector per layer (0.95)

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel is sorted unique -> indices unique

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1  # EXACT Today arena accounting
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        f = self.f.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        f = self.f.get(L)
        if x is None or f is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)   # raw co-occurrence affinity
        fa = f[a]                               # decayed usage frequency
        n = len(cands)
        ra = np.empty(n, dtype=np.float64)
        rf = np.empty(n, dtype=np.float64)
        ra[np.argsort(aff, kind="stable")] = np.arange(n)
        rf[np.argsort(fa, kind="stable")] = np.arange(n)
        keys = ra + LAMBDA * rf
        order = sorted(range(n), key=lambda i: (float(keys[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
