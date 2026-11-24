import numpy as np


class Policy:
    """DIAGNOSTIC ONLY (not the official T09-w02-s3 result): per-layer marginal
    with NO global fallback -- absent experts get score 0 (evicted first)."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.marg = {}

    def fit(self, train):
        for L in train:
            m = np.zeros(512, dtype=np.float64)
            for sel, dec, stats in train[L]:
                if sel:
                    np.add.at(m, np.asarray(sel, dtype=np.int64), 1.0)
            self.marg[L] = m

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        m = self.marg.get(L)
        if m is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (float(m[e]), self.tl.get((L, e), -1)))[:k]
