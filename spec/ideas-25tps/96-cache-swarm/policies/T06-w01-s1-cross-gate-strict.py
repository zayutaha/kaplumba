import numpy as np

# Strict cross-layer gate: only cross-layer-hot experts are admitted to the tier.
DECAY = 0.95
CROSS_DECAY = 0.9


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.f = {}
        self.xh = {}
        self.cross = np.zeros(513)
        self.last_t = -1

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.f.setdefault(L, np.zeros(513)); f *= DECAY
        xh = self.xh.setdefault(L, np.zeros(513))
        if t != self.last_t:
            for v in self.xh.values():
                v *= CROSS_DECAY
            self.cross[:] = 0
            self.last_t = t
        a = np.asarray(sel, dtype=np.int32)
        f[a] += 1.0
        xh[a] += self.cross[a]
        self.cross[a] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return bool(self.xh[L][e] > 0.0)

    def tier_victims(self, L, t, cands, k):
        f = self.f.get(L)
        if f is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (f[e], self.tl.get((L, e), -1)))[:k]
