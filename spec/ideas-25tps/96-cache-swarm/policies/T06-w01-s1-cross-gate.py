import numpy as np

# Cross-layer hotness used only as a tier_keep gate; tier eviction by per-layer
# decayed frequency (known-good sub-signal in this family).
DECAY = 0.95
CROSS_DECAY = 0.9


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.f = {}          # per-layer decayed frequency
        self.xh = {}         # per-layer decayed same-token cross-layer count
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
        # keep if cross-layer-hot OR reasonably frequent at this layer
        return bool(self.xh[L][e] > 0.0 or self.f[L][e] >= 1.0)

    def tier_victims(self, L, t, cands, k):
        f = self.f.get(L)
        if f is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (f[e], self.tl.get((L, e), -1)))[:k]
