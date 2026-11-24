import numpy as np

# Variant: same-token cross-layer reuse, but hotness tracked PER LAYER.
DECAY = 0.9


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.h = {}          # per-layer decayed cross-layer hotness
        self.cross = np.zeros(513)
        self.last_t = -1

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        h = self.h.setdefault(L, np.zeros(513))
        if t != self.last_t:
            for hh in self.h.values():
                hh *= DECAY
            self.cross[:] = 0
            self.last_t = t
        a = np.asarray(sel, dtype=np.int32)
        h[a] += self.cross[a]
        self.cross[a] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        h = self.h.get(L)
        if h is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (h[e], self.tl.get((L, e), -1)))[:k]
