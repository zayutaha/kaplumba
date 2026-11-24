import numpy as np

# Persistent long-gap EWMA + protection of experts whose predicted next use is near.
DECAY = 0.9
DEFAULT_GAP = 16.0
HORIZON = 3
USE_FIT = True


class Policy:
    def __init__(self, S, T):
        self.c = {}; self.last = {}; self.g = {}; self.seed = {}

    def fit(self, train):
        if not USE_FIT:
            return
        for L, cyc in train.items():
            last = {}; g = {}
            for t, (sel, dec, stats) in enumerate(cyc):
                for e in sel:
                    key = (L, e)
                    prev = last.get(key)
                    if prev is not None:
                        gap = t - prev
                        old = g.get(key)
                        g[key] = gap if old is None else max(gap, DECAY * old)
                    last[key] = t
            for key, val in g.items():
                self.seed[key] = val

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is None:
                self.g[key] = self.seed.get(key, DEFAULT_GAP)
            else:
                gap = t - prev
                old = self.g.get(key)
                self.g[key] = gap if old is None else max(gap, DECAY * old)
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        def flag(e):
            lu = self.last.get((L, e))
            if lu is None:
                return 0
            nxt = lu + self.g.get((L, e), DEFAULT_GAP)
            return 1 if t <= nxt <= t + HORIZON else 0
        return sorted(cands, key=lambda e: (flag(e), c[e]))[:k]
