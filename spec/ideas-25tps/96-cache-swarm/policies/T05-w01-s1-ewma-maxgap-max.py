import numpy as np

# Persistent long-gap EWMA: g[e] = max(gap, DECAY * g[e]); remembers the 5-50 cycle tail.
# Evict the candidate with the LARGEST predicted next-use = last_use + g.
DECAY = 0.9
DEFAULT_GAP = 16.0
USE_FIT = True


class Policy:
    def __init__(self, S, T):
        self.last = {}; self.g = {}; self.seed = {}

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
        return sorted(cands, key=lambda e: self.last.get((L, e), 0) + self.g.get((L, e), DEFAULT_GAP), reverse=True)[:k]
