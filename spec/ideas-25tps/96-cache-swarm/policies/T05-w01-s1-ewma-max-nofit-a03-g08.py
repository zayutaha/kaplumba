import numpy as np

# Online-only ablation: no fit; evict the LARGEST predicted next-use
# last_use + EWMA gap, alpha 0.3, generous default gap 8.
ALPHA = 0.3
DEFAULT_GAP = 8.0
USE_FIT = False


class Policy:
    def __init__(self, S, T):
        self.last = {}
        self.ema = {}
        self.seed = {}

    def fit(self, train):
        return

    def observe(self, L, t, sel, dec, stats):
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is None:
                self.ema[key] = self.seed.get(key, DEFAULT_GAP)
            else:
                gap = t - prev
                old = self.ema.get(key)
                self.ema[key] = gap if old is None else ALPHA * gap + (1.0 - ALPHA) * old
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        def want(e):
            key = (L, e)
            g = self.ema.get(key, DEFAULT_GAP)
            lu = self.last.get(key)
            return (t + DEFAULT_GAP) if lu is None else (lu + g)
        return sorted(cands, key=want, reverse=True)[:k]
