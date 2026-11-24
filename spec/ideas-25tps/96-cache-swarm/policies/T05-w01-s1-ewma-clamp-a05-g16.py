import numpy as np

# EWMA inter-arrival next-use prediction for ARENA eviction.
# Belady with clamping: predicted next-use p = last_use + EWMA gap; if p is already
# in the past (overdue / dormant), treat it as infinitely far -> evict it FIRST.
# Otherwise evict the largest p (furthest predicted future use).
ALPHA = 0.5
DEFAULT_GAP = 16.0
BIG = 10 ** 6
USE_FIT = True


class Policy:
    def __init__(self, S, T):
        self.last = {}
        self.ema = {}
        self.seed = {}

    def fit(self, train):
        if not USE_FIT:
            return
        for L, cyc in train.items():
            last = {}
            ema = {}
            for t, (sel, dec, stats) in enumerate(cyc):
                for e in sel:
                    key = (L, e)
                    prev = last.get(key)
                    if prev is not None:
                        gap = t - prev
                        old = ema.get(key)
                        ema[key] = gap if old is None else ALPHA * gap + (1.0 - ALPHA) * old
                    last[key] = t
            for key, g in ema.items():
                self.seed[key] = g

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
            p = (t + DEFAULT_GAP) if lu is None else (lu + g)
            if p < t:
                p = BIG
            return p
        return sorted(cands, key=want, reverse=True)[:k]
