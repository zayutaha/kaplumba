import numpy as np

# Ablation: ignore last_use; evict candidates with the LARGEST EWMA inter-arrival
# gap (the rarest/reused-least-often experts), keep short-gap experts.
ALPHA = 0.5
DEFAULT_GAP = 16.0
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
        return sorted(cands, key=lambda e: self.ema.get((L, e), DEFAULT_GAP), reverse=True)[:k]
