import numpy as np

# EWMA inter-arrival next-use prediction for ARENA eviction.
# Keep Today's decayed-count ordering, but PROTECT an arena candidate whose
# predicted next use (last_use + EWMA gap) lands within the next HORIZON cycles.
ALPHA = 0.5
DEFAULT_GAP = 16.0
HORIZON = 3
MIN_USES = 1
USE_FIT = True


class Policy:
    def __init__(self, S, T):
        self.c = {}        # Today's decayed arena count (kept exactly)
        self.last = {}     # (L, e) -> last use cycle in current trace
        self.ema = {}      # (L, e) -> EWMA inter-arrival gap
        self.seed = {}     # (L, e) -> EWMA gap from fit(train)
        self.nuse = {}     # (L, e) -> uses in current trace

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
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            key = (L, e)
            self.nuse[key] = self.nuse.get(key, 0) + 1
            prev = self.last.get(key)
            if prev is None:
                self.ema[key] = self.seed.get(key, DEFAULT_GAP)
            else:
                gap = t - prev
                old = self.ema.get(key)
                self.ema[key] = gap if old is None else ALPHA * gap + (1.0 - ALPHA) * old
            self.last[key] = t

    def _protected(self, L, e, t):
        key = (L, e)
        if self.nuse.get(key, 0) < MIN_USES:
            return 0
        lu = self.last.get(key)
        if lu is None:
            return 0
        nxt = lu + self.ema.get(key, DEFAULT_GAP)
        return 1 if t <= nxt <= t + HORIZON else 0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: (self._protected(L, e, t), c[e]))[:k]
