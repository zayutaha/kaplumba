"""T05-w01-s4: predicted-next-use TIER eviction, arena unchanged (Today).

last[e] + EWMA(inter-use gap) estimates the next use of expert e; tier victims
are the candidates with the LARGEST predicted next use (Belady-like).
Arena decayed-count observe/arena_victims are replicated verbatim from Today
because the scorer's Mixed wrapper replaces Today.observe when we define one.
"""
import numpy as np

class Policy:
    ALPHA = 0.30
    G0 = 12.0

    def __init__(self, S, T):
        self.c = {}
        self.last = {}
        self.gap = {}
        self.fit_last = {}
        self.fit_gap = {}

    def fit(self, train):
        for L, cyc in train.items():
            for t, (sel, dec, stats) in enumerate(cyc):
                for e in sel:
                    key = (L, e)
                    prev = self.fit_last.get(key)
                    if prev is not None:
                        g = t - prev
                        if 0 < g < 200:
                            old = self.fit_gap.get(key, float(g))
                            self.fit_gap[key] = (1 - self.ALPHA) * old + self.ALPHA * g
                    self.fit_last[key] = t
        for key, g in self.fit_gap.items():
            self.gap[key] = g

    def observe(self, L, t, sel, dec, stats):
        # verbatim Today decayed-count arena state
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        # long-horizon reuse tracking
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is not None:
                g = t - prev
                if 0 < g < 200:
                    old = self.gap.get(key, float(g))
                    self.gap[key] = (1 - self.ALPHA) * old + self.ALPHA * g
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_victims(self, L, t, cands, k):
        al, gp0, last, gap = self.ALPHA, self.G0, self.last, self.gap
        def score(e):
            key = (L, e)
            return last.get(key, t) + gap.get(key, gp0)
        return sorted(cands, key=score, reverse=True)[:k]
