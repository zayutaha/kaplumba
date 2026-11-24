import numpy as np
class Policy:
    """baseline copy (should score == today)"""
    def __init__(self, S, T): self.c = {}
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
    def arena_victims(self, L, t, cands, k): c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]
