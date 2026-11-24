import numpy as np
"""admission only (fully doable today: cached read vs F_NOCACHE read per expert); OS keeps LRU order itself."""
R, K = {VAR}
class Policy:
    def __init__(self, S, T): self.c = {}; self.f = {}; self.tl = {}
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.f.setdefault(L, np.zeros(513)); f *= R; f[sel] += 1
    def keep_copy(self, L, t, e):
        ok = self.f.get(L, np.zeros(513))[e] >= K
        if ok: self.tl[(L, e)] = t
        return ok
    def tier_touch(self, L, t, hits):
        for e in hits: self.tl[(L, e)] = t
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return [cands[i] for i in np.argsort(c[np.asarray(cands, dtype=int)], kind="stable")[:k]]
    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
