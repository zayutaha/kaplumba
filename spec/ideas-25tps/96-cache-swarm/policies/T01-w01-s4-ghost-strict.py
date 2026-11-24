import numpy as np

class Policy:
    """Strict variant: admit to tier only if expert is in ghost (previously
    evicted from tier by tier_victims). First-time AND previously-dropped
    arena evictees are declined. Arena / tier LRU logic identical to Today.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.ghost = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.ghost.setdefault(L, set())

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if e in self.ghost.setdefault(L, set()):
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        self.ghost.setdefault(L, set()).update(v)
        return v
