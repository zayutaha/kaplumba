import numpy as np

class Policy:
    """Ghost / second-chance tier admission.

    Arena logic identical to Today (decayed counts, evict lowest).
    Tier admission requires demonstrated repeat behaviour: a first-time arena
    evictee is dropped; an expert previously dropped by tier_keep or previously
    evicted by tier_victims (ghost) is admitted. Tier victim selection is LRU.
    All four methods are implemented locally so none fall back to Today's
    wrapper state.
    """
    def __init__(self, S, T):
        self.c = {}                 # decayed arena counts (Today)
        self.tl = {}                # (L, e) -> last tier insertion time (Today LRU)
        self.ghost = {}             # L -> set of experts evicted from tier by us
        self.dropped = {}           # L -> set of experts declined by tier_keep

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.ghost.setdefault(L, set())
        self.dropped.setdefault(L, set())

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        g = self.ghost.setdefault(L, set())
        d = self.dropped.setdefault(L, set())
        if e in g or e in d:
            self.tl[(L, e)] = t
            return True
        d.add(e)
        return False

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        self.ghost.setdefault(L, set()).update(v)
        return v
