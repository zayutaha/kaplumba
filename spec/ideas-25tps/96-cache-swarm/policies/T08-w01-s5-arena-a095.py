import numpy as np

# ARENA retained-count decay; tier rule held FIXED at T02-w01-s4 raw co-occurrence.
DECAY = 0.95

class Policy:
    """Arena count decay sweep with the raw co-occurrence tier rule held fixed.

    observe() updates an a-decayed retained count (c *= DECAY; c[sel] += 1) and
    records the current selected set for the co-occurrence tier scorer.
    arena_victims() evicts the lowest a-decayed count (Today's rule at DECAY=0.5).
    tier_keep() is Today's keep-all with LRU bookkeeping. tier_victims() is the
    raw co-selection affinity rule from T02-w01-s4-cooccurrence-raw.py.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.cur = {}
        self.S, self.T = S, T

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= DECAY
        c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
