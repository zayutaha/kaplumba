import numpy as np


class Policy:
    """Static co-occurrence matrix, decayed ACTIVE-WINDOW query.

    fit(): per-layer static (512,512) float32 co-selection counts, exactly as
    T02-w01-s4-cooccurrence (cooccurrence-raw).

    observe(): keeps Today's arena count EXACTLY (c *= 0.5; c[sel] += 1) and
    maintains a per-layer decayed activity vector act[L] *= RHO; act[L][sel] += 1.

    tier_victims(): rank candidates by co[L][cands] @ act[L] ascending, with
    Today LRU timestamp tl[(L,e)] as tie-break; evict k lowest.
    """
    RHO = 0.85

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.act = {}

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
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        act = self.act.setdefault(L, np.zeros(512, dtype=np.float32))
        act *= self.RHO
        act[sel] += 1.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.act.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a] @ x
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
