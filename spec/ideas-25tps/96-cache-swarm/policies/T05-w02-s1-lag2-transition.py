import numpy as np

class Policy:
    """PROBE: tier eviction by DIRECTED lag-2 transition affinity (sel_t -> sel_{t+2}).

    Same mechanics as the lag-1 policy but the transition matrix accumulates
    x at cycle t paired with e at cycle t+2.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.trans = None
        self.cur = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.trans = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            tr = self.trans[L]
            hist = []
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                if not len(a):
                    hist = []
                    continue
                if len(hist) >= 2 and hist[-2] is not None:
                    tr[np.ix_(hist[-2], a)] += 1.0
                hist.append(a)
                if len(hist) > 2:
                    hist.pop(0)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.trans is None or L >= len(self.trans) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.trans[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
