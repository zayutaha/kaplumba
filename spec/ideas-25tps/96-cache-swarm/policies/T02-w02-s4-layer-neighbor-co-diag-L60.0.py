import numpy as np

LAMBDA = 60.0

class Policy:
    """Tier victims: own-layer co-affinity (current cycle) + neighbor-layer
    co-affinity from the most recently observed active sets of L-1 and L+1.

    Under the scorer's time-major order, self.last[L-1] is cycle t of layer L-1
    and self.last[L+1] is cycle t-1 of layer L+1 when deciding at (L, t): a
    one-cycle lookahead signal from the lower layer. Each neighbor term is
    normalized by its active-set size so scales stay comparable with own.
    Arena eviction and tier_keep are byte-for-byte identical to Today.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None            # (n_layers, 512, 512) float32 co-selection counts
        self.cur = {}             # layer -> int32 array of current cycle's sel
        self.last = {}            # layer -> int32 array of most recently observed sel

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
                co[np.ix_(a, a)] += 1.0     # sel sorted unique -> indices unique

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        x = np.asarray(sel, dtype=np.int32)
        self.cur[L] = x
        self.last[L] = x

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        if self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = np.zeros(len(cands), dtype=np.float64)
        x = self.cur.get(L)
        if x is not None and len(x):
            aff += self.co[L][a][:, x].sum(axis=1)
        for Ln in (L - 1, L + 1):
            xn = self.last.get(Ln)
            if xn is not None and len(xn):
                aff += LAMBDA * (self.co[L][a][:, xn].sum(axis=1) / len(xn))
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
