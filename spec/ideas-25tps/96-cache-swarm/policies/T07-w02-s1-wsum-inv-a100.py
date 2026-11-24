import numpy as np

class Policy:
    """Co-occurrence tier eviction; active experts weighted by current dense stats.

    w = (1-ALPHA) + ALPHA * q, where q is the selected-expert stats signal
    mean-normalized over sel (or its mean-normalized inverse when INV).
    ALPHA=1 recovers the plain stats-weighted variant.
    """
    WROW = 1        # 0 = rows picking, 1 = routing-weight sum, 2 = row0 pick
    ALPHA = 1.0  
    INV = True 
    SQRT = False

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.cur = {}
        self.stat = {}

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
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape == (3, 512):
            self.stat[L] = stats
        else:
            self.stat[L] = None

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
        w = np.ones(len(x), dtype=np.float64)
        st = self.stat.get(L)
        if st is not None:
            v = np.asarray(st[self.WROW][x], dtype=np.float64)
            if self.WROW == 2:
                v = 1.0 + v
            if self.SQRT:
                v = np.sqrt(np.maximum(v, 0.0))
            if self.INV:
                v = 1.0 / np.maximum(v, 1e-9)
            m = float(v.mean())
            if m > 1e-12:
                w = (1.0 - self.ALPHA) + self.ALPHA * (v / m)
        aff = (self.co[L][a][:, x] * w[None, :]).sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
