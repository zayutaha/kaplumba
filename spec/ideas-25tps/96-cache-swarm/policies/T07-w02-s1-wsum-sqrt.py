import numpy as np

class Policy:
    """Co-occurrence tier eviction with query-time stats-weighted active experts.

    fit(train) accumulates per-layer co-selection counts of expert pairs.
    observe() records the CURRENT cycle's dense stats vector per layer while
    reproducing Today's decayed-count arena bookkeeping exactly.
    tier_victims() scores each tier candidate e by sum over currently selected
    experts x of co[L][e,x] * w[x], where w comes from the current cycle's
    dense stats (routing-weight sum here), mean-normalized over sel so it is
    scale-comparable to the unweighted 72.05 co-occurrence baseline.
    Arena eviction and tier_keep are exactly Today's.
    """
    WROW = 1        # 0 = rows picking, 1 = routing-weight sum, 2 = row0 pick
    SQRT = True     # compress weight dynamic range before mean-normalizing

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None           # (L, 512, 512) float32 co-selection counts
        self.cur = {}            # layer -> np.int32 array of currently selected experts
        self.stat = {}           # layer -> current dense np[3,512] stats or None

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
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape == (3, 512):
            self.stat[L] = stats
        else:
            self.stat[L] = None             # prefill / no dense stats -> unweighted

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
            m = float(v.mean())
            if m > 1e-12:
                w = v / m
        aff = (self.co[L][a][:, x] * w[None, :]).sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
