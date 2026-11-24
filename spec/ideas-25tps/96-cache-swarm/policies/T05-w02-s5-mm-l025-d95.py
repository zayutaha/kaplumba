import numpy as np

DECAY = 0.95
LAMBDA = 0.25


def _minmax(v):
    lo = float(v.min()); hi = float(v.max())
    if hi <= lo:
        return np.zeros(len(v), dtype=np.float64)
    return (v.astype(np.float64) - lo) / (hi - lo)


class Policy:
    """Min-max normalization variant (robustness check). Rest identical."""
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.co = None; self.marg = None
        self.cur = {}; self.freq = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], self.marg[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0
                mg[a] += 1.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.freq.setdefault(L, np.zeros(513, dtype=np.float64)); f *= DECAY; f[sel] += 1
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
        if LAMBDA == 0.0:
            order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
            return [cands[i] for i in order[:k]]
        f = self.freq.get(L)
        if f is None:
            order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
            return [cands[i] for i in order[:k]]
        score = _minmax(aff) + LAMBDA * _minmax(np.asarray([f[e] for e in cands], dtype=np.float64))
        order = sorted(range(len(cands)), key=lambda i: (score[i], self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
