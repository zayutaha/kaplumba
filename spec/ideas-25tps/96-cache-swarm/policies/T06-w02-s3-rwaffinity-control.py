import numpy as np
from collections import deque
WINDOW = 2
DECAY = 0.5
CROSS = 0.0
MODE = "uniform"   # uniform | raw | sqrt | topk
EPS = 1e-6

class Policy:
    """Per-layer co-occurrence affinity with routing-weight-weighted active set.

    Active expert x in the 2-cycle window carries weight window_decay * T(routing[x]),
    where T is the MODE-specific transform of the routing weight stats[1][x].
    Control (uniform) reproduces the baseline exactly.
    """
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.C = None; self.X = None
        self.hist = {}; self.prev = {}
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int)); nl = max(layers) + 1
        self.C = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        self.X = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        for L, cycles in train.items():
            co = self.C[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32); co[np.ix_(a, a)] += 1.0
        for L in range(1, nl):
            x = self.X[L]
            for (sa, _, _), (sb, _, _) in zip(train.get(L - 1, []), train.get(L, [])):
                a = np.asarray(sa, dtype=np.int32); b = np.asarray(sb, dtype=np.int32)
                x[np.ix_(a, b)] += 1.0
    def _transform(self, rw):
        # rw: 1-D float array of routing weights for one cycle's active experts.
        if MODE == "uniform":
            return np.ones_like(rw)
        if MODE == "raw":
            return rw / (rw.mean() + EPS)
        if MODE == "sqrt":
            s = np.sqrt(rw)
            return s / (s.mean() + EPS)
        if MODE == "topk":
            out = np.zeros_like(rw)
            n = len(rw)
            idx = np.arange(n) if n <= 8 else np.argpartition(rw, -8)[-8:]
            out[idx] = rw[idx] / (rw[idx].mean() + EPS)
            return out
        return np.ones_like(rw)
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2:
            rw = np.clip(np.asarray(stats[1][a], dtype=np.float64), 0.0, None)
        else:
            rw = np.ones(len(a), dtype=np.float64)
        h = self.hist.setdefault(L, deque()); h.append((a, self._transform(rw)))
        while len(h) > WINDOW: h.popleft()
        self.prev[L] = a
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]
    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True
    def tier_victims(self, L, t, cands, k):
        if not cands or k <= 0: return []
        a = np.asarray(cands, dtype=np.int32)
        w = np.zeros(512, dtype=np.float64); wt = 1.0
        for arr, tw in reversed(self.hist.get(L, ())):
            w[arr] += wt * tw; wt *= DECAY
        aff = self.C[L][a].dot(w)
        if CROSS and 0 < L < len(self.X) and L - 1 in self.prev:
            aff = aff + CROSS * self.X[L][a][:, self.prev[L - 1]].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
