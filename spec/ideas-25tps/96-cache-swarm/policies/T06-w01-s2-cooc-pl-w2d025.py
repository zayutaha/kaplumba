import numpy as np
from collections import deque
WINDOW = 2
DECAY = 0.25
CROSS = 0.0

class Policy:
    """Quick-tune: per-layer co-occurrence, 2-cycle steep-decay window."""
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.C = None; self.X = None
        self.hist = {}; self.prev = {}
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int)); nl = max(layers) + 1
        self.C = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        for L, cycles in train.items():
            co = self.C[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32); co[np.ix_(a, a)] += 1.0
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        h = self.hist.setdefault(L, deque()); h.append(a)
        while len(h) > WINDOW: h.popleft()
        self.prev[L] = a
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]
    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True
    def tier_victims(self, L, t, cands, k):
        if not cands or k <= 0: return []
        a = np.asarray(cands, dtype=np.int32)
        w = np.zeros(512, dtype=np.float32); wt = 1.0
        for arr in reversed(self.hist.get(L, ())): w[arr] += wt; wt *= DECAY
        aff = self.C[L][a].dot(w)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
