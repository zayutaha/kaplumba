import numpy as np
from collections import deque
WINDOW = 1
DECAY = 0.5

class Policy:
    """Quick-tune variant: global co-occurrence, current cycle only."""
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.C = None; self.hist = deque(); self.cur = {}
    def fit(self, train):
        C = np.zeros((512, 512), dtype=np.float32)
        for L, cycles in train.items():
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32); C[np.ix_(a, a)] += 1.0
        self.C = C
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        a = np.asarray(sel, dtype=np.int32); self.cur[L] = a
        self.hist.append(a)
        while len(self.hist) > WINDOW: self.hist.popleft()
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]
    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True
    def tier_victims(self, L, t, cands, k):
        if not cands or k <= 0: return []
        if self.C is None or not self.hist:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        w = np.zeros(512, dtype=np.float32); wt = 1.0
        for arr in reversed(self.hist): w[arr] += wt; wt *= DECAY
        a = np.asarray(cands, dtype=np.int32); aff = self.C[a].dot(w)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
