import numpy as np

HORIZON = 1
DECAY = 1.0
ARENA_MIX = 0.0     # 0 = Today arena exactly
ONLINE = False      # update transition matrix from test-time observations


class Policy:
    """Per-layer directed successor model: W[f,e] ~ how often e appears in a
    future cycle given f appears now. Tier victims = lowest predicted future
    demand sum_{f in current sel} W[f,e]. Arena stays byte-for-byte Today."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = None
        self.cur = {}
        self.prev = {}

    def fit(self, train):
        W = {}
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            m = np.zeros((512, 512), dtype=np.float32)
            for h in range(1, HORIZON + 1):
                d = np.float32(DECAY ** (h - 1))
                for i in range(len(cycles) - h):
                    a = cycles[i][0]
                    b = cycles[i + h][0]
                    m[np.ix_(a, b)] += d
            W[L] = m
        self.W = W

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        if self.W is not None and L in self.W:
            p = self.prev.get(L)
            if p is not None:
                if ONLINE:
                    self.W[L][np.ix_(p, sel)] += np.float32(1.0)
            self.prev[L] = np.asarray(sel, dtype=np.int32)
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def _demand(self, L, cands):
        W = self.W.get(L) if self.W is not None else None
        x = self.cur.get(L)
        if W is None or x is None or len(x) == 0 or not len(cands):
            return None
        a = np.asarray(cands, dtype=np.int32)
        return W[a][:, x].sum(axis=1)

    def tier_victims(self, L, t, cands, k):
        d = self._demand(L, cands)
        if d is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        order = sorted(range(len(cands)), key=lambda i: (float(d[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
