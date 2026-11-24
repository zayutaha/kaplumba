import numpy as np

DECAY = 0.99
MU = 0.25  # weight of the normalised forward next-cycle demand channel


class Policy:
    """Champion co-affinity tier eviction + a TIME-WEIGHTED forward-transition channel.

    fit(): champion co[L][np.ix_(a,a)] += 0.99^(n-1-i) AND, for each consecutive
    training cycle pair (i, i+1) at that layer, tr[L][np.ix_(sel_i, sel_{i+1})]
    += 0.99^(n-1-i).  tier_victims(): score = co_s/mean(co_s) + MU*tr_s/mean(tr_s),
    where tr_s = tr[L][cur][:, cands].sum(0) is predicted next-cycle demand.
    MU=0 must reproduce the champion (72.54) exactly.
    All other methods are byte-for-byte Today / champion.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.tr = None
        self.cur = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.tr = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            co, tr = self.co[L], self.tr[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)
                co[np.ix_(a, a)] += np.float32(w)
                if i + 1 < n:
                    b = np.asarray(cycles[i + 1][0], dtype=np.int32)
                    tr[np.ix_(a, b)] += np.float32(w)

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
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        co_s = self.co[L][a][:, x].sum(axis=1)
        tr_s = self.tr[L][x][:, a].sum(axis=0) if MU else np.zeros(len(cands), dtype=np.float32)
        score = co_s / max(float(co_s.mean()), 1e-6) + MU * tr_s / max(float(tr_s.mean()), 1e-6)
        order = sorted(range(len(cands)), key=lambda i: (float(score[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
