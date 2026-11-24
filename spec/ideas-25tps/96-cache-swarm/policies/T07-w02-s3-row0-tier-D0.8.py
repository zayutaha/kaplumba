"""T07-w02-s3: row-0 (draft row) pick as a TIER-RETENTION predictor, isolated.

Arena = Today byte-for-byte. tier_keep = Today (keep all, stamp tl).
tier_victims evicts candidates with LOWEST decayed row-0 pick count g[L,e],
tie-broken by tier LRU. g *= DECAY every cycle; on dense decode cycles
g[sel] += stats[2,sel]; prefill / stats=None cycles only decay.
"""

import numpy as np


class Policy:
    DECAY = 0.8
    LAMBDA = 0.0  # 0 => isolated row-0 signal; >0 => blend with co-occurrence affinity

    def __init__(self, S, T):
        self.c = {}       # Today's arena decayed counts
        self.tl = {}      # Today's tier insertion times
        self.g = {}       # per-layer decayed row-0 pick counts
        self.cur = {}     # per-layer current selected experts
        self.co = None    # not used in isolated mode

    def fit(self, train):
        if not self.LAMBDA:
            return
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
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1  # Today, exact
        g = self.g.setdefault(L, np.zeros(513)); g *= self.DECAY
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] == 3:
            g[sel] += stats[2, sel]
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        g = self.g.get(L)
        if g is None or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        score = np.array(g[a], dtype=np.float64)
        if self.LAMBDA and self.co is not None and L < len(self.co):
            x = self.cur.get(L)
            if x is not None and len(x):
                score += self.LAMBDA * self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(score[i]), self.tl.get((L, int(a[i])), -1)))
        return [cands[i] for i in order[:k]]
