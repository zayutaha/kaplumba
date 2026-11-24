import numpy as np

# Grid axes: future-horizon length, per-horizon geometric decay, and
# per-training-cycle recency weight (older cycles down-weighted as REC**(n-1-i)).
HORIZON = 2
DECAY = 0.85
REC = 0.999


class Policy:
    """Per-layer directed successor model for TIER eviction only.

    fit: W[L][f,e] += REC**(n-1-i) * DECAY**(h-1) for every training pair
    (sel_i, sel_{i+h}), h = 1..HORIZON (f in sel_i, e in sel_{i+h}).
    At test time a tier candidate e is scored by the demand from the experts
    active now: sum_{f in cur_sel} W[L][f,e]; the k lowest are evicted with
    tier-LRU as tie-break. Arena state/eviction and tier_keep are Today's
    byte-for-byte.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = None
        self.cur = {}

    def fit(self, train):
        W = {}
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            m = np.zeros((512, 512), dtype=np.float32)
            n = len(cycles)
            for i in range(n):
                a = np.asarray(cycles[i][0], dtype=np.int32)
                if not len(a):
                    continue
                w = float(REC) ** (n - 1 - i)
                for h in range(1, HORIZON + 1):
                    j = i + h
                    if j >= n:
                        break
                    b = np.asarray(cycles[j][0], dtype=np.int32)
                    if not len(b):
                        continue
                    m[np.ix_(a, b)] += np.float32(w * (DECAY ** (h - 1)))
            W[L] = m
        self.W = W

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
        W = self.W.get(L) if self.W is not None else None
        x = self.cur.get(L)
        if W is None or x is None or len(x) == 0 or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        d = W[a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(d[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
