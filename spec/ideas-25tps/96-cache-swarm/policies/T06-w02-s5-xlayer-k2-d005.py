import numpy as np
from collections import deque
WINDOW = 2
DECAY = 0.5
K = 2                 # number of earlier layers that feed the cross signal
CROSS_DECAY = 0.5       # distance weight: CROSS_DECAY**(L-1-Lp)
DELTA = 0.05         # weight of normalized cross-layer term

class Policy:
    """Per-layer co-occurrence affinity (T06-w01-s2 base) plus normalized
    multi-layer cross co-occurrence: X[L][e,f] = decay-weighted average over
    earlier layers Lp in [L-K, L-1] of the number of training cycles where
    e@L and f@Lp were both selected (divided by sum of decay weights).
    At tier_victims the query is the union of CURRENT-cycle selected sets of
    those earlier layers (observed time-major), with the same distance decay.
    """
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.C = None; self.X = None
        self.hist = {}; self.cur = {}; self.cur_t = -1

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int)); nl = max(layers) + 1
        self.C = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        self.X = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        for L, cycles in train.items():
            co = self.C[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32); co[np.ix_(a, a)] += 1.0
        for L in range(nl):
            lo = max(0, L - K)
            wts = [CROSS_DECAY ** (L - 1 - Lp) for Lp in range(lo, L)]
            norm = max(1.0, sum(wts))
            x = self.X[L]
            for Lp in range(lo, L):
                w = CROSS_DECAY ** (L - 1 - Lp)
                for (sa, _, _), (sb, _, _) in zip(train.get(L, []), train.get(Lp, [])):
                    a = np.asarray(sa, dtype=np.int32); b = np.asarray(sb, dtype=np.int32)
                    x[np.ix_(a, b)] += w
            x /= np.float32(norm)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        h = self.hist.setdefault(L, deque()); h.append(np.asarray(sel, dtype=np.int32))
        while len(h) > WINDOW: h.popleft()
        if self.cur_t != t:
            self.cur = {}; self.cur_t = t
        self.cur[L] = np.asarray(sel, dtype=np.int32)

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
        if DELTA and L > 0 and self.cur:
            wact = np.zeros(512, dtype=np.float32)
            for Lp in range(max(0, L - K), L):
                arr = self.cur.get(Lp)
                if arr is not None:
                    wact[arr] += CROSS_DECAY ** (L - 1 - Lp)
            aff = aff + DELTA * self.X[L][a].dot(wact)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
