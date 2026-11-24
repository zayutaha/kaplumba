import numpy as np

BETA = 0.75
DECAY = 0.99

class Policy:
    """Tier eviction by co-occurrence affinity, with neighbor-layer POOLING of
    the training matrices (not of the query, cf. T02-w02-s4).

    fit() builds per-layer time-weighted co matrices exactly as the champion
    T02-w02-s2: each training cycle i contributes DECAY^(n-1-i) on np.ix_(a,a).
    Then, as a separate array, pool[L] = (1-BETA)*co[L] +
    BETA*0.5*(co[L-1] + co[L+1]), using only the existing neighbor at the two
    boundaries. BETA=0 reproduces the champion exactly (pool IS co).

    observe / arena_victims / tier_keep / tier_victims are byte-for-byte the
    champion: decayed arena counts, arena sort on c, tier_last-write times,
    raw affinity to the current active set, evict k lowest aff with tier-LRU
    tie-break.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None            # (L, 512, 512) float32 per-layer co counts
        self.pool = None          # (L, 512, 512) float32 neighbor-pooled co
        self.cur = {}             # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], None
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)   # newest cycle -> 1.0, comparable total per layer
                co[np.ix_(a, a)] += np.float32(w)

        if BETA == 0.0:
            self.pool = self.co               # exact champion identity
        else:
            pool = (1.0 - BETA) * self.co
            for L in range(nl):
                add = np.zeros((512, 512), dtype=np.float32)
                found = 0
                for Ln in (L - 1, L + 1):
                    if 0 <= Ln < nl:
                        add += self.co[Ln]
                        found += 1
                if found:
                    pool[L] += np.float32(BETA * 0.5) * add
            self.pool = pool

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
        if x is None or self.pool is None or L >= len(self.pool) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.pool[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
