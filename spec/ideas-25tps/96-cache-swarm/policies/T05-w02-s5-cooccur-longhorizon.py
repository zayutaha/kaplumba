import numpy as np

# Blend of (a) same-cycle co-selection affinity (winner T02-w01-s4) and
# (b) a long-horizon decayed per-(layer, expert) usage counter.
# Both components are rank-normalized over the candidate set before blending,
# so they are on a comparable [0, 1] scale. LAMBDA == 0 reproduces the winner
# exactly (dedicated branch, byte-identical ordering).
DECAY = 0.95
LAMBDA = 0.25


def _ranknorm(v):
    """Tie-aware rank normalization of a 1-D array to [0, 1]. Monotonic:
    preserves ordering and ties, so LAMBDA=0 is identical to raw ordering."""
    n = len(v)
    if n == 0:
        return v
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + (j - 1)) / (n - 1)
        i = j
    return ranks


class Policy:
    """Tier victims ranked by co_aff_norm + LAMBDA * f_norm.

    co[] fit, arena_victims, tier_keep and the base co-affinity calculation are
    identical to T02-w01-s4-cooccurrence.py. observe() additionally maintains a
    slow-decay usage counter f per (layer, expert). tier_victims ranks cands by
    the normalized blend, with tier-LRU tie-break.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None          # (L, 512, 512) float32 co-selection counts, per layer
        self.marg = None        # (L, 512) float32 marginal selection counts (diagnostic)
        self.cur = {}           # layer -> np.int32 array of currently selected experts
        self.freq = {}          # layer -> float64 slow-decay usage count (513)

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
                co[np.ix_(a, a)] += 1.0     # sel is sorted unique -> indices unique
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

        # CONTROL: LAMBDA == 0 -> exact winner ordering (co affinity, tier-LRU tie).
        if LAMBDA == 0.0:
            order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
            return [cands[i] for i in order[:k]]

        f = self.freq.get(L)
        if f is None:
            order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
            return [cands[i] for i in order[:k]]

        aff_n = _ranknorm(aff.astype(np.float64))
        f_n = _ranknorm(np.asarray([f[e] for e in cands], dtype=np.float64))
        score = aff_n + LAMBDA * f_n
        order = sorted(range(len(cands)), key=lambda i: (score[i], self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
