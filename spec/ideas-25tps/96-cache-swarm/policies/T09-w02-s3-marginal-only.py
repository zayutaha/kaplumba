import numpy as np


class Policy:
    """VERIFIER: is the 512x512 co-occurrence matrix actually needed?

    Test whether a single scalar per (layer, expert) -- the STATIC fit-time
    training marginal selection frequency -- captures T02-w01-s4's gain.

    fit(train): per-layer marginal selection count over ALL supplied training
      cycles (both decode and prefill).  Also a GLOBAL marginal (sum over all
      layers) used as a fallback for experts never seen at a given layer.

    Arena eviction, observe()'s decayed count, and tier_keep are EXACTLY Today.
    The ONLY behavioural change is tier_victims: evict the k candidates with
    the LOWEST training marginal count (global marginal when the per-layer
    count is 0), LRU (self.tl) tie-break.

    No co-selection matrix; ~512 floats/layer instead of ~512*512.  Deliberately
    distinct from decay-freq (T02-w01-s1): SCALAR STATIC fit-time marginal, not
    an online decayed count.
    """

    def __init__(self, S, T):
        self.c = {}          # Today's arena decayed count (0.5) -- untouched
        self.tl = {}         # Today's tier last-touch -- untouched
        self.marg = {}       # layer -> np.zeros(512) training marginal count
        self.global_marg = np.zeros(512, dtype=np.float64)

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        for L in layers:
            m = np.zeros(512, dtype=np.float64)
            for sel, dec, stats in train[L]:
                if sel:
                    np.add.at(m, np.asarray(sel, dtype=np.int64), 1.0)
            self.marg[L] = m
            self.global_marg += m

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (keeps arena_victims identical to baseline)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        m = self.marg.get(L)
        if m is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        g = self.global_marg
        # Lowest training marginal count first; fall back to the global marginal
        # for experts never selected at this layer during training; LRU tie-break.
        return sorted(cands, key=lambda e: (float(m[e]) if m[e] > 0 else float(g[e]),
                                             self.tl.get((L, e), -1)))[:k]
