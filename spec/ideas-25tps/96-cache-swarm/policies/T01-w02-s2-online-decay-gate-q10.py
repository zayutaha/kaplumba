import numpy as np
from collections import deque

# Online decayed-frequency admission gate -- PRIMARY config: top q = 10%.
# No fit(): the threshold adapts to the test distribution at run time.
Q = 10


class Policy:
    """Online decayed-count admission gate for the OS-cache tier.

    State (all local so the Mixed(Today) wrapper never sees an empty self.tl):
      c[L]      -- Today's exact arena decayed count (0.5 decay, +1 on selection)
      tl[(L,e)] -- tier insertion time (Today LRU)
      hist[L]   -- rolling window of decayed counts of experts actually evicted
                   from the arena at this layer (the admission candidate pool)

    tier_keep: admit e iff c[L][e] reaches the (1-Q) percentile of the layer's
    currently-active decayed counts (c[L] > 0).  MIN-COUNT FALLBACK: that
    percentile is capped by the (1-Q) percentile of the *evictee* distribution
    `hist[L]`, because a non-selected evictee can never have c > 1.0 while the
    all-positive percentile is typically 1.3-1.8 -- without the cap the gate
    would admit ~0% and the tier would stay empty.  The cap keeps admission
    selective while guaranteeing the tier still fills.  Every decision is
    cached per (L, t) because c[L] is stable within a cycle.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.hist = {}
        self._thr = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        c = self.c[L]
        ce = float(c[e])
        key = (L, t)
        thr = self._thr.get(key)
        if thr is None:
            pos = c[1:][c[1:] > 0]
            thr = float(np.percentile(pos, 100.0 * (1.0 - Q / 100.0))) if pos.size else 0.0
            h = self.hist.get(L)
            if h is not None and len(h) >= 16:
                cap = float(np.percentile(np.asarray(h, dtype=np.float64),
                                          100.0 * (1.0 - Q / 100.0)))
                thr = min(thr, cap)
            else:
                # cold-start prior: evictee decayed counts are bounded by 1.0
                thr = min(thr, 0.75)
            self._thr[key] = thr
        h = self.hist.setdefault(L, deque(maxlen=256))
        h.append(ce)
        if ce >= thr:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
