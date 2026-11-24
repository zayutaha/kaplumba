"""T07-w01-s4: reuse score (verify rows + row-0 bonus) drives BOTH arena and tier eviction.

The arena score is Today's decayed count, but when dense verify-row stats are
available the increment is stats[0,sel] (# live verify rows picking e) plus a
2.0 bonus for row 0 (stats[2,sel]). Arena victims are the lowest-score cands.
tier_keep admits all arena evictees; tier victims are the LOWEST-score tier
candidates (instead of Today's LRU insertion time), so statistically hot experts
survive in the tier even if they were inserted long ago.
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}

    def _row(self, L):
        return self.c.setdefault(L, np.zeros(513))

    def observe(self, L, t, sel, dec, stats):
        c = self._row(L)
        c *= 0.5
        if isinstance(stats, np.ndarray):
            c[sel] += stats[0][sel] + 2.0 * stats[2][sel]
        else:
            c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self._row(L)
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        c = self._row(L)
        return sorted(cands, key=lambda e: c[e])[:k]
