"""T07-w01-s3: row-0 (draft-row) pick bonus in the arena score.

stats[2, e] == 1 iff the first verify row ("draft" row) picked expert e this cycle.
Hypothesis (DERIVED): a draft-row pick is a leading indicator of which experts stay
hot, so protecting such experts from arena eviction raises the hit rate.

Only the arena score changes: tier_keep / tier_victims are intentionally left to
Today (keep-all tiers, LRU tier eviction) via the scorer's Mixed wrapper.
"""

import numpy as np


class Policy:
    B = 2.0  # bonus for a draft-row (row 0) pick

    def __init__(self, S, T):
        self.c = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        if isinstance(stats, np.ndarray):
            c[sel] += 1.0 + self.B * stats[2][sel]
        else:
            c[sel] += 1.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]
