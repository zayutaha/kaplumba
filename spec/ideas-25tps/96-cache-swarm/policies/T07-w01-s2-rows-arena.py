"""T07-w01-s2: arena reuse score = # live verify rows that picked the expert.

Isolates the row-count signal (stats[0]) from routing-weight magnitude (stats[1],
team s1) and row-0 presence (stats[2], team s3). Tier behaviour is left to Today
(keep all evicted, LRU tier) so ONLY the arena score changes.
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        if isinstance(stats, np.ndarray) and stats.ndim == 3 and stats.shape[0] >= 1:
            c[sel] += stats[0][sel]          # rows picking each selected expert
        else:
            c[sel] += 1                       # stats=None / prefill: +1 per selected expert

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]
