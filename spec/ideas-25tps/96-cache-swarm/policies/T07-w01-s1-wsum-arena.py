"""T07-w01-s1: routing-weight SUM as the arena reuse signal.

Only the arena score changes vs today. Tier behaviour (keep-all + LRU) is
inherited from the scorer's Today/Mixed wrapper (no tier methods defined here).

For each layer keep a decayed score c (halved each cycle). On a decode cycle
with full verify stats (np.ndarray [3,512]), credit each selected expert by its
routing-weight sum stats[1,e] rather than a flat +1. On prefill / stats=None
cycles fall back to +1 per selected expert, exactly like today's decayed count.
Victims = the k lowest-score experts among the arena candidates.
"""
import numpy as np


class Policy:
    def __init__(self, S, T):
        self.c = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        if isinstance(stats, np.ndarray):
            for e in sel:
                c[e] += float(stats[1][e])
        else:
            c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]
