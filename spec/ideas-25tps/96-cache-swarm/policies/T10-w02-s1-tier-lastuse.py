import numpy as np


class Policy:
    """Tier victim key = per-layer last-use recency (engine-native LRU semantics).

    Arena eviction is byte-for-byte Today (decayed count c *= 0.5; c[sel] += 1;
    evict lowest c). tier_keep is byte-for-byte Today (admit every evictee,
    stamp tl[(L,e)] = t). The only change: tier_victims orders candidates by
    the last cycle t at which expert e was SELECTED in that same layer,
    tie-broken by Today's admission stamp tl[(L,e)]. No cross-layer signal.
    """

    def __init__(self, S, T):
        self.c = {}                       # layer -> decayed arena counts (Today)
        self.tl = {}                      # (layer, expert) -> admission cycle (Today)
        self.last = {}                    # layer -> np array[513] of last selection cycle

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        last = self.last.setdefault(L, np.full(513, -1, dtype=np.int64))
        last[sel] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        last = self.last.get(L)
        if last is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        order = sorted(range(len(cands)),
                       key=lambda i: (int(last[cands[i]]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
