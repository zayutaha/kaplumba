import math
import numpy as np

# Admission gate: keep the top KEEP_FRAC of this cycle's arena evictees, ranked
# by training co-occurrence affinity with the experts active NOW at this layer.
KEEP_FRAC = 0.55


class Policy:
    """Selective tier admission by expert co-occurrence affinity.

    Today admits EVERY arena evictee into the OS-cache tier, so the tier fills
    with one-hit experts that never return. Here an evictee earns a tier slot
    only if its training co-selection affinity with the experts active in the
    current cycle at this layer is high relative to its fellow evictees.
    Arena eviction (decayed count 0.5) and tier eviction (today's frozen-time
    LRU) are reproduced locally and are otherwise unchanged.
    """

    def __init__(self, S, T):
        self.c = {}                 # per-layer decayed counts (Today arena)
        self.tl = {}                # (layer, expert) -> tier insertion time (Today LRU)
        self.co = None              # (layer, 512, 512) training co-selection counts
        self.cur = {}               # layer -> experts selected in the current cycle
        self.victims = ()           # arena evictees of the current (L, t)
        self.vscore = {}            # admission score of each evictee

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel is sorted and unique

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.victims = v
        x = self.cur.get(L)
        if self.co is None or L >= len(self.co) or x is None or not len(x):
            self.vscore = {e: 0.0 for e in v}
        else:
            co = self.co[L]
            self.vscore = {e: float(co[e][x].sum()) for e in v}
        return v

    def tier_keep(self, L, t, e):
        v = self.victims
        admit = True
        if len(v) > 1:
            se = self.vscore.get(e, 0.0)
            better = sum(1 for x in v if self.vscore.get(x, 0.0) > se)
            admit = better < max(1, int(math.ceil(KEEP_FRAC * len(v))))
        if admit:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
