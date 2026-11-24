import numpy as np

# Variant A: exponential time-decay of training co-occurrence counts.
# Cycle i of n contributes weight DECAY^(n-1-i): recent cycles count more.
DECAY = 0.99


class Policy:
    """Tier eviction by time-decayed co-selection affinity with the active experts.
    Arena eviction is byte-for-byte Today's decayed-count rule."""

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None          # (L, 512, 512) float32 weighted co-selection counts
        self.cur = {}           # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += DECAY ** (n - 1 - i)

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
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
