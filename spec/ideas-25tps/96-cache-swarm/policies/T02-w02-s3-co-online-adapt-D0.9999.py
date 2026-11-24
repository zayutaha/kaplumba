import numpy as np

# Exponential decay applied to the online co-selection matrix. Module-level on
# purpose: score2t.py's Mixed wrapper rebinds this Policy's methods onto itself,
# so instance attributes set only in Policy.__init__ would not be visible here.
D = 0.9999


class Policy:
    """Static co-occurrence tier ordering with an online, decayed update.

    fit() builds the per-layer (512,512) float32 co-selection matrix from the
    training half, exactly as T02-w01-s4-cooccurrence. observe() additionally
    applies a touched-row/column exponential decay D and re-enforces the pairs
    co-selected in the current cycle (no full-matrix decay, to keep CPU low).
    Arena accounting, arena_victims and tier_keep are byte-for-byte Today.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.cur = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0

    def observe(self, L, t, sel, dec, stats):
        # Today's arena count, replicated exactly (Mixed overrides observe).
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        self.cur[L] = a
        co = self.co
        if co is not None and L < len(co) and len(a):
            m = co[L]
            # Touched rows/columns only; diagonal is double-decayed by design.
            m[a, :] *= D
            m[:, a] *= D
            m[np.ix_(a, a)] += 1.0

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
        order = sorted(range(len(cands)),
                       key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
