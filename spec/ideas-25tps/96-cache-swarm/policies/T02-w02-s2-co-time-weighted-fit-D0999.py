import numpy as np

DECAY = 0.999

class Policy:
    """Tier eviction by recency-weighted co-occurrence affinity with the active experts.
    Arena eviction is byte-for-byte Today's decayed-count rule. Only fit() differs
    from T02-w01-s4-cooccurrence-raw: each training cycle i of a layer with n cycles
    contributes w_i = DECAY^(n-1-i), so the newest cycle has weight 1 and every layer
    gets a comparable total weight ~1/(1-DECAY)."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None          # (L, 512, 512) float32 co-selection counts, per layer
        self.marg = None        # (L, 512) float32 marginal selection counts
        self.cur = {}           # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], self.marg[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)   # newest cycle -> 1.0, comparable total per layer
                co[np.ix_(a, a)] += np.float32(w)
                mg[a] += np.float32(w)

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
