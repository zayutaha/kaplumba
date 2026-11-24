import numpy as np


class Policy:
    """Top-K compressed co-partner tier eviction (engine-feasible variant of T02-w01-s4).

    fit(train) temporarily builds the full per-layer 512x512 float32 co-selection
    matrix, then DISCARDS it. The only structure kept at run time is, for each
    layer L and expert e, the K=8 experts most often co-selected with e and
    their co-selection counts: two (n_layers, 512, K) arrays.

    Arena eviction is exactly Today (decayed count c *= 0.5; c[sel] += 1).
    tier_keep keeps all evictees and stamps tier-LRU time. At tier eviction the
    score of candidate e is sum over its K stored partners p of
    count[e,p] * (p in the current cycle's selection at layer L); the k lowest
    scores are evicted, with tier-LRU as tie-break.

    DERIVED from score2t.run(): the scorer does `ti -= s` before tier_victims,
    so a tier candidate e is never in the current selection s. Hence e itself
    can never contribute to its own score, and the diagonal of the co matrix is
    excluded from the top-K partner set (it would waste a slot on p=e, where
    (p in sel) is always False).
    """

    K = 8

    def __init__(self, S, T):
        self.c = {}             # arena decayed counts, exactly Today
        self.tl = {}            # tier LRU timestamps, exactly Today
        self.partner = None     # int32 (n_layers, 512, K) top-K co-partner ids
        self.pcount = None      # float32 (n_layers, 512, K) co-counts
        self.cur = {}           # layer -> bool mask (513,) of current selection

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        K = self.K
        self.partner = np.zeros((nl, 512, K), dtype=np.int32)
        self.pcount = np.zeros((nl, 512, K), dtype=np.float32)
        for L, cycles in train.items():
            co = np.zeros((512, 512), dtype=np.float32)  # temporary, discarded
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0
            np.fill_diagonal(co, -1.0)  # exclude self (never a usable partner)
            idx = np.argpartition(-co, K - 1, axis=1)[:, :K]
            val = np.take_along_axis(co, idx, axis=1)
            order = np.argsort(-val, axis=1, kind="stable")
            self.partner[L] = np.take_along_axis(idx, order, axis=1).astype(np.int32)
            self.pcount[L] = np.take_along_axis(val, order, axis=1).astype(np.float32)
            del co

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        mask = self.cur.get(L)
        if mask is None:
            mask = np.zeros(513, dtype=bool)
            self.cur[L] = mask
        mask.fill(False)
        mask[sel] = True

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.partner is None or L >= len(self.partner) or not cands:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        partners = self.partner[L][a]              # (n, K) -- 8-wide, not 512-wide
        weights = self.pcount[L][a]                # (n, K)
        aff = (weights * x[partners]).sum(axis=1)  # score = sum_e,p count[e,p]*(p in sel)
        order = sorted(range(len(a)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
