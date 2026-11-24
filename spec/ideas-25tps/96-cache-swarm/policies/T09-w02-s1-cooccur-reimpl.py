import heapq
import numpy as np


class Policy:
    """Independent reimplementation of T02-w01-s4 (co-occurrence tier eviction).

    Semantics are the same as the original, but the code path is deliberately
    different:
      * the per-layer co matrix is built with np.add.at on FLATTENED pair
        indices instead of co[np.ix_(a, a)] += 1;
      * the currently active expert set is stored as a boolean mask instead of
        an int32 index array;
      * victim selection uses heapq.nsmallest instead of sorted()[:k].

    All five methods are implemented here so that, under the scorer's Mixed
    wrapper, every piece of state lives on the policy instance (no split
    state between Today and the wrapped Policy).
    """

    NEXP = 512

    def __init__(self, S, T):
        self.arena_ct = {}        # layer -> float64 decayed arena counts
        self.tier_lru = {}        # (layer, expert) -> last-touched time
        self.co = None            # (L, 512, 512) float32 co-selection counts
        self.active_mask = {}     # layer -> bool mask of currently selected experts

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        layers = [k for k in train if isinstance(k, int)]
        if not layers:
            return
        nlayer = max(layers) + 1
        co = np.zeros((nlayer, self.NEXP, self.NEXP), dtype=np.float32)
        for L in layers:
            mat = co[L]
            flat_view = mat.reshape(-1)          # contiguous -> writable view
            for sel, dec, stats in train[L]:
                idx = np.asarray(sel, dtype=np.int64)
                if idx.size == 0:
                    continue
                ii, jj = np.meshgrid(idx, idx, indexing="ij")
                pair = ii.ravel() * self.NEXP + jj.ravel()
                np.add.at(flat_view, pair, np.float32(1.0))
        self.co = co

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.arena_ct.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        mask = np.zeros(self.NEXP, dtype=bool)
        mask[np.asarray(sel, dtype=np.int64)] = True
        self.active_mask[L] = mask

    # -------------------------------------------------------- arena_victims
    def arena_victims(self, L, t, cands, k):
        c = self.arena_ct[L]
        return heapq.nsmallest(k, cands, key=lambda e: (float(c[e]), e))

    # ------------------------------------------------------------ tier_keep
    def tier_keep(self, L, t, e):
        self.tier_lru[(L, e)] = t
        return True

    # --------------------------------------------------------- tier_victims
    def tier_victims(self, L, t, cands, k):
        mask = self.active_mask.get(L)
        if mask is None or self.co is None or L >= len(self.co) or not cands:
            return heapq.nsmallest(
                k, cands, key=lambda e: (self.tier_lru.get((L, e), -1), e)
            )
        arr = np.asarray(cands, dtype=np.int64)
        aff = self.co[L][arr][:, mask].sum(axis=1)
        ranked = [
            (float(aff[i]), self.tier_lru.get((L, e), -1), e)
            for i, e in enumerate(cands)
        ]
        return [e for _, _, e in heapq.nsmallest(k, ranked)]
