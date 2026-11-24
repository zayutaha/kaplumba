import numpy as np

class Policy:
    """Tier eviction by expert co-occurrence affinity with the currently active experts.

    FIT-BUDGET SYMMETRY CONTROL for T02-w01-s4. Identical to the winner EXCEPT
    fit() deliberately truncates each layer's supplied training cycles to its
    first half, exactly as score2t.evaluate()'s trainh does:
        cut = index of the decode cycle at floor(#decode/2); keep cycles[:cut]
    Rationale: the scorer's 'cross' config calls fit() on the FULL sc1 trace,
    while the 'sc1'/'sc2' configs call fit() on only the first half of their
    session. This control removes that fit-budget asymmetry to test whether the
    cross > self gap is caused by extra fit data rather than leakage/transfer.

    NOTE: in the sc1/sc2 configs this policy truncates an ALREADY-truncated
    train (trainh output), so those rows are double-truncated and are NOT
    directly comparable to the original winner's sc1/sc2 self-scores.

    Tier victims are scored by sum of co[e, x] over the experts x selected in
    the current cycle at that layer. The k lowest-affinity candidates are
    evicted, with tier-LRU as tie-break (unseen pairs). Arena eviction is
    exactly Today's decayed-count (0.5) rule.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None          # (L, 512, 512) float32 co-selection counts, per layer
        self.marg = None        # (L, 512) float32 marginal selection counts (diagnostic)
        self.cur = {}           # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            # --- ONLY CHANGE vs winner: truncate to first half of supplied cycles ---
            d = [i for i, c in enumerate(cycles) if c[1]]
            cut = d[len(d) // 2] if d else 0
            cycles = cycles[:cut]
            # -----------------------------------------------------------------------
            co, mg = self.co[L], self.marg[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel is sorted unique -> indices unique
                mg[a] += 1.0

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
