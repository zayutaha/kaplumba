import numpy as np


class Policy:
    """Overfitting probe: STATIC arena eviction by training-cycle expert frequency.

    fit(train) sees ONLY training cycles (scorer source, evaluate()):
      - self modes (sc1/sc2): the first half of that scenario's cycles
      - cross mode: ALL of sc1
    For each layer we count every expert id appearing in every training cycle's
    `sel`, for BOTH decode and prefill cycles. Weight is 1 for all cycles
    (no decode x2) to keep the probe simple and its interpretation clean.

    arena_victims() returns the k arena candidates with the LOWEST train count,
    tie-broken by ascending expert id. The priority array is fixed after fit:
    no online learning, no decay, no use of test observations.

    Deliberately does NOT define tier_keep / tier_victims: the scorer's Mixed
    wrapper inherits Today's tier behaviour (keep all, LRU tier victims), and
    Today's decayed-count observe remains active. Therefore the ONLY difference
    vs the baseline is the arena eviction ordering. This is a verifier / red-team
    probe of whether a learned static priority generalizes across scenarios,
    not a proposed deployment design.
    """

    def __init__(self, S, T):
        self.counts = {}

    def fit(self, train):
        for L, cycles in train.items():
            c = np.zeros(512, dtype=np.float64)
            for sel, dec, stats in cycles:
                if sel:
                    np.add.at(c, np.asarray(sel, dtype=np.int64), 1.0)
            self.counts[L] = c

    def arena_victims(self, L, t, cands, k):
        c = self.counts.get(L)
        if c is None:
            return sorted(cands)[:k]
        return sorted(cands, key=lambda e: (c[e], e))[:k]
