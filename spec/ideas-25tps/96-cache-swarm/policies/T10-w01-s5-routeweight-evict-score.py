import numpy as np

# Routing-weight-informed eviction score (engine Learned setScore style).
# score[e] = c[e] + BETA * w[e] / wmean  (lower score = victim)
#   c[e]  decayed use count (half-life 1 cycle), as today's arena key
#   w[e]  decayed sum of fp32 routing weights from decode stats row 1
#         (PartTiles::weights, already present in the engine buffers)
#   wmean cross-expert mean of w (scale-free normalization; routing weights
#         have arbitrary top-k scale, so the raw sum is not comparable to c)
BETA = 0.10


class Policy:
    def __init__(self, S, T):
        self.c = {}   # layer -> decayed pick count [513]
        self.w = {}   # layer -> decayed routing-weight sum [513]
        self.lt = {}  # layer -> last-touch cycle [513] (LRU tie-break)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        w = self.w.setdefault(L, np.zeros(513))
        lt = self.lt.setdefault(L, np.full(513, -1.0))
        c *= 0.5
        c[sel] += 1
        w *= 0.5
        lt[sel] = t
        # Decode stats is np[3,512]: rows (picks, routing-weight sum, row0).
        # Prefill is ("prefill", share) and None carries no routing weights:
        # never mix the prefill share scale into w.
        if stats is not None and not isinstance(stats, tuple):
            w[:512] += stats[1]

    def _score(self, L):
        c, w = self.c[L], self.w[L]
        wmean = max(float(np.mean(w)), 1e-6)
        return c + BETA * (w / wmean)

    def _victims(self, L, cands, k):
        if not k:
            return []
        sc, lt = self._score(L), self.lt[L]
        return sorted(cands, key=lambda e: (sc[e], lt[e]))[:k]

    def arena_victims(self, L, t, cands, k):
        return self._victims(L, cands, k)

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        # The score is a per-expert scalar from the same past-only features,
        # directly comparable across arena and tier; use it for both, with
        # last-touch LRU as the tie-break (engine lowestLearned ties to LRU).
        return self._victims(L, cands, k)
