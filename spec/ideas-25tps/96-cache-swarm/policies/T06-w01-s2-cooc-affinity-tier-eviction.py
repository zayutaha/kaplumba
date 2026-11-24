import numpy as np
from collections import deque

# Final config chosen by --quick sweep (see board/findings/T06-w01-s2.md).
# Global (all-layer) co-occurrence was much worse; per-layer matrices are the lever.
WINDOW = 2          # recent cycles of the SAME layer in the affinity window
DECAY = 0.25        # recency weight: current cycle = 1, previous = 0.25

class Policy:
    """Tier eviction by per-layer training co-occurrence affinity to a short window
    of this layer's recently active experts.

    fit:       C[L][e,f] += 1 for every pair of experts in a training cycle's
               selected set at layer L (including the diagonal, i.e. marginal
               reuse frequency, as in the board's strong cooccurrence policy).
    observe:   Today's decayed-count arena state; append this layer's sel to a
               short per-layer sliding window; keep Today's tier LRU timestamps.
    tier_victims: aff[e] = sum_{r in window} w_r * C[L][e,r], with w recency
               weights (1, DECAY). Evict the k lowest-aff candidates, breaking
               ties with Today's tier LRU. Arena eviction = exactly Today.
    """
    def __init__(self, S, T):
        self.c = {}             # layer -> decayed count vector (Today)
        self.tl = {}            # (layer, expert) -> last tier-touch t (Today)
        self.C = None           # list of 512x512 per-layer co-occurrence matrices
        self.hist = {}          # layer -> deque of recent sel arrays (time-major)

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.C = [np.zeros((512, 512), dtype=np.float32) for _ in range(nl)]
        for L, cycles in train.items():
            co = self.C[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel sorted unique -> diagonal included

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        h = self.hist.setdefault(L, deque())
        h.append(a)
        while len(h) > WINDOW:
            h.popleft()

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        if not cands or k <= 0:
            return []
        if self.C is None or L >= len(self.C) or not self.hist.get(L):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        w = np.zeros(512, dtype=np.float32)
        wt = 1.0
        for arr in reversed(self.hist[L]):
            w[arr] += wt
            wt *= DECAY
        aff = self.C[L][a].dot(w)
        order = sorted(range(len(cands)),
                       key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
