import numpy as np

# Per-layer top-K static popularity admission cap.
# For each layer, only that layer's K experts with the highest training decode
# frequency are allowed into the OS-cache tier; all other arena evictees are dropped.
K = 16


class Policy:
    """Per-layer top-K training-popularity admission gate for the OS-cache tier."""

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.f = []
        self.admit = []

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.f = [dict() for _ in range(nl)]
        self.admit = [set() for _ in range(nl)]
        for L, cycles in train.items():
            dec_sel = [sel for (sel, dec, stats) in cycles if dec]
            n = len(dec_sel)
            if n == 0:
                continue
            counts = np.zeros(512, dtype=np.float64)
            for sel in dec_sel:
                a = np.asarray(sel, dtype=np.int32)
                a = a[(a >= 0) & (a < 512)]
                if len(a):
                    counts[a] += 1.0
            freq = {}
            for e in np.nonzero(counts)[0]:
                freq[int(e)] = float(counts[e]) / n
            self.f[L] = freq
            # stable tie-break: higher frequency first, then lower expert id
            top = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:K]
            self.admit[L] = set(e for e, _ in top)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if 0 <= L < len(self.admit) and e in self.admit[L]:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
