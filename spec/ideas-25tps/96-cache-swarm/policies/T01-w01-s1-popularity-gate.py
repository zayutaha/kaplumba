import numpy as np

# Percentile of the positive training decode-frequency distribution used as the
# admission threshold.  Base experiment uses the median (p50).
PCT = 50


class Policy:
    """Static training-popularity admission gate for the OS-cache tier.

    Arena eviction is byte-for-byte Today's decayed-count (0.5) rule.  The tier
    only keeps an arena-evictee when that expert was genuinely popular in the
    training trace; the long tail is dropped so tier slots go to experts likely
    to return.  Tier victim selection remains LRU among admitted experts.
    """

    def __init__(self, S, T):
        self.c = {}                    # decayed arena counts (Today)
        self.tl = {}                   # (layer, expert) -> insertion time (Today LRU)
        self.f = []                    # per-layer: {expert -> decode frequency}
        self.global_freq = {}          # expert -> decode frequency across all layers
        self.threshold = 0.0

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.f = [dict() for _ in range(nl)]
        global_counts = np.zeros(512, dtype=np.float64)
        total_decode_cycles = 0
        positive = []
        for L, cycles in train.items():
            dec_sel = [sel for (sel, dec, stats) in cycles if dec]
            n = len(dec_sel)
            if n == 0:
                continue
            total_decode_cycles += n
            counts = np.zeros(512, dtype=np.float64)
            for sel in dec_sel:
                a = np.asarray(sel, dtype=np.int32)
                a = a[(a >= 0) & (a < 512)]
                if len(a):
                    counts[a] += 1.0
            for e in np.nonzero(counts)[0]:
                fv = float(counts[e]) / n
                self.f[L][int(e)] = fv
                positive.append(fv)
            global_counts += counts
        if total_decode_cycles:
            for e in np.nonzero(global_counts)[0]:
                self.global_freq[int(e)] = float(global_counts[e]) / total_decode_cycles
        self.threshold = float(np.percentile(np.asarray(positive, dtype=np.float64), PCT)) if positive else 0.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
        if fv is None:                       # layer data missing -> global frequency
            fv = self.global_freq.get(e, 0.0)
        if fv >= self.threshold:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
