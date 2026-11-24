import numpy as np

# Cross-layer popularity OR-gate admission (extra row: global p95).
# Admit an arena evictee if it is hot in THIS layer (per-layer p75 frequency)
# OR hot globally (global per-expert p95 frequency across all layers).
LAYER_PCT = 75
GLOBAL_PCT = 95


class Policy:
    """Static popularity OR-gate: per-layer p75 OR global per-expert p95."""

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.f = []
        self.global_freq = {}
        self.layer_threshold = 0.0
        self.global_threshold = 0.0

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
            gpos = []
            for e in np.nonzero(global_counts)[0]:
                gv = float(global_counts[e]) / total_decode_cycles
                self.global_freq[int(e)] = gv
                gpos.append(gv)
            if gpos:
                self.global_threshold = float(np.percentile(np.asarray(gpos, dtype=np.float64), GLOBAL_PCT))
        if positive:
            self.layer_threshold = float(np.percentile(np.asarray(positive, dtype=np.float64), LAYER_PCT))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        fv = self.f[L].get(e, 0.0) if 0 <= L < len(self.f) else 0.0
        gv = self.global_freq.get(e, 0.0)
        if fv >= self.layer_threshold or gv >= self.global_threshold:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
