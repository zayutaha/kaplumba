import numpy as np

# --- experiment constants (T08-w02-s2) ---
PCT = 85                 # 0 = no admission gate (keep all)
EVICT = "fwd"           # "co" = same-cycle co-selection, "fwd" = forward successor demand


class Policy:
    """Stack of a training-popularity ADMISSION gate and a learned tier EVICTION rule.

    Arena is byte-for-byte Today (c *= 0.5; c[sel] += 1; sort candidates by c).
    tier_keep admits an arena evictee only when its training decode frequency
    (per-layer with a global fallback) is >= the PCT-th percentile of all positive
    per-layer frequencies; PCT=0 keeps everything. tier_victims orders candidates
    by low raw affinity/demand to the currently active experts (tier-LRU tie-break).
    All four methods are defined here so the scorer's Mixed(Today) wrapper cannot
    fall back to Today's state.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.f = []
        self.global_freq = {}
        self.threshold = 0.0
        self.M = None           # per-layer (512,512) float32 signal, only the needed one is built

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1

        # ---- admission gate: per-layer decode frequencies + global fallback ----
        if PCT:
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

        # ---- eviction signal: raw co-selection OR forward successor counts ----
        self.M = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            m = self.M[L]
            if EVICT == "co":
                for sel, dec, stats in cycles:
                    a = np.asarray(sel, dtype=np.int32)
                    m[np.ix_(a, a)] += 1.0
            else:  # fwd: m[f, e] ~ how often e appears in the NEXT cycle given f now
                for i in range(len(cycles) - 1):
                    m[np.ix_(cycles[i][0], cycles[i + 1][0])] += 1.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if PCT:
            fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
            if fv is None:
                fv = self.global_freq.get(e, 0.0)
            if fv < self.threshold:
                return False
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if self.M is None or L >= len(self.M) or x is None or not len(x) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        if EVICT == "co":
            score = self.M[L][a][:, x].sum(axis=1)
        else:  # forward demand: sum over currently active f of W[f, candidate]
            score = self.M[L][x][:, a].sum(axis=0)
        order = sorted(range(len(cands)), key=lambda i: (float(score[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
