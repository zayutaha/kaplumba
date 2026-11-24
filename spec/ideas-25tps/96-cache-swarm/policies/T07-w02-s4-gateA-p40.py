import numpy as np

# --- experiment constants (substituted by gen_t07w02s4.py) ---
GATE = "A"          # "A" static training decode frequency, "B" decayed row-pick count
PCT = 40              # percentile admission threshold
DECAY = 0.9          # decay for gate B online row-pick accumulator
USE_FALLBACK = False  # gate B: add +1 per selected expert on non-dense cycles


class Policy:
    """Selective tier ADMISSION + co-occurrence tier EVICTION.

    Arena is byte-for-byte Today (c *= 0.5; c[sel] += 1).  A tier_keep gate
    admits an arena evictee only when it is 'warm' by GATE A (per-layer static
    training decode frequency of selected experts, percentile PCT) or GATE B
    (decayed online stats[0] live-verify-row pick count, percentile PCT of the
    per-expert training-end accumulator, carried into test).  tier_victims is
    exactly T02-w01-s4: evict candidates with lowest sum of static co-selection
    counts with the CURRENT cycle's selected experts, tier-LRU as tie-break.
    """

    def __init__(self, S, T):
        self.c = {}                     # Today arena decayed counts
        self.tl = {}                    # (L, e) -> tier insertion time (LRU tie-break)
        self.co = None                  # (L, 512, 512) float32 co-selection counts
        self.cur = {}                   # L -> current cycle selected expert ids
        self.f = []                     # GATE A: per-layer expert -> decode frequency
        self.global_freq = {}           # GATE A fallback
        self.g = []                     # GATE B: per-layer decayed row-pick counts
        self.threshold = 0.0

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.f = [dict() for _ in range(nl)]
        self.g = [np.zeros(512, dtype=np.float64) for _ in range(nl)]
        global_counts = np.zeros(512, dtype=np.float64)
        total_decode_cycles = 0
        pos_a = []
        for L, cycles in train.items():
            co, gl = self.co[L], self.g[L]
            dec_sel = []
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0
                if dec:
                    dec_sel.append(a)
                gl *= DECAY
                if GATE == "B":
                    if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] == 3:
                        gl[a] += stats[0, a]
                    elif USE_FALLBACK:
                        gl[a] += 1.0
            n = len(dec_sel)
            if n:
                counts = np.zeros(512, dtype=np.float64)
                for a in dec_sel:
                    a = a[(a >= 0) & (a < 512)]
                    if len(a):
                        counts[a] += 1.0
                for e in np.nonzero(counts)[0]:
                    fv = float(counts[e]) / n
                    self.f[L][int(e)] = fv
                    pos_a.append(fv)
                global_counts += counts
                total_decode_cycles += n
        if GATE == "A":
            self.threshold = float(np.percentile(np.asarray(pos_a, dtype=np.float64), PCT)) if pos_a else 0.0
        else:
            pos_b = np.concatenate([v[v > 0] for v in self.g]) if self.g else np.asarray([])
            self.threshold = float(np.percentile(pos_b, PCT)) if pos_b.size else 0.0
        if total_decode_cycles:
            for e in np.nonzero(global_counts)[0]:
                self.global_freq[int(e)] = float(global_counts[e]) / total_decode_cycles

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1   # EXACT Today
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        if GATE == "B" and L < len(self.g):
            gl = self.g[L]
            gl *= DECAY
            if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] == 3:
                gl[sel] += stats[0, sel]
            elif USE_FALLBACK:
                gl[sel] += 1.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if GATE == "A":
            fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
            if fv is None:
                fv = self.global_freq.get(e, 0.0)
        else:
            fv = float(self.g[L][e]) if 0 <= L < len(self.g) else 0.0
        if fv >= self.threshold:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
