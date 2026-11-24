import numpy as np

# Hybrid: p75 static popularity gate (primary admission) + sliding second chance.
PCT = 75
K = 64


class Policy:
    """Hybrid strict-popularity (p75) admission + sliding second chance.

    Tier admission is granted iff the per-layer training decode frequency of
    the evictee is >= the p75 threshold, OR the evictee was previously declined
    at this layer and has been referenced again within the last K cycles at
    this layer. Arena logic is byte-for-byte Today; tier victims are LRU.
    All four hooks are implemented locally with our own state so the Mixed
    wrapper cannot corrupt us via an empty tl.
    """

    def __init__(self, S, T):
        self.c = {}                  # decayed arena counts (Today)
        self.tl = {}                 # (L, e) -> last tier insertion time (LRU)
        self.f = []                  # per-layer per-expert decode frequency
        self.global_freq = {}        # fallback frequency by expert id
        self.threshold = 0.0
        self.last_seen = {}          # (L, e) -> last observed cycle
        self.drop_t = {}             # (L, e) -> cycle of last decline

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
        for e in sel:
            self.last_seen[(L, int(e))] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
        if fv is None:
            fv = self.global_freq.get(e, 0.0)
        key = (L, e)
        if fv >= self.threshold:
            self.tl[key] = t
            self.drop_t.pop(key, None)
            return True
        dt = self.drop_t.get(key)
        ls = self.last_seen.get(key)
        if dt is not None and ls is not None and ls > dt and (t - ls) <= K:
            self.tl[key] = t
            self.drop_t.pop(key, None)
            return True
        self.drop_t[key] = t
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
