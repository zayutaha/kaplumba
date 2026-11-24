import numpy as np

# Nonparametric Belady-hazard-table imitation (T04-w01-s3).
# In fit(): derive TRUE next-use gaps from training cycles, and build empirical
# histograms P(gap = g | bucket at last use) per (layer, bucket), smoothed toward
# the global bucket histogram.  Buckets: pick-count, routing-weight/mean, row0,
# with an "unknown stats" bucket for prefill/None cycles.
# At test: score an expert by the probability that it returns within a short
# horizon {1,2,4,8,16}, computed from the empirical gap histogram conditioned on
# the age of its last use (survival conditioning).  Evict lowest-scoring experts
# from arena and tier; tier_keep compares the evictee's score with the worst
# current tier resident.  Today's decayed arena count and tier LRU are tie-breaks.

G = 32                       # largest gap modelled; G+1 == "no return within G"
DS = (1, 2, 4, 8, 16)
WD = (1.0, 0.60, 0.35, 0.15, 0.05)
LAMBDA = 20.0                # per-bucket -> global histogram smoothing strength
ARENA_ALPHA = 0.5            # arena score = Today's decayed count - ALPHA * hazard
TIER_BETA = 1.0              # tier score = LRU insertion time - BETA * hazard
KEEP_GATE = True             # compare evictee hazard against worst tier resident
KEEP_MODE = 0                # 0: keep all; 1: keep higher hazard; 2: keep lower hazard
HAZ_MODE = 0                 # 0: all buckets; 1: age-only (no features); 2: pick-only
NB = 7 * 6 * 3               # pick(7) * weight(6) * row0(3)
UNK = 6 * 18 + 5 * 3 + 2     # all-unknown bucket index


def _buckets(stats, sel):
    """Feature bucket index for each selected expert (or UNK if stats unusable)."""
    if not isinstance(stats, np.ndarray) or stats.ndim != 2 or stats.shape[0] < 3:
        return np.full(len(sel), UNK, dtype=np.int32)
    a = np.asarray(sel, dtype=np.int32)
    p = stats[0, a]
    w = stats[1, a]
    r0 = stats[2, a]
    pb = np.where(p <= 0, 0, np.where(p == 1, 1, np.where(p == 2, 2,
         np.where(p == 3, 3, np.where(p <= 5, 4, 5)))))
    mean = w / np.maximum(p, 1.0)
    wb = np.clip(np.floor(np.log2(1.0 + np.maximum(mean, 0.0))).astype(np.int32), 0, 4)
    rb = (r0 > 0).astype(np.int32)
    return ((pb * 6 + wb) * 3 + rb).astype(np.int32)


class Policy:
    def __init__(self, S, T):
        # NOTE: Mixed copies only the methods below onto itself; all mutable
        # state is (re)initialised in fit(), which Mixed also calls on itself.
        self.S = S
        self.T = T

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        nl = (max(layers) + 1) if layers else 1
        self.cnt = np.zeros((nl, NB, G + 2), dtype=np.float64)
        for L, cycles in train.items():
            if L < 0 or L >= nl:
                continue
            last = {}                     # e -> (last-use cycle, feature bucket)
            n = len(cycles)
            for t, (sel, dec, stats) in enumerate(cycles):
                if t + G >= n:            # need a full G-cycle observation window
                    break
                a = np.asarray(sel, dtype=np.int32)
                if not len(a):
                    continue
                bnow = _buckets(stats, sel)
                for i, e in enumerate(a):
                    e = int(e)
                    prev = last.get(e)
                    if prev is not None:
                        gap = t - prev[0]
                        gb = gap if gap <= G else (G + 1)
                        self.cnt[L, prev[1], gb] += 1.0
                    last[e] = (t, int(bnow[i]))
            # CENSORING: an expert whose last selection is at u <= n-1-G is known
            # NOT to return within G cycles -> one "no return" (bin G+1) sample.
            # Without these, the histogram is conditioned on eventual reuse and
            # one-off experts are invisible, badly biasing the hazard estimate.
            for e, (u, b) in last.items():
                if u + G < n:
                    self.cnt[L, b, G + 1] += 1.0
        if HAZ_MODE == 1:                 # collapse all feature buckets
            self.cnt = self.cnt.sum(axis=1, keepdims=True).repeat(NB, axis=1)
        elif HAZ_MODE == 2:               # keep only the pick-count bucket (7)
            c4 = self.cnt.reshape((nl, 7, 6, 3, G + 2)).sum(axis=(2, 3))
            self.cnt = np.repeat(c4, 18, axis=1)
        # hierarchical smoothing: empirical per (layer, bucket) histogram toward
        # the global empirical histogram (also used when layer/bucket unseen).
        total = self.cnt.sum(axis=0)
        gsum = float(total[:, 1:G + 2].sum())
        gprob = np.zeros(G + 2, dtype=np.float64)
        gprob[1:G + 2] = (total[:, 1:G + 2].sum(axis=0) + 1.0) / (gsum + (G + 1.0))
        self.gcum = np.zeros(G + 2, dtype=np.float64)
        self.gcum[1:] = np.cumsum(gprob[1:])
        denom = self.cnt.sum(axis=2, keepdims=True) + LAMBDA
        prob = (self.cnt + LAMBDA * gprob[None, None, :]) / np.maximum(denom, 1e-12)
        self.cum = np.zeros_like(prob)
        self.cum[:, :, 1:] = np.cumsum(prob[:, :, 1:], axis=2)
        # online state
        self.c = {}                       # Today's arena decayed count
        self.tl = {}                      # tier insertion time (LRU tie-break)
        self.last = {}                    # layer -> {expert: (last t, feature bucket)}
        self.tset = {}                    # layer -> current tier member set (mirror)
        self._cache = {}                  # (L, e, t) -> hazard score

    def _score(self, L, e, t):
        key = (L, e, t)
        v = self._cache.get(key)
        if v is not None:
            return v
        rec = self.last.get(L, {}).get(e)
        if rec is None:
            v = 0.0
        else:
            a = t - rec[0]
            if a < 0:
                a = 0
            if a >= G:
                v = 0.0
            else:
                cum = self.cum[L, rec[1]] if (L < len(self.cum)) else self.gcum
                surv = cum[G] - cum[a]
                if surv <= 1e-12:
                    v = 0.0
                else:
                    v = 0.0
                    for d, w in zip(DS, WD):
                        hi = a + d
                        if hi > G:
                            hi = G
                        v += w * (cum[hi] - cum[a]) / surv
        self._cache[key] = v
        return v

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1.0
        h = self.last.setdefault(L, {})
        bnow = _buckets(stats, sel)
        for i, e in enumerate(sel):
            h[int(e)] = (t, int(bnow[i]))
        ts = self.tset.setdefault(L, set())
        ts.difference_update(int(e) for e in sel)
        self._cache.clear()

    def arena_victims(self, L, t, cands, k):
        c = self.c.get(L)
        if c is None or not hasattr(self, "cum"):
            return sorted(cands)[:k]
        return sorted(cands, key=lambda e: (float(c[e]) - ARENA_ALPHA * self._score(L, e, t), e))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        ts = self.tset.setdefault(L, set())
        if len(ts) < self.T or not hasattr(self, "cum"):
            ts.add(e)
            return True
        if KEEP_GATE and KEEP_MODE:
            s = self._score(L, e, t)
            worst = min(ts, key=lambda x: (self._score(L, x, t), self.tl.get((L, x), -1)))
            worst_s = self._score(L, worst, t)
            if KEEP_MODE == 1 and s <= worst_s:
                return False
            if KEEP_MODE == 2 and s >= worst_s:
                return False
        ts.add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        ts = self.tset.setdefault(L, set())
        ts.intersection_update(cands)
        ts.update(cands)
        if not hasattr(self, "cum"):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        v = sorted(cands, key=lambda e: (self.tl.get((L, e), -1) - TIER_BETA * self._score(L, e, t), e))[:k]
        ts.difference_update(v)
        return v
