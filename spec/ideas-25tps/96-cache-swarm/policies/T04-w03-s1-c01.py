import numpy as np
import bisect
import random
from sklearn.linear_model import LogisticRegression

# ---- hyper-parameters (DERIVED choices) ----
CAP = 64                 # gap cap for FEATURES only; labels use the true ordering
NF = 11
MAX_SAMPLES = 100000     # cap training samples
M_PER_DEC = 16           # candidates sampled per Belady decision
LR_C = 0.1               # logistic-regression inverse regularisation
CLASS_WEIGHT = "balanced"

BIG = 10 ** 9


class Policy:
    """Discrete Belady-eviction CLASSIFIER imitation.

    fit(train): replay the Belady oracle (combined capacity S+T) on TRAINING
    cycles.  At each overflow decision t let cands = cache - this cycle's
    experts and k = |cache| - (S+T); Belady evicts the k cands with the
    LARGEST remaining gap to next use.  BINARISE that decision: label 1 for
    the evicted k, 0 for the rest of cands.  Fit a compact logistic
    classifier on the 11 decision-time-observable features from T04-w01-s2.

    Online: observe() maintains the same features; arena_victims and
    tier_victims evict the k cands with HIGHEST predicted P(Belady-evict).
    tier_keep=True (admit all).  All five methods are defined locally so the
    Mixed(Today) wrapper never falls back to Today state.
    """

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.C = S + T
        self.model = None
        self.mu = None
        self.sd = None
        self.ready = False
        # online decision-time state
        self.last = {}       # L -> int32[512] last use cycle (-1 = never)
        self.st0 = {}        # L -> float32[512] stats[0] at last use
        self.st1 = {}
        self.st2 = {}
        self.cnt = {}        # L -> float32[512] cumulative past uses
        self.cursz = {}      # L -> current cycle selected count
        self.cursel = {}     # L -> current cycle selected ids
        self.co = None       # (nlayers, 512, 512) float32 co-selection counts
        self.c = {}          # fallback decayed counts (today-like)

    # ---------- helpers ----------
    @staticmethod
    def _feat(recency, s0, s1, s2, count, L, size, t, cosum):
        r = max(1.0, float(recency))
        return (1.0,
                np.log1p(min(r, 512.0)),
                np.log1p(max(0.0, s0)),
                np.log1p(10.0 * max(0.0, s1)),
                float(s2),
                np.log1p(max(0.0, count)),
                L / 47.0,
                size / 77.0,
                np.log1p(t + 1.0),
                min(r, CAP) / CAP,
                np.log1p(max(0.0, cosum) / size))

    # ---------- training ----------
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        ncyc = max(len(train[L]) for L in layers)
        rng = random.Random(1937)

        # co-selection counts from TRAINING cycles only (diagonal zeroed)
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            if L >= nl:
                continue
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                if len(a):
                    co[L][np.ix_(a, a)] += 1.0
        for L in range(nl):
            np.fill_diagonal(co[L], 0.0)
        self.co = co

        Xs, ys = [], []
        for L in layers:
            cycles = train[L]
            n = len(cycles)
            uses = [[] for _ in range(512)]
            info = [[] for _ in range(512)]   # (s0,s1,s2) at each use
            sels = []
            for t, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                sels.append(a)
                if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 3:
                    r0, r1, r2 = stats[0], stats[1], stats[2]
                else:
                    r0 = r1 = r2 = np.zeros(512)
                for e in sel:
                    uses[e].append(t)
                    info[e].append((float(r0[e]), float(r1[e]), float(r2[e])))

            # ---- forward replay with feature state + Belady cache ----
            last = np.full(512, -1, dtype=np.int32)
            st0 = np.zeros(512); st1 = np.zeros(512); st2 = np.zeros(512)
            cnt = np.zeros(512)
            cache = set()

            def gap(e, t):
                ts = uses[e]
                j = bisect.bisect_right(ts, t) - 1
                return (ts[j + 1] - t) if (j >= 0 and j + 1 < len(ts)) else BIG

            for t, (sel, dec, stats) in enumerate(cycles):
                cur = sels[t]
                curset = set(int(x) for x in cur)
                size = max(1, len(cur))
                # observe() happens BEFORE the eviction decision in the scorer
                if len(cur):
                    last[cur] = t
                    if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 3:
                        st0[cur] = stats[0, cur]
                        st1[cur] = stats[1, cur]
                        st2[cur] = stats[2, cur]
                    else:
                        st0[cur] = 0.0; st1[cur] = 0.0; st2[cur] = 0.0
                    cnt[cur] += 1.0

                cache |= curset
                if len(cache) > self.C:
                    cands = sorted(cache - curset)
                    k = len(cache) - self.C
                    if k > 0 and len(cands) > k:
                        gaps = [gap(e, t) for e in cands]
                        # top-k LARGEST gaps are Belady's evicted set
                        ev = set(sorted(range(len(cands)), key=lambda i: -gaps[i])[:k])
                        m = min(M_PER_DEC, len(cands))
                        for i in rng.sample(range(len(cands)), m):
                            e = cands[i]
                            r = t - int(last[e])
                            s0v, s1v, s2v = st0[e], st1[e], st2[e]
                            cosum = float(co[L][e][cur].sum()) if len(cur) else 0.0
                            Xs.append(self._feat(r, s0v, s1v, s2v, cnt[e],
                                                 L, size, t, cosum))
                            ys.append(1.0 if i in ev else 0.0)
                    # Belady cache update: keep s first, then smallest gaps
                    cache = set(sorted(cache,
                                       key=lambda e: (e not in curset, gap(e, t)))[:self.C])

        if not Xs or len(set(ys)) < 2:
            return
        X = np.asarray(Xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        if len(y) > MAX_SAMPLES:
            pick = rng.sample(range(len(y)), MAX_SAMPLES)
            X, y = X[pick], y[pick]

        # standardise (bias column kept constant; intercept handles it)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[0] = 1.0
        self.sd[self.sd < 1e-6] = 1.0
        Xz = (X - self.mu) / self.sd
        self.model = LogisticRegression(C=LR_C, class_weight=CLASS_WEIGHT,
                                        max_iter=200, solver="lbfgs")
        self.model.fit(Xz, y.astype(np.int32))
        self.ready = True

    # ---------- online ----------
    def observe(self, L, t, sel, dec, stats):
        ls = self.last.setdefault(L, np.full(512, -1, dtype=np.int32))
        a = np.asarray(sel, dtype=np.int32)
        if len(a):
            ls[a] = t
        s0 = self.st0.setdefault(L, np.zeros(512))
        s1 = self.st1.setdefault(L, np.zeros(512))
        s2 = self.st2.setdefault(L, np.zeros(512))
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 3:
            if len(a):
                s0[a] = stats[0, a]; s1[a] = stats[1, a]; s2[a] = stats[2, a]
        elif len(a):
            s0[a] = 0.0; s1[a] = 0.0; s2[a] = 0.0
        self.cnt.setdefault(L, np.zeros(512))[a] += 1.0
        self.cursz[L] = len(sel)
        self.cursel[L] = a
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[a] += 1.0

    def _score(self, L, t, cands):
        ls = self.last.get(L)
        if ls is None:
            return None
        idx = np.asarray(cands, dtype=np.int32)
        r = (t - ls[idx]).astype(np.float64)
        s0 = self.st0[L][idx]
        s1 = self.st1[L][idx]
        s2 = self.st2[L][idx]
        c = self.cnt[L][idx]
        size = max(1, self.cursz.get(L, 1))
        cur = self.cursel.get(L, np.empty(0, dtype=np.int32))
        X = np.empty((len(idx), NF), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1] = np.log1p(np.minimum(np.maximum(r, 1.0), 512.0))
        X[:, 2] = np.log1p(np.maximum(s0, 0.0))
        X[:, 3] = np.log1p(10.0 * np.maximum(s1, 0.0))
        X[:, 4] = s2
        X[:, 5] = np.log1p(np.maximum(c, 0.0))
        X[:, 6] = L / 47.0
        X[:, 7] = size / 77.0
        X[:, 8] = np.log1p(t + 1.0)
        X[:, 9] = np.minimum(np.maximum(r, 1.0), CAP) / CAP
        if self.co is not None and L < len(self.co) and len(cur):
            X[:, 10] = np.log1p(self.co[L][idx][:, cur].sum(axis=1) / size)
        else:
            X[:, 10] = 0.0
        Xz = (X - self.mu) / self.sd
        return self.model.predict_proba(Xz)[:, 1]

    def _fallback(self, L, cands, k):
        c = self.c.get(L)
        if c is None:
            return sorted(cands)[:k]
        return sorted(cands, key=lambda e: c[e])[:k]

    def arena_victims(self, L, t, cands, k):
        if not self.ready or k <= 0:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return self._fallback(L, cands, k)
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        if not self.ready or k <= 0:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return self._fallback(L, cands, k)
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]
