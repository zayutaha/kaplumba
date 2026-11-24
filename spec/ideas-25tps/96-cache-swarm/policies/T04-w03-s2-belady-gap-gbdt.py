import numpy as np
import bisect
import random
from sklearn.ensemble import HistGradientBoostingRegressor

CAP = 64
NF = 14                  # 11 original Belady-gap features + 3 explicit interactions
WINDOW = 16
MAX_SAMPLES = 100000     # cap on training rows (MEASURED: ~94k for cross train)


class Policy:
    """Nonlinear Belady imitation: histogram-GBDT regression of the true next-use gap.

    Labelling, candidate sampling, online state and victim rules are IDENTICAL to
    T04-w01-s2-nextuse-lr.py; only the fitted model changes (ridge -> GBDT) and
    three explicit interaction features are appended.  Evict the largest predicted
    gap from the arena and the tier; tier_keep is unconditional (no admission gate).

    Inference note (implementation detail, not a model change): sklearn's public
    predict() costs ~20 ms per call here because its bin mapper opens an OpenMP
    region on every call (MEASURED).  We therefore bin with numpy.searchsorted and
    call the fitted trees' predict_binned() directly with n_threads=1.  This was
    verified to reproduce model.predict() EXACTLY (max abs diff 0.0 over 2000 rows
    incl. NaN/inf/out-of-range, MEASURED), while costing ~0.04 ms per call.
    """

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.ready = False
        self.last = {}
        self.st0 = {}
        self.st1 = {}
        self.st2 = {}
        self.cnt = {}
        self.cursz = {}
        self.co = None
        # compiled GBDT inference state
        self._thr = None
        self._nb = None
        self._mv = 255
        self._base = 0.0
        self._trees = None

    # ---------- training ----------
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        ncyc = max(len(train[L]) for L in layers)
        M = max(1, min(24, MAX_SAMPLES // (len(layers) * ncyc)))
        rng = random.Random(1937)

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
            info = [[] for _ in range(512)]
            sels = []
            for t, (sel, dec, stats) in enumerate(cycles):
                sels.append(np.asarray(sel, dtype=np.int32))
                if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 3:
                    r0, r1, r2 = stats[0], stats[1], stats[2]
                else:
                    r0 = r1 = r2 = np.zeros(512)
                for e in sel:
                    uses[e].append(t)
                    info[e].append((float(r0[e]), float(r1[e]), float(r2[e])))

            for t in range(n):
                cur = sels[t]
                curset = set(int(x) for x in cur)
                size = max(1, len(cur))

                def recency(e):
                    ts = uses[e]
                    j = bisect.bisect_right(ts, t) - 1
                    return t - ts[j] if j >= 0 else 10 ** 6

                pool = [e for e in range(512)
                        if e not in curset and uses[e] and recency(e) <= WINDOW]
                if len(pool) < 6:
                    pool = [e for e in range(512)
                            if e not in curset and uses[e] and recency(e) <= 64]
                if not pool:
                    continue
                m = min(M, len(pool))
                for e in rng.sample(pool, m):
                    ts = uses[e]
                    j = bisect.bisect_right(ts, t) - 1
                    if j < 0:
                        continue
                    u = ts[j]
                    nxt = ts[j + 1] if j + 1 < len(ts) else None
                    gap = CAP if nxt is None else min(CAP, max(1, nxt - t))
                    s0, s1, s2 = info[e][j]
                    r = t - u
                    cosum = float(co[L][e][cur].sum()) if L < nl and len(cur) else 0.0
                    lr = np.log1p(min(r, 512))
                    lcnt = np.log1p(j + 1)
                    lco = np.log1p(cosum / size)
                    rn = min(r, CAP) / CAP
                    x = (1.0,
                         lr,
                         np.log1p(s0),
                         np.log1p(10.0 * max(0.0, s1)),
                         s2,
                         lcnt,
                         L / 47.0,
                         size / 77.0,
                         np.log1p(t + 1),
                         rn,
                         lco,
                         rn * lcnt,        # recency x past-use count
                         rn * lco,         # recency x co-selection sum
                         lcnt * lco)       # count x co-selection sum
                    Xs.append(x)
                    ys.append(np.log1p(gap))

        if not Xs:
            return
        X = np.asarray(Xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        model = HistGradientBoostingRegressor(
            max_iter=60, max_leaf_nodes=15, learning_rate=0.1,
            l2_regularization=1.0, random_state=1937, early_stopping=False)
        model.fit(X, y)

        bm = model._bin_mapper
        self._thr = [np.asarray(t, dtype=np.float64) for t in bm.bin_thresholds_]
        self._nb = np.asarray(bm.n_bins_non_missing_, dtype=np.int64)
        self._mv = int(bm.missing_values_bin_idx_)
        self._base = float(np.asarray(model._baseline_prediction).ravel()[0])
        self._trees = [p for it in model._predictors for p in it]
        self.ready = True

    # ---------- online state ----------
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
                s0[a] = stats[0, a]
                s1[a] = stats[1, a]
                s2[a] = stats[2, a]
        elif len(a):
            s0[a] = 0.0
            s1[a] = 0.0
            s2[a] = 0.0
        self.cnt.setdefault(L, np.zeros(512))[a] += 1.0
        self.cursz[L] = len(sel)

    def _score(self, L, t, cands):
        ls = self.last.get(L)
        if ls is None:
            return None
        idx = np.asarray(cands, dtype=np.int32)
        r = (t - ls[idx]).astype(np.float64)
        r = np.maximum(r, 1.0)
        s0 = self.st0[L][idx]
        s1 = self.st1[L][idx]
        s2 = self.st2[L][idx]
        c = self.cnt[L][idx]
        size = max(1, self.cursz.get(L, 1))
        X = np.empty((len(idx), NF), dtype=np.float64)
        X[:, 0] = 1.0
        lr = np.log1p(np.minimum(r, 512))
        X[:, 1] = lr
        X[:, 2] = np.log1p(s0)
        X[:, 3] = np.log1p(10.0 * np.maximum(s1, 0.0))
        X[:, 4] = s2
        X[:, 5] = np.log1p(c)
        X[:, 6] = L / 47.0
        X[:, 7] = size / 77.0
        X[:, 8] = np.log1p(t + 1)
        X[:, 9] = np.minimum(r, CAP) / CAP
        if self.co is not None and L < len(self.co):
            X[:, 10] = np.log1p(self.co[L][idx].sum(axis=1) / size)
        else:
            X[:, 10] = 0.0
        X[:, 11] = X[:, 9] * X[:, 5]
        X[:, 12] = X[:, 9] * X[:, 10]
        X[:, 13] = X[:, 5] * X[:, 10]

        # fast, bit-identical substitute for HistGradientBoostingRegressor.predict
        cols = []
        for j in range(NF):
            b = np.minimum(np.searchsorted(self._thr[j], X[:, j], side="right"),
                           self._nb[j] - 1)
            b[np.isnan(X[:, j])] = self._mv
            cols.append(b.astype(np.uint8))
        xb = np.column_stack(cols)
        sc = np.full(len(idx), self._base, dtype=np.float64)
        mv = self._mv
        with np.errstate(all="ignore"):
            for tree in self._trees:
                sc += tree.predict_binned(xb, mv, 1)
        return sc

    def _fallback(self, L, cands, k):
        return sorted(cands)[:k]

    # ---------- all five methods defined locally (no Today/Mixed fallback) ----------
    def arena_victims(self, L, t, cands, k):
        if not self.ready:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return sorted(cands)[:k]
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        if not self.ready:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return sorted(cands)[:k]
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]
