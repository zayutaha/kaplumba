import numpy as np
import random
from sklearn.ensemble import HistGradientBoostingRegressor


class Policy:
    """ARENA-ONLY Belady next-use imitation.

    fit(train): compute exact Belady next-use labels on TRAINING cycles and fit one
    global HistGradientBoostingRegressor on log(1+next_use); the fitted tree model is
    distilled into a 19-term polynomial surrogate so online inference is a single
    tiny numpy matmul (sklearn's predict has heavy OpenMP overhead on 40-row calls).

    Features at (L,t,e) are observable online: arena decayed count (0.5), long-run
    decayed freq (0.95), cycles since last use, cumulative use count, interarrival
    EMA, current-selection flag, last routing-weight mean (stats[1]/max(1,stats[0])),
    layer id.

    At test, arena_victims evicts the k candidates with LARGEST predicted next-use
    (Today's decayed count as tie-break). observe's arena bookkeeping, tier_keep and
    tier_victims are BYTE-IDENTICAL to Today.
    """

    NF = 8
    SENT = 10 ** 6
    WC = 0.0                    # weight on Today's decayed count in the arena score
    _CACHE = {}                 # class level: shared across the 9 scorer instances

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c = {}             # exactly Today's arena decayed count
        self.tl = {}            # exactly Today's tier last-touch
        self.f95 = {}           # long-run decayed freq
        self.last = {}          # last use cycle
        self.cnt = {}           # cumulative use count
        self.ema = {}           # interarrival EMA
        self.w = {}             # last observed routing-weight mean
        self.coef = None

    # ---------- feature construction (shared by fit and test) ----------
    @staticmethod
    def _feature_matrix(L, E, Tt, flag, c, f, last, cnt, ema, w):
        n = len(E)
        X = np.empty((n, Policy.NF), dtype=np.float32)
        X[:, 0] = np.log1p(c[E])
        X[:, 1] = np.log1p(f[E])
        X[:, 2] = np.log1p(np.maximum(0, Tt - last[E]))
        X[:, 3] = np.log1p(cnt[E])
        X[:, 4] = np.log1p(ema[E])
        X[:, 5] = flag
        X[:, 6] = np.log1p(w[E])
        X[:, 7] = L / 47.0
        return X

    @staticmethod
    def _basis(X):
        x = X.astype(np.float64, copy=False)
        return np.column_stack((
            x,
            x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2,
            x[:, 3] ** 2, x[:, 4] ** 2,
            x[:, 0] * x[:, 2], x[:, 1] * x[:, 2],
            x[:, 2] * x[:, 3], x[:, 5] * x[:, 2],
            x[:, 6] * x[:, 2], x[:, 7] * x[:, 2],
            np.ones(len(x))))

    @staticmethod
    def _update_state(c, f, last, cnt, ema, w, t, sel, stats):
        c *= 0.5
        c[sel] += 1
        f *= 0.95
        f[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        gaps = t - last[a]
        fresh = cnt[a] == 0
        ema[a] = np.where(fresh, 0.0, 0.3 * gaps + 0.7 * ema[a])
        last[a] = t
        cnt[a] += 1
        if isinstance(stats, np.ndarray) and stats.ndim == 3 and stats.shape == (3, 512):
            m = stats[1] / np.maximum(1.0, stats[0])
            w[a] = m[a]

    # ---------- training ----------
    def fit(self, train):
        fp = (tuple((L, len(cy), hash(tuple(cy[0][0])),
                     hash(tuple(cy[len(cy) // 2][0])), hash(tuple(cy[-1][0])))
                    for L, cy in sorted(train.items())), self.S, self.WC)
        if fp in Policy._CACHE:
            self.coef = Policy._CACHE[fp]
            return

        rng = random.Random(20261124)
        Xs, Ys = [], []
        cap = 60000
        layers = sorted(L for L in train if isinstance(L, int))

        for L in layers:
            cyc = train[L]
            n = len(cyc)
            if not n:
                continue
            # exact Belady next-use labels (sentinel for "never again")
            nu = np.empty((n, 512), dtype=np.float32)
            cur = np.full(512, self.SENT, dtype=np.float32)
            sel_sets = [np.asarray(c[0], dtype=np.int32) for c in cyc]
            for t in range(n - 1, -1, -1):
                nu[t] = cur
                cur[sel_sets[t]] = t

            c = np.zeros(513)
            f = np.zeros(513)
            last = np.full(513, -1000, dtype=np.int32)
            cnt = np.zeros(513, dtype=np.int32)
            ema = np.zeros(513, dtype=np.float32)
            w = np.zeros(513, dtype=np.float32)

            for t, (sel, dec, stats) in enumerate(cyc):
                Policy._update_state(c, f, last, cnt, ema, w, t, sel, stats)
                ss = set(sel)
                seen = np.flatnonzero(cnt > 0)
                if len(seen):
                    pool = seen[np.argsort(c[seen])[::-1][:self.S + 12]]
                    neg = [int(e) for e in pool if int(e) not in ss]
                    if len(neg) > 24:
                        neg = rng.sample(neg, 24)
                else:
                    neg = []
                pos = list(sel) if len(sel) <= 8 else rng.sample(list(sel), 8)
                pairs = [(e, 0.0) for e in neg] + [(e, 1.0) for e in pos]
                if pairs:
                    E = np.array([p[0] for p in pairs], dtype=np.int32)
                    flag = np.array([p[1] for p in pairs], dtype=np.float32)
                    Xs.append(self._feature_matrix(
                        L, E, np.full(len(E), t, dtype=np.int32), flag,
                        c, f, last, cnt, ema, w))
                    Ys.append(np.log1p(np.minimum(nu[t, E], 32)))

        if not Xs:
            return
        X = np.concatenate(Xs)
        Y = np.concatenate(Ys)
        if len(X) > cap:
            idx = rng.sample(range(len(X)), cap)
            X, Y = X[idx], Y[idx]

        model = HistGradientBoostingRegressor(
            max_iter=60, max_leaf_nodes=15, learning_rate=0.1,
            min_samples_leaf=40, l2_regularization=1.0,
            max_bins=64, random_state=42)
        model.fit(X, Y)
        # one bulk prediction, then closed-form ridge distillation
        target = model.predict(X)
        with np.errstate(all="ignore"):
            B = self._basis(X)
            A = B.T @ B
            A.flat[::A.shape[0] + 1] += 1e-2
            self.coef = np.linalg.solve(A, B.T @ target)
        Policy._CACHE[fp] = self.coef

    # ---------- online test path ----------
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.f95.setdefault(L, np.zeros(513))
        last = self.last.setdefault(L, np.full(513, -1000, dtype=np.int32))
        cnt = self.cnt.setdefault(L, np.zeros(513, dtype=np.int32))
        ema = self.ema.setdefault(L, np.zeros(513, dtype=np.float32))
        w = self.w.setdefault(L, np.zeros(513, dtype=np.float32))
        Policy._update_state(c, f, last, cnt, ema, w, t, sel, stats)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        if self.coef is None or not len(cands) or L >= 48:
            return sorted(cands, key=lambda e: c[e])[:k]
        E = np.asarray(cands, dtype=np.int32)
        Tt = np.full(len(E), t, dtype=np.int32)
        flag = np.zeros(len(E), dtype=np.float32)
        X = self._feature_matrix(L, E, Tt, flag, c, self.f95[L],
                                 self.last[L], self.cnt[L], self.ema[L], self.w[L])
        with np.errstate(all="ignore"):
            pred = np.clip(self._basis(X) @ self.coef, 0.0, np.log1p(64))
        score = self.WC * c[E] + pred
        order = np.lexsort((c[E], -score))
        return [cands[i] for i in order[:k]]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
