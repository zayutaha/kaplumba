import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

# Belady-next-use imitation, applied ONLY to tier victim ordering.
# Arena eviction = Today decayed-count (0.5); tier_keep = Today.
_MODEL_CACHE = {}
_MAXTRAIN = 60000
_SENT = 10 ** 6


def _f(c05, c095, since, ucnt, affrank, logaff, lid, gema, rw, tage):
    return (c05, c095, min(since, 300.0), min(ucnt, 300.0),
            affrank, min(logaff, 14.0), lid,
            min(gema, 300.0), min(rw, 20.0), min(tage, 400.0))


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        # Today bookkeeping (must be exact: Mixed overrides observe/tier_keep/arena_victims)
        self.c = {}
        self.tl = {}
        # online feature state
        self.c095 = {}
        self.last = {}
        self.gap = {}
        self.usec = {}
        self.rw = {}
        self.cur = {}
        self.co = None
        self.models = None

    def observe(self, L, t, sel, dec, stats):
        # exact Today arena state
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        if L not in self.c095:
            self.c095[L] = np.zeros(513)
            self.usec[L] = np.zeros(513, dtype=np.int32)
            self.last[L] = {}
            self.gap[L] = {}
            self.rw[L] = {}
        c9 = self.c095[L]
        c9 *= 0.95
        c9[sel] += 1
        uc = self.usec[L]
        last = self.last[L]
        gp = self.gap[L]
        rw = self.rw[L]
        rwm = None
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2 and stats.shape[1] >= 512:
            rwm = stats[1] / np.maximum(1.0, stats[0])
        for e in sel:
            prev = last.get(e)
            if prev is not None:
                g = float(t - prev)
                old = gp.get(e)
                gp[e] = 0.5 * old + 0.5 * g if old is not None else g
            else:
                gp[e] = 8.0
            last[e] = t
            uc[e] += 1
            if rwm is not None:
                w = float(rwm[e])
                old = rw.get(e)
                rw[e] = 0.7 * old + 0.3 * w if old is not None else w
        self.cur[L] = set(sel)

    # ---------- Today arena / tier_keep ----------
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def _batch_features(self, L, t, cands):
        xs = self.cur.get(L)
        xl = list(xs) if xs else []
        affs = np.asarray([self.co[L][e, xl].sum() if xl else 0.0
                           for e in cands], dtype=np.float64)
        ranks = np.argsort(np.argsort(affs)).astype(np.float64) / max(1, len(affs))
        features = []
        c = self.c[L]
        c9 = self.c095[L]
        uc = self.usec[L]
        last = self.last[L]
        gp = self.gap[L]
        rwmap = self.rw[L]
        for i, e in enumerate(cands):
            lv = last.get(e)
            since = (t - lv) if lv is not None else 300.0
            tv = self.tl.get((L, e))
            tage = (t - tv) if tv is not None else 400.0
            features.append(_f(c[e], c9[e], since, uc[e],
                               ranks[i], np.log1p(affs[i]), L / 47.0,
                               gp.get(e, 8.0), rwmap.get(e, 0.0), tage))
        return np.asarray(features, dtype=np.float32), affs

    # ---------- learned tier victim ordering ----------
    def tier_victims(self, L, t, cands, k):
        if self.model is None or not cands:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        X, affs = self._batch_features(L, t, cands)
        if hasattr(self.model, "_raw_predict"):
            pred = self.model._raw_predict(X, n_threads=1).ravel()
        else:
            pred = self.model.predict(X)
        order = sorted(range(len(cands)),
                       key=lambda i: (-float(pred[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]

    # ---------- fit: Belady next-use imitation on TRAINING cycles ----------
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L in layers:
            cm = co[L]
            for sel, dec, stats in train[L]:
                a = np.asarray(sel, dtype=np.int32)
                cm[np.ix_(a, a)] += 1.0
        self.co = co
        sig = (self.S, self.T,
               tuple((L, len(train[L]),
                      tuple(train[L][0][0][:2]) if train[L] else (),
                      tuple(train[L][-1][0][:2]) if train[L] else ()) for L in layers))
        self.model = _MODEL_CACHE.get(sig)
        if self.model is not None:
            return
        Xs = []
        ys = []
        rng = np.random.RandomState(0)
        S, T = self.S, self.T
        for L in layers:
            cycles = train[L]
            n = len(cycles)
            if not n:
                continue
            # Belady labels: next use of e after cycle t
            nxt = [None] * n
            seen = {}
            for t in range(n - 1, -1, -1):
                nxt[t] = dict(seen)
                for e in cycles[t][0]:
                    seen[e] = t
            cm = co[L]
            c05 = np.zeros(513)
            c9 = np.zeros(513)
            uc = np.zeros(513, dtype=np.int32)
            last = {}
            gp = {}
            rwmap = {}
            a = set()
            ti = set()
            tl = {}
            for t in range(n):
                sel, dec, stats = cycles[t]
                s = set(sel)
                c05 *= 0.5
                c05[sel] += 1.0
                c9 *= 0.95
                c9[sel] += 1.0
                rwm = None
                if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2 and stats.shape[1] >= 512:
                    rwm = stats[1] / np.maximum(1.0, stats[0])
                for e in sel:
                    prev = last.get(e)
                    if prev is not None:
                        g = float(t - prev)
                        old = gp.get(e)
                        gp[e] = 0.5 * old + 0.5 * g if old is not None else g
                    else:
                        gp[e] = 8.0
                    last[e] = t
                    uc[e] += 1
                    if rwm is not None:
                        w = float(rwm[e])
                        old = rwmap.get(e)
                        rwmap[e] = 0.7 * old + 0.3 * w if old is not None else w
                # arena -> tier transition (Today-like) to define tier candidates and age
                ti -= s
                a |= s
                if len(a) > S:
                    cands = sorted(a - s)
                    kk = min(len(a) - S, len(cands))
                    v = sorted(cands, key=lambda e: c05[e])[:kk]
                    for e in v:
                        a.discard(e)
                        ti.add(e)
                        tl[e] = t
                # training examples: the tier candidate pool, with affinity rank within pool
                pool = list(ti)
                if pool:
                    xsel = list(s)
                    affs = np.asarray([cm[e, xsel].sum() for e in pool], dtype=np.float64)
                    ranks = np.argsort(np.argsort(affs)).astype(np.float64) / len(pool)
                    nt = nxt[t]
                    nus = np.asarray([min(nt.get(e, _SENT), _SENT) for e in pool],
                                     dtype=np.float64)
                    nuranks = np.argsort(np.argsort(nus)).astype(np.float64) / len(pool)
                    for i, e in enumerate(pool):
                        lv = last.get(e)
                        since = (t - lv) if lv is not None else 300.0
                        tv = tl.get(e)
                        tage = (t - tv) if tv is not None else 400.0
                        Xs.append(_f(c05[e], c9[e], since, uc[e],
                                     ranks[i], np.log1p(affs[i]), L / 47.0,
                                     gp.get(e, 8.0), rwmap.get(e, 0.0), tage))
                        ys.append(float(nuranks[i]))
                if len(ti) > T:
                    v = sorted(ti, key=lambda e: tl.get(e, -1))[:len(ti) - T]
                    ti -= set(v)
        if not Xs:
            return
        X = np.asarray(Xs, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float32)
        if len(y) > _MAXTRAIN:
            idx = rng.choice(len(y), _MAXTRAIN, replace=False)
            X = X[idx]
            y = y[idx]
        m = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=31,
                                          learning_rate=0.06, l2_regularization=1.0,
                                          min_samples_leaf=30, random_state=0)
        m.fit(X, y)
        self.model = m
        _MODEL_CACHE[sig] = m
