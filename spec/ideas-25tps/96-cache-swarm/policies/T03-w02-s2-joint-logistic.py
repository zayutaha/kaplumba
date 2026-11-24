"""T03-w02-s2 — joint learned reuse classifier for arena AND tier decisions.

a32-style 15-feature logistic P(expert reused within H=8 cycles), trained in fit()
on lfud0-simulated arena evictions of the TRAINING cycles. The same probability
drives both levels:

  arena_victims : evict candidates with LOWEST P(reuse) (tie-break today's c)
  tier_keep     : keep evicted expert iff P >= THETA
  tier_victims  : drop candidates with LOWEST P (tie-break tier LRU tl)

Falls back to Today's behaviour if fit() was not run / model unavailable.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

THETA = 0.10          # a32 MEASURED tuned value (validation slice of train)
H = 8
RATES = (0.5, 0.8, 0.95)
CAP = 64.0


class Policy:
    def __init__(self, S, T):
        self.c = {}                 # today's decayed count (0.5) per layer
        self.tl = {}                # tier last touch per (layer, expert)
        self.last = {}
        self.total = {}
        self.cnt = {}
        self.wdec = {}
        self.pf = {}
        self.X = {}
        self.P = {}
        self.W = None
        self.b = 0.0

    # -------------------------------------------------------------- features
    @staticmethod
    def _feat(X, layer, t, sel, dec, stats, last, total, cnt, wdec, pf):
        """Fill X [512,15] from current online state; mirror of a32.features()."""
        now = np.zeros((3, 512), dtype=np.float64)
        pfind = np.zeros(512, dtype=np.float64)
        if isinstance(stats, tuple):            # prefill: ("prefill", share[512])
            pfind = (np.asarray(stats[1], dtype=np.float64) > 0).astype(float)
        elif stats is not None:                 # decode routing stats [3,512]
            now = np.asarray(stats, dtype=np.float64)
        age = np.minimum(t - last, 1000.0)
        pf[:] = pfind
        share = pf / (pf.sum() + 1e-9)
        X[:, 0] = age
        X[:, 1] = np.log1p(age)
        X[:, 2] = total / (t + 1.0)
        X[:, 3:6] = cnt.T
        X[:, 6] = float(layer)
        X[:, 7] = (age == 0.0)
        X[:, 8:11] = now.T
        X[:, 11:13] = wdec.T
        X[:, 13] = pf
        X[:, 14] = share
        return X

    @staticmethod
    def _new_state():
        return (np.full(512, -1e6, dtype=np.float64), np.zeros(512, dtype=np.float64),
                np.zeros((3, 512), dtype=np.float64), np.zeros((2, 512), dtype=np.float64),
                np.zeros(512, dtype=np.float64), np.empty((512, 15), dtype=np.float64))

    @staticmethod
    def _advance(t, sel, stats, last, total, cnt, wdec):
        a = np.asarray(sel, dtype=np.int64)
        cnt *= np.asarray(RATES, dtype=np.float64)[:, None]
        wdec *= np.array([[0.5], [0.85]], dtype=np.float64)
        now = np.zeros((3, 512), dtype=np.float64)
        if stats is not None and not isinstance(stats, tuple):
            now = np.asarray(stats, dtype=np.float64)
        wdec += now[1]                      # a32: both decay tracks get routing weight
        last[a] = t
        total[a] += 1.0
        cnt[:, a] += 1.0

    # ------------------------------------------------------------------- fit
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        Xs, ys = [], []
        for L in layers:
            cyc = list(train[L])
            n = len(cyc)
            if not n:
                continue
            # next-use distance from future TRAINING cycles (labels only)
            nxt = np.full((n, 512), CAP, dtype=np.float64)
            seen = np.full(512, n + CAP, dtype=np.float64)
            for t in range(n - 1, -1, -1):
                nxt[t] = np.minimum(seen - t, CAP)
                for e in cyc[t][0]:
                    seen[e] = t
            last, total, cnt, wdec, pf, X = self._new_state()
            arena = set()
            for t, (sel, dec, stats) in enumerate(cyc):
                self._feat(X, L, t, sel, dec, stats, last, total, cnt, wdec, pf)
                self._advance(t, sel, stats, last, total, cnt, wdec)
                if not dec:
                    continue
                arena.update(sel)
                if len(arena) > 45:
                    cand = np.array(sorted(arena), dtype=np.int64)
                    keep = cand[np.argsort(-X[cand, 3], kind='stable')[:45]]
                    ev = np.setdiff1d(cand, keep)
                    arena = set(keep.tolist())
                    ev = ev[X[ev, 0] < 200]           # recently-seen experts (a32)
                    if len(ev):
                        Xs.append(X[ev].copy())
                        ys.append((nxt[t][ev] <= H).astype(int))
        if not Xs:
            return
        Xtr = np.vstack(Xs)
        ytr = np.concatenate(ys)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(Xtr), ytr)
        w = lr.coef_[0]
        self.W = w / sc.scale_
        self.b = float(lr.intercept_[0] - np.dot(w, sc.mean_ / sc.scale_))

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        st = self.last.get(L)
        if st is None:
            st = self._new_state()
            self.last[L], self.total[L], self.cnt[L] = st[0], st[1], st[2]
            self.wdec[L], self.pf[L] = st[3], st[4]
            self.X[L] = st[5]
        last, total, cnt, wdec, pf, X = (self.last[L], self.total[L], self.cnt[L],
                                         self.wdec[L], self.pf[L], self.X[L])
        self._feat(X, L, t, sel, dec, stats, last, total, cnt, wdec, pf)
        if self.W is not None:
            with np.errstate(all='ignore'):
                z = X @ self.W + self.b
            z = np.nan_to_num(z, nan=-30.0, posinf=30.0, neginf=-30.0)
            self.P[L] = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        else:
            self.P[L] = np.full(512, 0.5)
        self._advance(t, sel, stats, last, total, cnt, wdec)

    # ------------------------------------------------------------- decisions
    def arena_victims(self, L, t, cands, k):
        c = self.c.get(L)
        P = self.P.get(L)
        if P is None or c is None:
            return sorted(cands, key=lambda e: c[e])[:k] if c is not None else list(cands[:k])
        return sorted(cands, key=lambda e: (float(P[e]), float(c[e])))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        P = self.P.get(L)
        return bool(P[e] >= THETA) if P is not None else True

    def tier_victims(self, L, t, cands, k):
        P = self.P.get(L)
        if P is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (float(P[e]), self.tl.get((L, e), -1)))[:k]
