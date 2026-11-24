"""T03-w01-s1 -- a32 translated to the OFFICIAL score2t scorer (tier-only learned placement).

Faithful port of the a32 "learn" policy (spec 95, +9.6 pts in its own simulator) to the
official two-tier Policy API.  The learned key is used ONLY for tier decisions:

  * arena eviction: lfud0 (decayed count at rate 0.5), exactly as Today
  * tier_keep:      insert an arena-evicted expert only if P(reuse within H=8 cycles) >= theta
  * tier_victims:   drop the lowest-score tier experts (keep highest predicted reuse)

fit() trains a StandardScaler + LogisticRegression on the 15 spec-94 features, with labels
"(next use of that expert within H=8 cycles)" built from first-half training cycles only.
All features are maintained online in observe().  Prefill stats are ignored, matching a32
(a32's loader never produced prefill stats, so its `prefill`/`prefill_share` coefficients
are exactly zero -- verified in a32/out/twotier_results.json).

theta = 0.10: DERIVED by a32's tune_theta() on a validation slice of the training half
(grid 0.1..0.9 step 0.1, chose the boundary value); reused here, not re-tuned on test.

Mixed-wrapper safe: this Policy defines ALL of fit/observe/arena_victims/tier_keep/
tier_victims, so no default Today method ever runs against unmaintained Today state.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

H = 8
CAP = 64
RATES = (0.5, 0.8, 0.95)
WDECAY = np.array([[0.5], [0.85]])
THETA = 0.10
ZERO3 = np.zeros((3, 512))
NF = 15

# The scorer fits the same training set 3x (one per T config) per eval mode; cache the
# trained linear model by a cheap signature of the supplied training data.
_MODEL_CACHE = {}


def _cut_of(cycles):
    d = [i for i, c in enumerate(cycles) if c[1]]
    return d[len(d) // 2] if d else 0


def _train_features(layer, cycles):
    """a32.features(): 15-feature matrix per cycle + next-use label, from training cycles only."""
    T = len(cycles)
    last = np.full(512, -10**6, float)
    cnt = np.zeros((3, 512))
    total = np.zeros(512)
    nxt = np.full((T, 512), CAP, float)
    seen_next = np.full(512, T + CAP, float)
    for t in range(T - 1, -1, -1):
        nxt[t] = np.minimum(seen_next - t, CAP)
        for e in cycles[t][0]:
            seen_next[e] = t
    out = []
    wdec = np.zeros((2, 512))
    now = ZERO3
    for t, (sel, dec, stats) in enumerate(cycles):
        wdec *= WDECAY
        # a32 ignored prefill stats entirely (tuple -> zeros)
        now = ZERO3 if (stats is None or isinstance(stats, tuple)) else stats
        wdec += now[1]
        for i, a in enumerate(RATES):
            cnt[i] *= a
        last[sel] = t
        cnt[:, sel] += 1
        total[sel] += 1
        age = np.minimum(t - last, 1000.0)
        X = np.column_stack([age, np.log1p(age), total / (t + 1.0),
                             cnt[0], cnt[1], cnt[2],
                             np.full(512, float(layer)), (age == 0).astype(float),
                             now[0], now[1], now[2], wdec[0], wdec[1],
                             np.zeros(512), np.zeros(512)])
        out.append((X, nxt[t], sel, dec))
    return out


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.mu = self.sd = self.coef = self.b = None
        # online state, layer -> arrays
        self.last = {}
        self.cnt = {}
        self.total = {}
        self.wdec = {}
        self.now = {}
        self.c05 = {}          # arena decayed count (rate 0.5), identical to Today's self.c

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        sig = (sum(len(v) for v in train.values()),
               sum(sum(len(s) for s, _, _ in v) for v in train.values()),
               sum(e for v in train.values() for s, _, _ in v for e in s))
        if sig in _MODEL_CACHE:
            self.mu, self.sd, self.coef, self.b = _MODEL_CACHE[sig]
            return
        Xs, ys = [], []
        for L, cycles in train.items():
            rows = _train_features(L, cycles)
            cut = _cut_of(cycles)
            di = [i for i in range(cut) if rows[i][3]]
            arena = set()
            for t in di:
                X, nxt, sel, dec = rows[t]
                arena.update(sel)
                if len(arena) > 45:                      # a32 collect_evictions default S=45
                    cand = np.array(sorted(arena))
                    val = X[cand, 3]                     # lfud0 decayed count
                    keep = cand[np.argsort(-val, kind='stable')[:45]]
                    ev = np.setdiff1d(cand, keep)
                    arena = set(keep.tolist())
                    m = X[ev, 0] < 200                   # recently-seen experts only
                    ev = ev[m]
                    if len(ev):
                        Xs.append(X[ev])
                        ys.append((nxt[ev] <= H).astype(int))
        if not Xs:
            self.mu, self.sd, self.coef, self.b = (np.zeros(NF), np.ones(NF),
                                                   np.zeros(NF), 0.0)
            _MODEL_CACHE[sig] = (self.mu, self.sd, self.coef, self.b)
            return
        Xtr = np.vstack(Xs)
        ytr = np.concatenate(ys)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(Xtr), ytr)
        self.mu, self.sd = sc.mean_, sc.scale_
        self.coef, self.b = lr.coef_[0], float(lr.intercept_[0])
        _MODEL_CACHE[sig] = (self.mu, self.sd, self.coef, self.b)

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        if L not in self.cnt:
            self.last[L] = np.full(512, -10**6, float)
            self.cnt[L] = np.zeros((3, 512))
            self.total[L] = np.zeros(512)
            self.wdec[L] = np.zeros((2, 512))
            self.now[L] = ZERO3
            self.c05[L] = np.zeros(513)
        wdec = self.wdec[L]
        wdec *= WDECAY
        now = ZERO3 if (stats is None or isinstance(stats, tuple)) else stats
        self.now[L] = now
        wdec += now[1]
        cnt = self.cnt[L]
        for i, a in enumerate(RATES):
            cnt[i] *= a
        self.last[L][sel] = t
        cnt[:, sel] += 1
        self.total[L][sel] += 1
        c = self.c05[L]
        c *= 0.5
        c[sel] += 1

    # ------------------------------------------------------- arena (lfud0)
    def arena_victims(self, L, t, cands, k):
        c = self.c05[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    # -------------------------------------------------------- learned score
    def _featvec(self, L, t, exps):
        exps = np.asarray(exps, dtype=int)
        last, cnt, total = self.last[L], self.cnt[L], self.total[L]
        now, wdec = self.now[L], self.wdec[L]
        age = np.minimum(t - last[exps], 1000.0)
        X = np.empty((len(exps), NF), dtype=float)
        X[:, 0] = age
        X[:, 1] = np.log1p(age)
        X[:, 2] = total[exps] / (t + 1.0)
        X[:, 3:6] = cnt[:, exps].T
        X[:, 6] = float(L)
        X[:, 7] = (age == 0).astype(float)
        X[:, 8:11] = now[:, exps].T
        X[:, 11:13] = wdec[:, exps].T
        X[:, 13:] = 0.0                              # a32: prefill features were dead
        return X

    def _score(self, L, t, exps):
        x = (self._featvec(L, t, exps) - self.mu) / self.sd
        z = x.dot(self.coef) + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    # ------------------------------------------------------------ tier only
    def tier_keep(self, L, t, e):
        return bool(self._score(L, t, [e])[0] >= THETA)

    def tier_victims(self, L, t, cands, k):
        if k <= 0:
            return []
        exps = np.asarray(cands, dtype=int)
        sc = self._score(L, t, exps)
        # a32: stable descending keep on sorted candidates -> drop lowest score, and on
        # ties drop the largest expert id.
        order = np.lexsort((-exps, sc))              # primary score asc, then -id asc
        return [int(exps[i]) for i in order[:k]]
