"""T03-w03-s1 — co-anchored learned hazard gate + mild tier overlay.

fit(train):
  (a) per-layer decayed (0.99) co-selection matrix, byte-equivalent to
      policies/T08-w01-s4-decay99.py;
  (b) ONE pooled logistic P(reuse within H=8 cycles) on 5 cheap features
      measured at the cycle AFTER the online updates:
        log1p(raw decay99 co-affinity to current selected set),
        Today decayed count c05, log1p(age since last use),
        lifetime frequency / t, used-now flag.
      Labels come only from next-use distances inside the training slice.
      Features standardized; model stored in original-feature units.
  Everything is memoized at module level keyed by a train signature.

Online: arena count c *= 0.5; c[sel] += 1 and arena_victims = lowest c05
(byte-for-byte Today).  tier_keep admits only the top GATE_FRAC fraction of
this cycle's arena evictees by predicted P (a rank gate, not an absolute
threshold: robust to score drift between sc1 train and sc2 test).
tier_victims evicts the lowest (raw decay99 affinity + GAMMA * std(aff) *
rank01(P)), where rank01=0 for the highest-P candidate.  Scaling the rank
by the candidate affinity standard deviation keeps GAMMA interpretable as a
fraction of one "affinity unit"; GAMMA=0 is exactly decay99's ordering.
No file access; only numpy/sklearn.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DECAY = 0.99
H = 8
ARENA_S = 40
AGE_CAP = 1000.0
GAMMA = 0.15          # quick-screen value
GATE_FRAC = 0.75     # admit top 75% of arena evictees by P
CACHE = {}           # module-level memo shared across scorer configs


def _sig(train):
    layers = sorted(k for k in train if isinstance(k, int))
    return tuple((L, len(train[L]),
                  tuple(train[L][0][0][:3]), tuple(train[L][-1][0][:3]),
                  sum(len(c[0]) for c in train[L])) for L in layers)


def _features(aff, c05, age, freq, used):
    X = np.empty((512, 5), dtype=np.float64)
    X[:, 0] = np.log1p(aff)
    X[:, 1] = c05[:512]
    X[:, 2] = np.log1p(np.minimum(age, AGE_CAP))
    X[:, 3] = freq
    X[:, 4] = used
    return X


def _build(train):
    layers = sorted(k for k in train if isinstance(k, int))
    nl = (max(layers) + 1) if layers else 0
    co = np.zeros((nl, 512, 512), dtype=np.float32)
    for L, cycles in train.items():
        m = co[L]
        n = len(cycles)
        for i, (sel, dec, stats) in enumerate(cycles):
            a = np.asarray(sel, dtype=np.int32)
            m[np.ix_(a, a)] += DECAY ** (n - 1 - i)

    Xs, ys = [], []
    for L in layers:
        cyc = train[L]
        n = len(cyc)
        if not n:
            continue
        # next-use distance measured strictly inside the training slice
        nxt = np.full((n, 512), 1e9, dtype=np.float64)
        seen = np.full(512, 1e9, dtype=np.float64)
        for t in range(n - 1, -1, -1):
            nxt[t] = seen - t
            for e in cyc[t][0]:
                seen[e] = t
        last = np.full(512, -1e6, dtype=np.float64)
        total = np.zeros(512, dtype=np.float64)
        c = np.zeros(513, dtype=np.float64)
        arena = set()
        for t, (sel, dec, stats) in enumerate(cyc):
            a = np.asarray(sel, dtype=np.int32)
            c *= 0.5
            c[sel] += 1.0                      # Today's decayed count
            last[a] = t
            total[a] += 1.0
            aff = co[L][:, a].sum(axis=1)
            used = np.zeros(512, dtype=np.float64)
            used[a] = 1.0
            X = _features(aff, c, t - last, total / (t + 1.0), used)
            arena.update(sel)
            if len(arena) > ARENA_S:
                cands = sorted(arena - set(sel))
                k = len(arena) - ARENA_S
                v = sorted(cands, key=lambda e: c[e])[:k]
                if v:
                    vi = np.asarray(v, dtype=np.int32)
                    Xs.append(X[vi])
                    ys.append((nxt[t, vi] <= H).astype(np.int64))
                    arena.difference_update(v)
    if not Xs:
        return co, None, 0.0
    Xtr = np.vstack(Xs)
    ytr = np.concatenate(ys)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=200, C=1.0).fit(sc.transform(Xtr), ytr)
    w = lr.coef_[0]
    W = w / sc.scale_
    b = float(lr.intercept_[0] - np.dot(w, sc.mean_ / sc.scale_))
    return co, W, b


def _state(self, L):
    if not hasattr(self, "_last"):
        self._last = {}
        self._total = {}
        self._P = {}
        self._sel = {}
    if L not in self._last:
        self._last[L] = np.full(512, -1e6, dtype=np.float64)
        self._total[L] = np.zeros(512, dtype=np.float64)
        self._P[L] = None
        self._sel[L] = np.zeros(0, dtype=np.int32)
    return self._last[L], self._total[L]


class Policy:
    """Every method is defined locally because score2t's Mixed wrapper
    rebinds them onto its own instance (which lacks our __init__ state)."""

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self._admit = set()

    def fit(self, train):
        sig = _sig(train)
        if CACHE.get("sig") != sig:
            co, W, b = _build(train)
            CACHE["sig"] = sig
            CACHE["co"] = co
            CACHE["W"] = W
            CACHE["b"] = b

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1.0
        last, total = _state(self, L)
        a = np.asarray(sel, dtype=np.int32)
        last[a] = t
        total[a] += 1.0
        co = CACHE.get("co")
        P = None
        if co is not None and L < len(co) and CACHE.get("W") is not None:
            aff = co[L][:, a].sum(axis=1)
            used = np.zeros(512, dtype=np.float64)
            used[a] = 1.0
            X = _features(aff, c, t - last, total / (t + 1.0), used)
            z = X @ CACHE["W"] + CACHE["b"]
            z = np.nan_to_num(z, nan=-30.0, posinf=30.0, neginf=-30.0)
            P = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        self._P[L] = P
        self._sel[L] = a

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        P = self._P.get(L) if hasattr(self, "_P") else None
        admit = set(v)
        if P is not None and k > 1:
            pv = np.asarray([P[e] for e in v], dtype=np.float64)
            order = np.argsort(-pv, kind="stable")
            m = max(1, int(np.ceil(GATE_FRAC * k)))
            admit = set(v[i] for i in order[:m])
        self._admit = admit
        return v

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return (e in self._admit) if hasattr(self, "_admit") else True

    def tier_victims(self, L, t, cands, k):
        co = CACHE.get("co")
        P = self._P.get(L) if hasattr(self, "_P") else None
        x = self._sel.get(L) if hasattr(self, "_sel") else None
        if (co is None or P is None or x is None or not len(x) or not cands
                or L >= len(co)):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = co[L][a][:, x].sum(axis=1).astype(np.float64)
        pv = np.asarray([P[e] for e in cands], dtype=np.float64)
        order = np.argsort(-pv, kind="stable")
        rank = np.empty(len(cands), dtype=np.float64)
        rank[order] = np.arange(len(cands), dtype=np.float64)
        if len(cands) > 1:
            rank /= (len(cands) - 1)
        scale = max(float(np.std(aff)), 1.0)
        score = aff + GAMMA * scale * rank
        idx = sorted(range(len(cands)),
                     key=lambda i: (score[i], self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in idx[:k]]
