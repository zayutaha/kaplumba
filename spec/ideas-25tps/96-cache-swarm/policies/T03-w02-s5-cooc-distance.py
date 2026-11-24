import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Context-conditioned next-use distance model.
# fit(train): pooled normalized expert co-selection matrix + Ridge model of
# log1p(min(cycles-to-next-use, 32)) using per-expert decayed counts, lifetime
# freq, age, co-affinity with the CURRENT selection set and with the UNION of
# the last K selection sets, plus a layer-bias feature.
# The SAME predicted distance drives arena eviction (largest distance), tier
# admission (distance <= horizon) and tier eviction (largest distance).

K = 6          # length of the rolling recent-selection window
H = 8          # tier-admission horizon in cycles (threshold = log1p(H))
M = 16         # max training candidates per (layer, cycle)
NF = 9         # number of features


def _build_co(train):
    co = np.zeros((512, 512), dtype=np.float32)
    marg = np.zeros(512, dtype=np.float32)
    for L, cycles in train.items():
        if not isinstance(L, int):
            continue
        for sel, dec, stats in cycles:
            a = np.asarray(sel, dtype=np.int32)
            co[np.ix_(a, a)] += 1.0
            marg[a] += 1.0
    den = np.sqrt(np.outer(marg, marg)) + 1.0
    co /= den
    np.fill_diagonal(co, 1.0)
    return co.astype(np.float32)


def _gen_samples(train, co):
    Xs, ys = [], []
    for L, cycles in train.items():
        if not isinstance(L, int):
            continue
        n = len(cycles)
        if n < 3:
            continue
        sels = [np.asarray(c[0], dtype=np.int32) for c in cycles]
        sets = [set(c[0]) for c in cycles]
        nxt = [None] * n
        seen = {}
        for t in range(n - 1, -1, -1):
            nxt[t] = dict(seen)
            for e in sets[t]:
                seen[e] = t
        d05 = np.zeros(512, np.float32)
        d08 = np.zeros(512, np.float32)
        d095 = np.zeros(512, np.float32)
        freq = np.zeros(512, np.float32)
        last = np.full(512, -1000, np.int32)
        active = np.zeros(512, np.float32)
        window = []
        cur = np.zeros(512, np.float32)
        ln = L / 47.0
        for t in range(n):
            a = sels[t]
            window.append(a)
            active[a] += 1.0
            if len(window) > K:
                active[window.pop(0)] -= 1.0
            cur[:] = 0.0
            cur[a] = 1.0
            d05 *= 0.5; d05[a] += 1.0
            d08 *= 0.8; d08[a] += 1.0
            d095 *= 0.95; d095[a] += 1.0
            freq[a] += 1.0
            last[a] = t
            if t == 0:
                continue
            cand = sets[t - 1] | (sets[t - 2] if t >= 2 else set())
            cand -= sets[t]
            if not cand:
                continue
            cl = sorted(cand, key=lambda e: -d05[e])[:M]
            with np.errstate(all="ignore"):  # spurious float32 BLAS FP warnings
                aff_cur = co @ cur
                aff_rec = co @ active
            logage = np.log1p(np.maximum(t - last, 0).astype(np.float32))
            for e in cl:
                d = nxt[t].get(e)
                dist = min(d - t, 32) if d is not None else 32
                ys.append(np.log1p(dist))
                Xs.append([float(d05[e]), float(d08[e]), float(d095[e]),
                           float(freq[e]), float(logage[e]), 0.0,
                           float(aff_cur[e]), float(aff_rec[e]), ln])
    if not Xs:
        return np.zeros((0, NF), np.float32), np.zeros(0, np.float32)
    return np.asarray(Xs, np.float32), np.asarray(ys, np.float32)


class Policy:
    def __init__(self, S, T):
        # scorer copies BOUND methods, so self here is the Policy instance,
        # not the Mixed/Today wrapper: keep our own decayed-count and tier-LRU state.
        self.c = {}
        self.tl = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            self.co = None
            self.dist = None
            return
        self.co = _build_co(train)
        X, y = _gen_samples(train, self.co)
        if len(y) < 100:
            self.dist = None
            return
        self.sc = StandardScaler().fit(X)
        self.model = Ridge(alpha=10.0, solver="cholesky").fit(self.sc.transform(X), y)
        self.thr = float(np.log1p(H))
        self.dist = {L: None for L in layers}
        self.d05 = {L: np.zeros(512, np.float32) for L in layers}
        self.d08 = {L: np.zeros(512, np.float32) for L in layers}
        self.d095 = {L: np.zeros(512, np.float32) for L in layers}
        self.freq = {L: np.zeros(512, np.float32) for L in layers}
        self.last = {L: np.full(512, -1000, np.int32) for L in layers}
        self.curv = {L: np.zeros(512, np.float32) for L in layers}
        self.actv = {L: np.zeros(512, np.float32) for L in layers}
        self.win = {L: [] for L in layers}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        if self.dist is None or self.co is None or L not in self.dist:
            return
        a = np.asarray(sel, dtype=np.int32)
        d05 = self.d05[L]; d05 *= 0.5; d05[a] += 1.0
        d08 = self.d08[L]; d08 *= 0.8; d08[a] += 1.0
        d095 = self.d095[L]; d095 *= 0.95; d095[a] += 1.0
        freq = self.freq[L]; freq[a] += 1.0
        last = self.last[L]; age = t - last; last[a] = t
        cur = self.curv[L]; cur[:] = 0.0; cur[a] = 1.0
        act = self.actv[L]; w = self.win[L]
        w.append(a); act[a] += 1.0
        if len(w) > K:
            act[w.pop(0)] -= 1.0
        with np.errstate(all="ignore"):
            aff_cur = self.co @ cur
            aff_rec = self.co @ act
        feat = np.column_stack((d05, d08, d095, freq,
                                np.log1p(np.maximum(age, 0).astype(np.float32)),
                                cur, aff_cur, aff_rec,
                                np.full(512, L / 47.0, np.float32)))
        self.dist[L] = self.model.predict(self.sc.transform(feat))

    def arena_victims(self, L, t, cands, k):
        if self.dist is None or L not in self.dist:
            return sorted(cands, key=lambda e: self.c[L][e])[:k]
        d, c = self.dist[L], self.c[L]
        return sorted(cands, key=lambda e: (-float(d[e]), float(c[e])))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        if self.dist is None or L not in self.dist:
            return True
        return bool(float(self.dist[L][e]) <= self.thr)

    def tier_victims(self, L, t, cands, k):
        if self.dist is None or L not in self.dist:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        d = self.dist[L]
        return sorted(cands, key=lambda e: (-float(d[e]), self.tl.get((L, e), -1)))[:k]
