import numpy as np
from bisect import bisect_right
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Joint learned next-use-distance model.  A compact Ridge on log1p(cycles to
# next use) drives BOTH arena eviction (largest predicted distance first) and
# tier placement/eviction (short predicted distance = keep/valuable).
NH = 512
CAP = 64.0                      # label cap (cycles)
RATES = (0.5, 0.8, 0.95)
KEEP_H = 12.0                   # tier admission horizon (cycles) -> log1p threshold
KEEP_LOG = float(np.log1p(KEEP_H))
Y_MAX = float(np.log1p(CAP))
N_FEAT = 11
BROADEN_EVERY = 8               # also label all experts periodically (full feature range)


def _stats_feats(stats):
    """Current-cycle routing features, length-512 arrays (row picks, weight, row0)."""
    row = np.zeros(NH, dtype=np.float32)
    wt = np.zeros(NH, dtype=np.float32)
    r0 = np.zeros(NH, dtype=np.float32)
    if stats is None:
        return row, wt, r0
    if isinstance(stats, tuple):                       # ("prefill", share)
        sh = np.asarray(stats[1], dtype=np.float32)
        row[:] = np.log1p(np.maximum(sh, 0.0) * 8.0)
        return row, wt, r0
    s = np.asarray(stats, dtype=np.float32)
    if s.ndim == 2 and s.shape[0] >= 3 and s.shape[1] >= NH:
        row[:] = np.log1p(np.maximum(s[0], 0.0))
        w = s[1]
        wt[:] = np.sign(w) * np.log1p(np.abs(w))
        r0[:] = s[2]
    return row, wt, r0


def _features(L, c05, c08, c095, freq, lu, t, sel, stats, n_layers):
    age = (t - lu).astype(np.float32)
    np.maximum(age, 0.0, out=age)
    np.minimum(age, 24.0, out=age)
    used = np.zeros(NH, dtype=np.float32)
    used[sel] = 1.0
    row, wt, r0 = _stats_feats(stats)
    X = np.empty((NH, N_FEAT), dtype=np.float32)
    X[:, 0] = c05
    X[:, 1] = c08
    X[:, 2] = c095
    X[:, 3] = np.log1p(freq)
    X[:, 4] = age
    X[:, 5] = np.log1p(age)
    X[:, 6] = used
    X[:, 7] = row
    X[:, 8] = wt
    X[:, 9] = r0
    X[:, 10] = L / max(1, n_layers - 1)
    return X


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}                 # Today's 0.5-decayed count (fallback + arena tie-break)
        self.tl = {}                # tier last-touch (LRU tie-break)
        self.st = {}                # per-layer online feature state
        self.pred = {}              # per-layer predicted log1p(next-use distance), length 512
        self.model = None
        self.scaler = None
        self.n_layers = 1
        self.ready = False

    # ---------------- training ----------------
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        self.n_layers = max(layers) + 1
        S = self.S
        cycles_by_L = {}
        uses_by_L = {}
        for L in layers:
            cycles = list(train[L])
            cycles_by_L[L] = cycles
            uses = [[] for _ in range(NH)]
            for t, (sel, dec, stats) in enumerate(cycles):
                for e in sel:
                    if 0 <= e < NH:
                        uses[e].append(t)
            uses_by_L[L] = uses

        Xs = []
        ys = []
        for L in layers:
            c05 = np.zeros(NH, dtype=np.float32)
            c08 = np.zeros(NH, dtype=np.float32)
            c095 = np.zeros(NH, dtype=np.float32)
            freq = np.zeros(NH, dtype=np.float32)
            lu = np.full(NH, -10000, dtype=np.int64)
            arena = set()
            uses = uses_by_L[L]
            for t, (sel, dec, stats) in enumerate(cycles_by_L[L]):
                a = np.asarray(sel, dtype=np.int32)
                c05 *= RATES[0]; c05[a] += 1.0
                c08 *= RATES[1]; c08[a] += 1.0
                c095 *= RATES[2]; c095[a] += 1.0
                freq[a] += 1.0
                lu[a] = t
                arena.update(sel)

                def label_rows(cands, X):
                    Xs.append(X[np.asarray(cands, dtype=np.int32)])
                    d = np.empty(len(cands), dtype=np.float64)
                    for i, e in enumerate(cands):
                        lst = uses[e]
                        j = bisect_right(lst, t)
                        nxt = (lst[j] - t) if j < len(lst) else CAP
                        d[i] = min(nxt, CAP)
                    ys.append(np.log1p(d))

                # periodic full-range sample: gives the model variance in age/frequency
                # so it does not extrapolate wildly on old tier residents.
                if t % BROADEN_EVERY == 0:
                    label_rows(range(NH), _features(L, c05, c08, c095, freq, lu, t, a, stats, self.n_layers))
                if len(arena) > S:
                    cands = sorted(arena - set(sel))
                    if cands:
                        X = _features(L, c05, c08, c095, freq, lu, t, a, stats, self.n_layers)
                        label_rows(cands, X)
                    # advance the simulated arena with Today's rule
                    k = min(len(arena) - S, len(cands))
                    if k:
                        for e in sorted(cands, key=lambda e: c05[e])[:k]:
                            arena.discard(e)

        if not Xs:
            return
        X = np.vstack(Xs).astype(np.float32)
        y = np.concatenate(ys)
        if X.shape[0] < 32 or not np.isfinite(y).all():
            return
        try:
            self.scaler = StandardScaler().fit(X)
            Xs2 = np.clip(self.scaler.transform(X), -8.0, 8.0)
            self.model = Ridge(alpha=10.0).fit(Xs2, y)
            self.ready = True
        except Exception:
            self.model = None
            self.scaler = None
            self.ready = False

    # ---------------- online ----------------
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        st = self.st.get(L)
        if st is None:
            st = (np.zeros(NH, dtype=np.float32),
                  np.zeros(NH, dtype=np.float32),
                  np.zeros(NH, dtype=np.float32),
                  np.zeros(NH, dtype=np.float32),
                  np.full(NH, -10000, dtype=np.int64))
            self.st[L] = st
        c05, c08, c095, freq, lu = st
        a = np.asarray(sel, dtype=np.int32)
        c05 *= RATES[0]; c05[a] += 1.0
        c08 *= RATES[1]; c08[a] += 1.0
        c095 *= RATES[2]; c095[a] += 1.0
        freq[a] += 1.0
        lu[a] = t
        if self.ready:
            X = _features(L, c05, c08, c095, freq, lu, t, a, stats, self.n_layers)
            Xs = np.clip(self.scaler.transform(X), -8.0, 8.0)
            with np.errstate(all="ignore"):
                p = np.asarray(self.model.predict(Xs), dtype=np.float64)
            np.clip(p, 0.0, Y_MAX, out=p)
            p[~np.isfinite(p)] = Y_MAX
            self.pred[L] = p

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        p = self.pred.get(L)
        if p is None or not k:
            return sorted(cands, key=lambda e: c[e])[:k]
        return sorted(cands, key=lambda e: (-float(p[e]), c[e]))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        p = self.pred.get(L)
        if p is None:
            return True
        return bool(float(p[e]) <= KEEP_LOG)

    def tier_victims(self, L, t, cands, k):
        p = self.pred.get(L)
        if p is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (-float(p[e]), self.tl.get((L, e), -1)))[:k]
