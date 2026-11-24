import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

np.seterr(all="ignore")

# T03-w01-s3: continuous next-use-DISTANCE regression driving BOTH cache levels.
# Same 15 online-computable spec-94 features as the s2 binary policy, but the
# label is log1p(min(cycles-to-next-use, CAP)) instead of a binary H=8 target.
# Value(e) = -predicted_log_distance: higher = predicted sooner reuse.
CAP = 64.0
RATES = (0.5, 0.8, 0.95)
NKEYS = 15
# tier-admission theta in DISTANCE units (cycles); 1e9 == keep every evictee.
THETA_GRID = (4, 8, 16, 32, 64, 128, 1e9)


def _feature_rows(L, cycles):
    """Offline features, computed AFTER cycle-t updates (matches observe())."""
    n = len(cycles)
    last = np.full(512, -10 ** 6, dtype=float)
    cnt = np.zeros((3, 512))
    total = np.zeros(512)
    nxt = np.full((n, 512), CAP, dtype=float)
    seen_next = np.full(512, n + CAP, dtype=float)
    for t in range(n - 1, -1, -1):
        nxt[t] = np.minimum(seen_next - t, CAP)
        for e in cycles[t][0]:
            seen_next[e] = t
    out = []
    wdec = np.zeros((2, 512))
    pf = np.zeros(512)
    dec_rates = np.array([[0.5], [0.85]])
    for t, (sel, dec, stats) in enumerate(cycles):
        wdec *= dec_rates
        now = stats if (stats is not None and not isinstance(stats, tuple)) else np.zeros((3, 512))
        wdec += now[1]
        for i, a in enumerate(RATES):
            cnt[i] *= a
        for e in sel:
            last[e] = t
            cnt[:, e] += 1.0
            total[e] += 1.0
        if isinstance(stats, tuple):
            pf = np.asarray(stats[1], dtype=float)
        age = np.minimum(t - last, 1000.0)
        X = np.column_stack((
            age, np.log1p(age), total / (t + 1.0),
            cnt[0], cnt[1], cnt[2],
            np.full(512, float(L)), (age == 0).astype(float),
            now[0], now[1], now[2],
            wdec[0], wdec[1],
            pf, pf / (pf.sum() + 1e-9)))
        out.append((X, nxt[t], sel, dec))
    return out


def _collect(rows, idx):
    """LFU-decayed arena-overflow decision samples with censored distance labels."""
    xs, ys = [], []
    for L, rr in rows.items():
        arena = set()
        for t in idx[L]:
            X, nxt, sel, dec = rr[t]
            arena.update(sel)
            if len(arena) > 45:                 # a32/s2 sample collection rule
                cand = np.asarray(sorted(arena), dtype=int)
                val = X[cand, 3]                # lfud0 decayed count
                keep = cand[np.argsort(-val, kind="stable")[:45]]
                ev = np.setdiff1d(cand, keep)
                arena = set(keep.tolist())
                ev = ev[X[ev, 0] < 200]         # recently-seen only
                if len(ev):
                    xs.append(X[ev])
                    ys.append(np.log1p(np.minimum(nxt[ev], CAP)))
    if not xs:
        return np.zeros((0, NKEYS)), np.zeros(0, dtype=float)
    return np.vstack(xs), np.concatenate(ys)


def _fit_model(X, y):
    sc = StandardScaler().fit(X)
    mdl = Ridge(alpha=10.0).fit(sc.transform(X), y)
    return sc, mdl


def _sim(P, cycles, val_from, S, T):
    """Local copy of score2t.run() semantics for theta validation."""
    Ls = sorted(cycles)
    free = acc = 0
    A = {L: set() for L in Ls}
    Ti = {L: set() for L in Ls}
    for t in range(max(len(c) for c in cycles.values())):
        for L in Ls:
            cyc = cycles[L]
            if t >= len(cyc):
                continue
            sel, dec, stats = cyc[t]
            s = set(sel)
            a, ti = A[L], Ti[L]
            if dec and t >= val_from[L]:
                free += len(s & a) + len(s & ti)
                acc += len(s)
            ti -= s
            a |= s
            P.observe(L, t, sel, dec, stats)
            if len(a) > S:
                cands = sorted(a - s)
                k = min(len(a) - S, len(cands))
                if k:
                    for e in P.arena_victims(L, t, cands, k):
                        a.discard(e)
                        if T and P.tier_keep(L, t, e):
                            ti.add(e)
            if len(ti) > T:
                cands = sorted(ti)
                k = len(ti) - T
                ti -= set(P.tier_victims(L, t, cands, k))
    return 100.0 * free / max(1, acc)


class Policy:
    """Joint continuous-distance policy: one Ridge model on log1p(next-use gap)
    supplies arena eviction (furthest out), tier admission (d <= theta), and
    tier eviction (furthest out). All five methods are local: the Mixed wrapper
    never falls back to Today's state."""

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.theta = None                 # set by fit(); None = keep-all
        self.log_theta = float("inf")
        self.sc = None
        self.mdl = None
        self.n = {}
        self.last, self.cnt, self.total = {}, {}, {}
        self.wdec, self.pf, self.X = {}, {}, {}
        self.val = {}                     # L -> value = -predicted log distance
        self.tl = {}
        self._pckey = None
        self._pcache = None

    # ---------------------------------------------------------------- training
    def fit(self, train):
        cycles = {L: list(train[L]) for L in sorted(train)}
        rows = {L: _feature_rows(L, cycles[L]) for L in cycles}
        all_dec = {L: [t for t, r in enumerate(rows[L]) if r[3]] for L in rows}
        fit_idx, val_idx = {}, {}
        for L, di in all_dec.items():
            cut = (2 * len(di)) // 3
            fit_idx[L], val_idx[L] = di[:cut], di[cut:]
        Xtr, ytr = _collect(rows, fit_idx)
        if len(ytr) < 100:
            Xtr, ytr = _collect(rows, all_dec)
        if len(ytr) < 100:
            return
        sc_v, mdl_v = _fit_model(Xtr, ytr)

        # DERIVED: theta tuned on the last third of the (first-half) train cycles
        # at the primary S=40,T=30, with keep-all represented by theta=1e9.
        best, bt = -1.0, 1e9
        val_from = {L: (val_idx[L][0] if val_idx[L] else 10 ** 9) for L in cycles}
        for th in THETA_GRID:
            V = Policy(self.S, self.T)
            V.sc, V.mdl = sc_v, mdl_v
            V.theta, V.log_theta = float(th), float(np.log1p(th))
            r = _sim(V, cycles, val_from, 40, 30)
            if r > best:
                best, bt = r, float(th)
        self.theta = bt
        self.log_theta = float(np.log1p(bt))

        Xa, ya = _collect(rows, all_dec)
        if len(ya) >= 100:
            self.sc, self.mdl = _fit_model(Xa, ya)
        else:
            self.sc, self.mdl = sc_v, mdl_v

    # ------------------------------------------------------------------- online
    def observe(self, L, t, sel, dec, stats):
        s = self.n.get(L, 0)
        self.n[L] = s + 1
        last = self.last.setdefault(L, np.full(512, -10 ** 6, dtype=float))
        cnt = self.cnt.setdefault(L, np.zeros((3, 512)))
        total = self.total.setdefault(L, np.zeros(512))
        wdec = self.wdec.setdefault(L, np.zeros((2, 512)))
        pf = self.pf.setdefault(L, np.zeros(512))

        wdec *= np.array([[0.5], [0.85]])
        now = stats if (stats is not None and not isinstance(stats, tuple)) else np.zeros((3, 512))
        wdec += now[1]
        for i, a in enumerate(RATES):
            cnt[i] *= a
        for e in sel:
            last[e] = s
            cnt[:, e] += 1.0
            total[e] += 1.0
        if isinstance(stats, tuple):
            pf[:] = np.asarray(stats[1], dtype=float)
        age = np.minimum(s - last, 1000.0)
        self.X[L] = np.column_stack((
            age, np.log1p(age), total / (s + 1.0),
            cnt[0], cnt[1], cnt[2],
            np.full(512, float(L)), (age == 0).astype(float),
            now[0], now[1], now[2],
            wdec[0], wdec[1],
            pf, pf / (pf.sum() + 1e-9)))
        self._pckey = None

    def _scores(self, L):
        key = (L, self.n.get(L, -1))
        if self._pckey != key:
            if self.mdl is None or L not in self.X:
                self._pcache = np.zeros(512)
            else:
                self._pcache = -self.mdl.predict(self.sc.transform(self.X[L]))
            self.val[L] = self._pcache
            self._pckey = key
        return self._pcache

    def _fb(self, L, cands, k):
        c = self.last.setdefault(L, np.full(512, -10 ** 6, dtype=float))
        return sorted(cands, key=lambda e: (c[e], e))[:k]

    def arena_victims(self, L, t, cands, k):
        if not k:
            return []
        if self.mdl is None:
            return self._fb(L, cands, k)
        v = self._scores(L)
        return sorted(cands, key=lambda e: (float(v[e]), e))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        if self.mdl is None:
            return True
        v = self._scores(L)
        return bool(-float(v[e]) <= self.log_theta)

    def tier_victims(self, L, t, cands, k):
        if not k:
            return []
        if self.mdl is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        v = self._scores(L)
        return sorted(cands, key=lambda e: (float(v[e]), e))[:k]
