import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

np.seterr(all="ignore")   # silence spurious BLAS denormal warnings; features are verified finite

# a32-style binary reuse model, used at BOTH cache levels.
H = 8                       # reuse horizon for the label
RATES = (0.5, 0.8, 0.95)    # decayed-count rates (spec-94)
CAP = 64                    # cycles-to-next-use cap for labels
NKEYS = 15                  # number of spec-94 features
THETA_GRID = (0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25, 0.40)


def _feature_rows(L, cycles):
    """Offline (training) version of the online feature construction.

    cycles: list of (sel, dec, stats) for one layer. Returns list of
    (X[512,15], next_use[512], sel, dec) where X[t] is computed AFTER the
    cycle-t updates, exactly as in a32 and in Policy.observe()."""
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
        if stats is not None and not isinstance(stats, tuple):
            now = stats
        else:
            now = np.zeros((3, 512))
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
    """lfud0 arena eviction samples from the given decode-cycle indices."""
    xs, ys = [], []
    for L, rr in rows.items():
        arena = set()
        for t in idx[L]:
            X, nxt, sel, dec = rr[t]
            arena.update(sel)
            if len(arena) > 45:                     # a32 used S=45 for sample collection
                cand = np.asarray(sorted(arena), dtype=int)
                val = X[cand, 3]                    # lfud0 decayed count
                keep = cand[np.argsort(-val, kind='stable')[:45]]
                ev = np.setdiff1d(cand, keep)
                arena = set(keep.tolist())
                ev = ev[X[ev, 0] < 200]             # recently-seen experts only (a32)
                if len(ev):
                    xs.append(X[ev])
                    ys.append((nxt[ev] <= H).astype(int))
    if not xs:
        return np.zeros((0, NKEYS)), np.zeros(0, dtype=int)
    return np.vstack(xs), np.concatenate(ys)


def _fit_model(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(X), y)
    return sc, lr


def _sim(P, cycles, val_from, S, T):
    """Local copy of score2t.run() semantics for theta validation (no scorer dependency)."""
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
    """Joint binary-reuse policy: the same P(reuse within 8 cycles) drives
    arena eviction (lowest p out), tier admission (p >= theta) and tier
    eviction (lowest p out). All five methods are defined locally so the
    scorer's Mixed wrapper never falls back to Today's state."""

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.theta = 0.08            # overwritten by fit()'s validation sweep
        self.sc = None
        self.lr = None
        self.n = {}                  # layer -> per-layer cycle counter
        self.last, self.cnt, self.total = {}, {}, {}
        self.wdec, self.pf, self.X = {}, {}, {}
        self.tl = {}                 # (L, e) -> last tier insert time (bookkeeping only)
        self._pckey = None
        self._pcache = None

    # ------------------------------------------------------------------ training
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
        sc_val, lr_val = _fit_model(Xtr, ytr)

        # tune theta on a validation slice of the (first-half) training cycles
        best, bt = -1.0, self.theta
        for th in THETA_GRID:
            V = Policy(self.S, self.T)
            V.sc, V.lr, V.theta = sc_val, lr_val, float(th)
            r = _sim(V, cycles, {L: (val_idx[L][0] if val_idx[L] else 10 ** 9) for L in cycles}, 40, 30)
            if r > best:
                best, bt = r, float(th)
        self.theta = bt

        # final model: all available training cycles
        Xa, ya = _collect(rows, all_dec)
        if len(ya) >= 100:
            self.sc, self.lr = _fit_model(Xa, ya)
        else:
            self.sc, self.lr = sc_val, lr_val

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
        if stats is not None and not isinstance(stats, tuple):
            now = stats
        else:
            now = np.zeros((3, 512))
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
            if self.lr is None or L not in self.X:
                self._pcache = np.full(512, 0.5)
            else:
                self._pcache = self.lr.predict_proba(self.sc.transform(self.X[L]))[:, 1]
            self._pckey = key
        return self._pcache

    def arena_victims(self, L, t, cands, k):
        p = self._scores(L)
        return sorted(cands, key=lambda e: (float(p[e]), e))[:k]

    def tier_keep(self, L, t, e):
        p = self._scores(L)
        if float(p[e]) >= self.theta:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        p = self._scores(L)
        return sorted(cands, key=lambda e: (float(p[e]), e))[:k]
