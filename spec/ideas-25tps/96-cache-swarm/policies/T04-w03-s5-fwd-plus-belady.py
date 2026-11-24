import numpy as np
import bisect
import random

# ---- base forward-tier constants (unchanged) ----
# weights for tier-victim score components (rank-normalised, higher = keep)
W_TRANS = 1.0   # forward successor demand: sum_{f in cur} W[f,e]
W_REV = 0.0     # reverse affinity: sum_{f in cur} W[e,f]
W_CO = 0.0      # same-cycle co-selection affinity with current set
W_FREQ = 0.0    # marginal training frequency of expert e
W_TODAY = 0.0   # Today's decayed recency count of e
W_LRU = 0.0     # last-use recency
HORIZON = 1
DECAY = 1.0
NORM = 1        # 1 = divide transition rows by source frequency (conditional P)

# ---- Belady-imitation correction constants ----
LAMBDA = 0.0   # weight of ranks(-predicted_gap) added to tier_victims score
CAP = 64
NF = 11
WINDOW = 16
MAX_SAMPLES = 100000


def ranks(x):
    """percentile ranks of 1-D array in [0,1] (higher x -> higher rank)."""
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Forward-demand tier eviction (T05 base) plus a supervised Belady
    next-use-gap correction stacked into the TIER victim score only.

    Arena = Today (tier_keep=True), transition model W / observe bookkeeping
    of the base are untouched; the extra online state below only feeds the
    learned gap predictor and cannot alter any decision when LAMBDA = 0.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        # Belady-imitation state
        self.w = np.zeros(NF, dtype=np.float64)
        self.ready = False
        self.last = {}
        self.st0 = {}
        self.st1 = {}
        self.st2 = {}
        self.cnt = {}
        self.cursz = {}

    def fit(self, train):
        # ---- base transition model (byte-for-byte unchanged) ----
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            tr = np.zeros((512, 512), dtype=np.float32)
            co = np.zeros((512, 512), dtype=np.float32)
            mg = np.zeros(512, dtype=np.float32)
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                mg[a] += 1.0
                co[np.ix_(a, a)] += 1.0
            for h in range(1, HORIZON + 1):
                d = np.float32(DECAY ** (h - 1))
                for i in range(len(cycles) - h):
                    tr[np.ix_(cycles[i][0], cycles[i + h][0])] += d
            if NORM == 1:
                rs = tr.sum(axis=1, keepdims=True)
                tr /= np.maximum(rs, 1.0)
            self.W[L], self.CO[L], self.MG[L] = tr, co, mg

        # ---- added: supervised Belady next-use-gap model ----
        self._fit_belady(train)

    def _fit_belady(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        ncyc = max(len(train[L]) for L in layers)
        M = max(1, min(24, MAX_SAMPLES // (len(layers) * ncyc)))
        rng = random.Random(1937)
        Xs, ys = [], []
        for L in layers:
            cycles = train[L]
            n = len(cycles)
            co = self.CO.get(L)
            if co is not None:
                co = co.copy()
                np.fill_diagonal(co, 0.0)
            else:
                co = np.zeros((512, 512), dtype=np.float32)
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
                    cosum = float(co[e][cur].sum()) if len(cur) else 0.0
                    x = (1.0,
                         np.log1p(min(r, 512)),
                         np.log1p(s0),
                         np.log1p(10.0 * max(0.0, s1)),
                         s2,
                         np.log1p(j + 1),
                         L / 47.0,
                         size / 77.0,
                         np.log1p(t + 1),
                         min(r, CAP) / CAP,
                         np.log1p(cosum / size))
                    Xs.append(x)
                    ys.append(np.log1p(gap))

        if not Xs:
            return
        X = np.asarray(Xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        with np.errstate(all="ignore"):
            A = X.T @ X + 0.5 * np.eye(NF)
            b = X.T @ y
            self.w = np.linalg.solve(A, b)
        self.ready = True

    def observe(self, L, t, sel, dec, stats):
        # ---- base bookkeeping (unchanged) ----
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t

        # ---- added bookkeeping for the Belady gap predictor ----
        a = np.asarray(sel, dtype=np.int32)
        ls = self.last.setdefault(L, np.full(512, -1, dtype=np.int32))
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

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        return True

    def _predict_gap(self, L, t, cands):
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
        X[:, 1] = np.log1p(np.minimum(r, 512))
        X[:, 2] = np.log1p(s0)
        X[:, 3] = np.log1p(10.0 * np.maximum(s1, 0.0))
        X[:, 4] = s2
        X[:, 5] = np.log1p(c)
        X[:, 6] = L / 47.0
        X[:, 7] = size / 77.0
        X[:, 8] = np.log1p(t + 1)
        X[:, 9] = np.minimum(r, CAP) / CAP
        co = self.CO.get(L)
        if co is not None:
            X[:, 10] = np.log1p(co[idx].sum(axis=1) / size)
        else:
            X[:, 10] = 0.0
        with np.errstate(all="ignore"):
            return X @ self.w

    def tier_victims(self, L, t, cands, k):
        if not cands:
            return []
        x = self.cur.get(L)
        n = len(cands)
        a = np.asarray(cands, dtype=np.int32)
        score = np.zeros(n, dtype=np.float64)
        if W_TRANS or W_REV:
            W = self.W.get(L)
            if W is not None and x is not None and len(x):
                if W_TRANS:
                    score += W_TRANS * ranks(W[x][:, a].sum(axis=0))
                if W_REV:
                    score += W_REV * ranks(W[a][:, x].sum(axis=1))
        if W_CO:
            CO = self.CO.get(L)
            if CO is not None and x is not None and len(x):
                score += W_CO * ranks(CO[a][:, x].sum(axis=1))
        if W_FREQ:
            MG = self.MG.get(L)
            if MG is not None:
                score += W_FREQ * ranks(MG[a])
        if W_TODAY:
            c = self.c.get(L)
            if c is not None:
                score += W_TODAY * ranks(np.array([c[e] for e in cands], dtype=np.float64))
        if W_LRU:
            score += W_LRU * ranks(np.array([-self.tl.get((L, e), 0) for e in cands], dtype=np.float64))

        # ---- added: Belady-imitation correction (higher score = reuse sooner) ----
        if LAMBDA and self.ready:
            gap = self._predict_gap(L, t, cands)
            if gap is not None:
                score += LAMBDA * ranks(-gap)

        # base tie-break unchanged
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
