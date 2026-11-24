import numpy as np
import bisect
import random
from sklearn.linear_model import LogisticRegression

CAP = 64
NF = 11
WINDOW = 16          # training pool: experts with a use in [t-WINDOW, t-1]
MAX_PAIRS = 100000   # cap on preference pairs (before symmetric augmentation)
MAX_C = 24           # max candidates sampled per decision cycle
REG_C = 0.01         # logistic regularization (screened: 1.0 vs 0.01)


class Policy:
    """Pairwise imitation of Belady's EVICTION ORDER on training cycles.

    At sampled training decision cycles we draw a pool of decision-time-plausible
    candidates, compute their 11 observable features and their TRUE remaining
    next-use gaps (capped at 64). We form preference pairs (keep, evict) with
    gap(keep) < gap(evict) and fit a linear scorer w so that
    score(keep) - score(evict) > 0, i.e. a logistic regression on the
    difference vector phi(keep) - phi(evict) with label 1.

    Online, arena_victims / tier_victims evict the LOWEST-scoring candidates
    (most Belady-evict-like). tier_keep admits all arena evictees. All five
    methods are local so Mixed(Today) never takes over.
    """

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.w = np.zeros(NF, dtype=np.float64)
        self.ready = False
        self.last = {}      # L -> int32[512], last use cycle (-1 if never)
        self.st0 = {}       # L -> float32[512], stats[0] at last use
        self.st1 = {}
        self.st2 = {}
        self.cnt = {}       # L -> float32[512], total past uses
        self.cursz = {}     # L -> current cycle sel size
        self.co = None      # (nlayers, 512, 512) float32 co-selection counts

    # ---------- training ----------
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        # NOTE: fit() is called once per (S,T,train) by the scorer; cache neither
        # w nor co -- a cached w without a rebuilt co zeroes feature 10 online.
        nl = max(layers) + 1
        ncyc = max(len(train[L]) for L in layers)
        # pairs per cycle ~= MAX_C//2; dynamic cap keeps total pairs bounded
        M = max(4, min(MAX_C, 2 * MAX_PAIRS // (len(layers) * ncyc)))
        rng = random.Random(1937)

        # co-selection counts from training cycles (diagonal zeroed)
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            if L >= nl:
                continue
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                if len(a):
                    co[L][np.ix_(a, a)] += 1.0
        for L in range(nl):
            np.fill_diagonal(co[L], 0.0)
        self.co = co

        D = []
        n_pairs = 0
        for L in layers:
            cycles = train[L]
            n = len(cycles)
            uses = [[] for _ in range(512)]      # expert -> use cycles
            info = [[] for _ in range(512)]      # expert -> (s0, s1, s2) at each use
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
                if n_pairs >= MAX_PAIRS:
                    break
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
                if len(pool) < 2:
                    continue

                cand = rng.sample(pool, min(M, len(pool)))
                rows, gaps = [], []
                for e in cand:
                    ts = uses[e]
                    j = bisect.bisect_right(ts, t) - 1
                    if j < 0:
                        continue
                    u = ts[j]
                    nxt = ts[j + 1] if j + 1 < len(ts) else None
                    gap = CAP if nxt is None else min(CAP, max(1, nxt - t))
                    s0, s1, s2 = info[e][j]
                    r = t - u
                    cosum = float(co[L][e][cur].sum()) if L < nl and len(cur) else 0.0
                    rows.append((1.0,
                                 np.log1p(min(r, 512)),
                                 np.log1p(s0),
                                 np.log1p(10.0 * max(0.0, s1)),
                                 s2,
                                 np.log1p(j + 1),
                                 L / 47.0,
                                 size / 77.0,
                                 np.log1p(t + 1),
                                 min(r, CAP) / CAP,
                                 np.log1p(cosum / size)))
                    gaps.append(gap)

                # pair smallest-gap candidates against largest-gap candidates
                order = sorted(range(len(gaps)), key=lambda i: gaps[i])
                half = len(order) // 2
                for i in range(half):
                    if n_pairs >= MAX_PAIRS:
                        break
                    a, b = order[i], order[len(order) - 1 - i]
                    if gaps[a] >= gaps[b]:
                        continue
                    D.append(np.asarray(rows[a]) - np.asarray(rows[b]))
                    n_pairs += 1

        if not D:
            return
        Xd = np.asarray(D, dtype=np.float64)
        # standardize pair-difference columns so L2 regularization is scale-free
        sd = Xd.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xs = Xd / sd
        # sklearn needs 2 classes: augment each positive pair with its mirror
        Xa = np.concatenate([Xs, -Xs], axis=0)
        ya = np.concatenate([np.ones(len(Xs)), np.zeros(len(Xs))])
        clf = LogisticRegression(C=REG_C, fit_intercept=False, solver="lbfgs",
                                 max_iter=200, tol=1e-5)
        clf.fit(Xa, ya)
        self.w = clf.coef_.ravel() / sd
        self.ready = True

    # ---------- online state ----------
    def observe(self, L, t, sel, dec, stats):
        ls = self.last.setdefault(L, np.full(512, -1, dtype=np.int32))
        a = np.asarray(sel, dtype=np.int32)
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

    def _score(self, L, t, cands):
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
        if self.co is not None and L < len(self.co):
            X[:, 10] = np.log1p(self.co[L][idx].sum(axis=1) / size)
        else:
            X[:, 10] = 0.0
        with np.errstate(all="ignore"):
            return X @ self.w

    def _fallback(self, L, cands, k):
        c = self.c.setdefault(L, np.zeros(513))
        return sorted(cands, key=lambda e: c[e])[:k]

    def arena_victims(self, L, t, cands, k):
        if not self.ready:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return sorted(cands)[:k]
        order = np.argsort(sc, kind="stable")[:k]   # LOWEST score = most evict-like
        return [cands[i] for i in order]

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        if not self.ready:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return sorted(cands)[:k]
        order = np.argsort(sc, kind="stable")[:k]
        return [cands[i] for i in order]
