import numpy as np
import bisect
import random

CAP = 64
NF = 11
WINDOW = 16          # training pool: experts with a use in [t-WINDOW, t-1]
MAX_SAMPLES = 100000


class Policy:
    """Supervised Belady imitation: learn a next-use-gap regressor on TRAINING cycles.

    Labels are the true remaining gap (in cycles, capped at 64) from a decision
    time t to the expert's next use. Features are all observable at decision time:
    recency, last-use verify stats (pick count / routing weight / row-0 flag),
    past-use count, layer id, current cycle size, time, and a bounded
    co-selection feature against the currently active experts.

    At test time arena_victims / tier_victims evict the candidates with the
    LARGEST predicted gap (least likely to return soon). tier_keep admits all
    arena evictions; admission control happens through the victim ranking.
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
        nl = max(layers) + 1
        ncyc = max(len(train[L]) for L in layers)
        M = max(1, min(24, MAX_SAMPLES // (len(layers) * ncyc)))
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

        Xs, ys = [], []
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
                cur = sels[t]
                curset = set(int(x) for x in cur)
                size = max(1, len(cur))
                # pool of decision-time-plausible candidates: last use BEFORE t
                # (an expert with a future use must stay eligible, otherwise every
                # label would be the cap), seen recently, not selected now.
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
                    cosum = float(co[L][e][cur].sum()) if L < nl and len(cur) else 0.0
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
            # co-sum against current sel; current selected experts are not candidates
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
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]

    def tier_keep(self, L, t, e):
        return True

    def tier_victims(self, L, t, cands, k):
        if not self.ready:
            return self._fallback(L, cands, k)
        sc = self._score(L, t, cands)
        if sc is None:
            return sorted(cands)[:k]
        order = np.argsort(-sc, kind="stable")[:k]
        return [cands[i] for i in order]
