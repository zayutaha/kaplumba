import numpy as np
import random
from sklearn.tree import DecisionTreeRegressor

# Blend weight on the Belady-learned (-normalized next-use) term;
# (1 - W) is the weight on raw co-selection affinity with the current active set.
W = 0.35

LOGMAX = float(np.log(1.0 + 1e4))   # cap for log(1+next_use) target / prediction
SAMPLE_PER_CYCLE = 16
MAX_SAMPLES = 60000
SEED = 12345

# fit() is called ~9 times per full run with only 3 distinct train sets; cache by fingerprint.
_FIT_CACHE = {}


def _fingerprint(train):
    return tuple(
        (L, len(c), tuple(c[0][0][:6]), tuple(c[-1][0][:6]))
        for L, c in sorted(train.items()) if isinstance(L, int)
    )


class Policy:
    """Hybrid tier eviction: Belady-learned next-use + raw co-occurrence affinity.

    fit(train):
      (a) per-layer 512x512 float32 co-selection counts (as T02-w01-s4);
      (b) backward scan for Belady next_use[t][e] labels; a forward pass builds
          online-observable features (decayed counts 0.5/0.95, log use count,
          recency, interarrival, layer id) for candidate-like experts and fits a
          SMALL DecisionTreeRegressor to log(1+next_use), capped at log(1+1e4).

    Online state is kept exactly as Today for arena/count bookkeeping.  At
    tier_victims each candidate e is scored as
          W * (-clip(logpred,0,LOGMAX)/LOGMAX) + (1-W) * affn(e)
    with affn = affinity / max-candidate-affinity (monotone in raw affinity, so
    W=0 reproduces the co-occurrence policy).  Evict the k LOWEST scores, with
    tier-LRU as tie-break.
    """

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c = {}        # decay 0.5, length 513 (EXACT Today state)
        self.c95 = {}      # decay 0.95, length 512
        self.cnt = {}      # total use counts
        self.last = {}     # last use cycle
        self.gap = {}      # most recent interarrival gap
        self.prev = {}     # previous use cycle
        self.tl = {}       # tier LRU time
        self.cur = {}      # current selected experts per layer
        self.co = None
        self.marg = None
        self.model = None
        self.nl = 0

    def _state(self, L):
        if L not in self.c:
            self.c[L] = np.zeros(513, dtype=np.float64)
            self.c95[L] = np.zeros(512, dtype=np.float64)
            self.cnt[L] = np.zeros(512, dtype=np.float64)
            self.last[L] = np.full(512, -1, dtype=np.int64)
            self.gap[L] = np.full(512, 10 ** 4, dtype=np.float64)
            self.prev[L] = np.full(512, -1, dtype=np.int64)

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        fp = _fingerprint(train)
        cached = _FIT_CACHE.get(fp)
        if cached is not None:
            self.co, self.marg, self.model, self.nl = cached
            return

        nl = max(layers) + 1
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        marg = np.zeros((nl, 512), dtype=np.float32)
        X, y = [], []
        rng = random.Random(SEED)

        for L in layers:
            cycles = train[L]
            n = len(cycles)
            if n == 0:
                continue
            sels = [np.asarray(c[0], dtype=np.int32) for c in cycles]

            # (a) co-selection counts
            for a in sels:
                co[L][np.ix_(a, a)] += 1.0
                marg[L][a] += 1.0

            # (b) Belady next-use labels: smallest u>t with e in sel[u]
            nxt = np.full((n, 512), 10 ** 6, dtype=np.int32)
            seen = np.full(512, 10 ** 6, dtype=np.int32)
            for t in range(n - 1, -1, -1):
                nxt[t] = seen
                seen[sels[t]] = t

            # forward pass reproducing online-observable features
            c05 = np.zeros(512, dtype=np.float64)
            c95 = np.zeros(512, dtype=np.float64)
            cnt = np.zeros(512, dtype=np.float64)
            last = np.full(512, -1, dtype=np.int64)
            gap = np.full(512, 10 ** 4, dtype=np.float64)
            prev = np.full(512, -1, dtype=np.int64)
            lf = L / 48.0
            for t in range(n):
                a = sels[t]
                for e in a:
                    p = prev[e]
                    if p >= 0:
                        gap[e] = t - p
                    prev[e] = t
                    last[e] = t
                    cnt[e] += 1.0
                c05 *= 0.5; c05[a] += 1.0
                c95 *= 0.95; c95[a] += 1.0

                pool = np.nonzero(cnt > 0)[0]
                if len(pool) > 0:
                    pool = pool[~np.isin(pool, a)]
                if len(pool) > SAMPLE_PER_CYCLE:
                    pool = np.array(rng.sample(pool.tolist(), SAMPLE_PER_CYCLE), dtype=np.int64)
                for e in pool:
                    rec = t - last[e] if last[e] >= 0 else 10 ** 4
                    X.append((c05[e], c95[e], np.log1p(cnt[e]),
                              min(rec, 200), min(gap[e], 200), lf))
                    y.append(min(np.log1p(float(nxt[t, e])), LOGMAX))

        model = None
        if X:
            Xa = np.asarray(X, dtype=np.float32)
            ya = np.asarray(y, dtype=np.float32)
            if len(ya) > MAX_SAMPLES:
                idx = rng.sample(range(len(ya)), MAX_SAMPLES)
                Xa, ya = Xa[idx], ya[idx]
            model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20,
                                          random_state=SEED)
            model.fit(Xa, ya)

        self.co, self.marg, self.model, self.nl = co, marg, model, nl
        _FIT_CACHE[fp] = (co, marg, model, nl)

    # ---- Online bookkeeping: EXACT Today behaviour ----
    def observe(self, L, t, sel, dec, stats):
        self._state(L)
        c = self.c[L]; c *= 0.5; c[sel] += 1.0        # Today's decayed count
        c95 = self.c95[L]; c95 *= 0.95; c95[sel] += 1.0
        cnt = self.cnt[L]; last = self.last[L]; gap = self.gap[L]; prev = self.prev[L]
        for e in sel:
            p = prev[e]
            if p >= 0:
                gap[e] = t - p
            prev[e] = t
            last[e] = t
            cnt[e] += 1.0
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    # ---- Hybrid scoring ----
    def tier_victims(self, L, t, cands, k):
        n = len(cands)
        x = self.cur.get(L)
        use_co = (x is not None and self.co is not None and L < len(self.co)
                  and len(x) > 0)
        if not use_co and self.model is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]

        a = np.asarray(cands, dtype=np.int32)

        # co-occurrence affinity, normalized to [0,1] over the candidate set
        if use_co:
            aff = self.co[L][a][:, x].sum(axis=1).astype(np.float64)
            amax = aff.max()
            affn = aff / (amax + 1e-6) if amax > 0 else np.zeros(n, dtype=np.float64)
        else:
            affn = np.zeros(n, dtype=np.float64)

        # learned -next-use term, normalized to [0,1]
        if self.model is not None and L in self.cnt:
            c05 = self.c[L]; c95 = self.c95[L]; cnt = self.cnt[L]
            last = self.last[L]; gap = self.gap[L]
            F = np.empty((n, 6), dtype=np.float32)
            for i, e in enumerate(cands):
                rec = t - last[e] if last[e] >= 0 else 10 ** 4
                F[i] = (c05[e], c95[e], np.log1p(cnt[e]),
                        min(rec, 200), min(gap[e], 200), L / 48.0)
            logp = np.clip(self.model.predict(F), 0.0, LOGMAX)
            predn = logp / LOGMAX
        else:
            predn = np.zeros(n, dtype=np.float64)

        score = W * (-predn) + (1.0 - W) * affn
        order = sorted(range(n), key=lambda i: (score[i],
                                                self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
