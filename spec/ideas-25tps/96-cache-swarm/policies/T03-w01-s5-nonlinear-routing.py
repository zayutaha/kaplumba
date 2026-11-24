"""T03-w01-s5: NONLINEAR learned reuse model (RandomForest) on full routing stats.

Same target as the linear a32/s2 model: y = 1 if an arena-evicted expert is
reused within H=8 cycles.  Features (15) include age, log-age, lifetime freq,
decayed pick counts 0.5/0.8/0.95, layer, raw routing stats (rows picking,
routing-weight sum, row-0 pick) and weight-decayed stats (0.5/0.85), prefill
flag and prefill share.  Model is fit ONLY inside fit() on training-half
cycles; future routes are used solely to build labels there.

The score p is used at BOTH levels:
  arena_victims   -> evict the k lowest-p arena candidates
  tier_keep       -> admit an arena eviction iff p >= theta (theta DERIVED on a
                     validation slice of the train half via F0.5)
  tier_victims    -> drop the k lowest-p tier candidates

Mixed-wrapper safe: defines observe + all three victim/keep methods and keeps
its own decayed count and tier LRU timestamps.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

H = 8
N_TREES = 40
MAX_DEPTH = 8
MIN_LEAF = 40


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c05 = {}; self.c08 = {}; self.c095 = {}
        self.last = {}; self.freq = {}
        self.m05 = {}; self.m85 = {}
        self.cur = {}      # L -> (rows, wsum, row0) arrays of length 512
        self.prf = {}      # L -> (prefill_bool, pshare array)
        self.p = {}        # L -> score vector (512,) for current (L,t)
        self.tl = {}       # tier LRU timestamps (tie-break only)
        self.model = None
        self.theta = 0.5

    # ---- feature builder: identical in fit() simulation and online scoring ----
    @staticmethod
    def _X(L, t, ex, c05, c08, c095, last, freq, m05, m85,
           rows, wsum, row0, prefill, pshare):
        ex = np.asarray(ex, dtype=np.int64)
        n = len(ex)
        age = np.minimum((t - last[ex]).astype(np.float64), 200.0)
        X = np.empty((n, 15), dtype=np.float32)
        X[:, 0] = age
        X[:, 1] = np.log1p(np.maximum(age, 0.0))
        X[:, 2] = np.log1p(freq[ex])
        X[:, 3] = c05[ex]; X[:, 4] = c08[ex]; X[:, 5] = c095[ex]
        X[:, 6] = L / 48.0
        X[:, 7] = rows[ex]; X[:, 8] = wsum[ex]; X[:, 9] = row0[ex]
        X[:, 10] = m05[ex]; X[:, 11] = m85[ex]
        X[:, 12] = 1.0 if prefill else 0.0
        X[:, 13] = pshare[ex] if prefill else 0.0
        X[:, 14] = freq[ex] / (t + 1.0)
        return X

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        samples = []
        for L in layers:
            cycles = train[L]
            n = len(cycles)
            selsets = [set(c[0]) for c in cycles]
            c05 = np.zeros(513); c08 = np.zeros(513); c095 = np.zeros(513)
            last = np.full(513, -1000, dtype=np.int64); freq = np.zeros(513)
            m05 = np.zeros(513); m85 = np.zeros(513)
            rows = np.zeros(512); wsum = np.zeros(512); row0 = np.zeros(512)
            pshare = np.zeros(512); prefill = False
            arena = set()
            for t, (sel, dec, stats) in enumerate(cycles):
                c05 *= 0.5; c05[sel] += 1
                c08 *= 0.8; c08[sel] += 1
                c095 *= 0.95; c095[sel] += 1
                last[sel] = t; freq[sel] += 1
                rows[:] = 0.0; wsum[:] = 0.0; row0[:] = 0.0
                pshare[:] = 0.0; prefill = False
                if isinstance(stats, np.ndarray) and stats.ndim == 2:
                    m05 *= 0.5; m05[sel] += stats[1][sel]
                    m85 *= 0.85; m85[sel] += stats[1][sel]
                    rows[:] = stats[0]; wsum[:] = stats[1]; row0[:] = stats[2]
                elif isinstance(stats, tuple) and stats and stats[0] == "prefill":
                    prefill = True; pshare[:] = stats[1]
                s = set(sel)
                arena |= s
                if len(arena) > self.S:
                    cands = sorted(arena - s)
                    k = min(len(arena) - self.S, len(cands))
                    victims = sorted(cands, key=lambda e: c05[e])[:k]
                    fut = set()
                    for tt in range(t + 1, min(n, t + 1 + H)):
                        fut |= selsets[tt]
                    for e in victims:
                        x = self._X(L, t, [e], c05, c08, c095, last, freq,
                                    m05, m85, rows, wsum, row0, prefill, pshare)[0]
                        samples.append((x, 1 if e in fut else 0))
                        arena.discard(e)

        if len(samples) < 200:
            self.model = None
            return
        X = np.asarray([s[0] for s in samples], dtype=np.float32)
        y = np.asarray([s[1] for s in samples], dtype=np.int8)
        split = int(0.8 * len(y))
        model = RandomForestClassifier(
            n_estimators=N_TREES, max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_LEAF, max_features=0.8,
            random_state=0, n_jobs=1)
        model.fit(X[:split], y[:split])
        # theta: F0.5-optimal on validation slice (precision-weighted: tier is
        # capacity-limited, admitting a low-value expert displaces a good one)
        pv = model.predict_proba(X[split:])[:, 1]
        yv = y[split:]
        best = -1.0
        for th in np.linspace(0.20, 0.95, 31):
            pred = pv >= th
            tp = int(np.sum(pred & (yv == 1)))
            fp = int(np.sum(pred & (yv == 0)))
            fn = int(np.sum((~pred) & (yv == 1)))
            prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
            f = 1.25 * prec * rec / max(1e-9, 0.25 * prec + rec)
            if f > best:
                best = f; self.theta = float(th)
        self.model = model

    # ---- online bookkeeping + batch score ----
    def observe(self, L, t, sel, dec, stats):
        c05 = self.c05.setdefault(L, np.zeros(513)); c05 *= 0.5; c05[sel] += 1
        c08 = self.c08.setdefault(L, np.zeros(513)); c08 *= 0.8; c08[sel] += 1
        c095 = self.c095.setdefault(L, np.zeros(513)); c095 *= 0.95; c095[sel] += 1
        last = self.last.setdefault(L, np.full(513, -1000, dtype=np.int64)); last[sel] = t
        freq = self.freq.setdefault(L, np.zeros(513)); freq[sel] += 1
        m05 = self.m05.setdefault(L, np.zeros(513))
        m85 = self.m85.setdefault(L, np.zeros(513))
        rows = np.zeros(512); wsum = np.zeros(512); row0 = np.zeros(512)
        pshare = np.zeros(512); prefill = False
        if isinstance(stats, np.ndarray) and stats.ndim == 2:
            m05 *= 0.5; m05[sel] += stats[1][sel]
            m85 *= 0.85; m85[sel] += stats[1][sel]
            rows[:] = stats[0]; wsum[:] = stats[1]; row0[:] = stats[2]
        elif isinstance(stats, tuple) and stats and stats[0] == "prefill":
            prefill = True; pshare[:] = stats[1]
        self.cur[L] = (rows, wsum, row0)
        self.prf[L] = (prefill, pshare)
        if self.model is None:
            self.p[L] = freq[:512].copy()
        else:
            X = self._X(L, t, np.arange(512), c05, c08, c095, last, freq,
                        m05, m85, rows, wsum, row0, prefill, pshare)
            self.p[L] = self.model.predict_proba(X)[:, 1]

    def _score(self, L, e):
        p = self.p.get(L)
        if p is None:
            return float(self.freq.get(L, np.zeros(513))[e])
        return float(p[e])

    def arena_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: (self._score(L, e), self.c05[L][e]))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return self._score(L, e) >= self.theta

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: (self._score(L, e),
                                            self.tl.get((L, e), -1)))[:k]
