import numpy as np
from sklearn.linear_model import LogisticRegression

# ---- tuning knobs (module-level so variants can be made by editing one line) ----
THRESH = 0.46            # predicted keep probability threshold
FEAT_MODE = 0           # 0: include tier-history feature; 1: exclude it
CF_DECAY = 0.995        # long-run decayed frequency
RW_DECAY = 0.9          # decay of routing-weight accumulator
RW_SCALE = 0.01         # scale of stats[1] routing weights before accumulation
MAX_TRAIN = 60000       # balanced subsample cap
INF = 10**6


class Policy:
    """Imitate Belady's combined-cache ADMISSION decision with a classifier.

    fit() simulates the two-tier cache on the TRAINING cycles: arena is exactly
    Today (decayed count, factor 0.5, evict lowest), tier is LRU.  At every
    arena->tier eviction event of expert e at time t, the label is 1 iff e is
    among the C=S+T experts with smallest next-use in the combined cache
    (arena ∪ tier, ranked with (e not in sel) first, exactly as in scorer's
    bound function); otherwise 0.  A LogisticRegression classifier on
    standardized online-observable features is trained on a balanced subsample.

    At test: arena_victims = Today, tier_victims = Today's LRU, and tier_keep
    admits only when the predicted keep probability exceeds THRESH.  This
    isolates the two-tier ADMISSION decision (ordering stays Today).
    """
    _model_cache = {}       # (S, T, fingerprint) -> fitted classifier

    def __init__(self, S, T):
        self.S = int(S)
        self.T = int(T)
        self.C = int(S) + int(T)
        self.c = {}                 # Today's decayed arena counts
        self.tl = {}                # (L, e) -> last tier insertion time
        self.st = {}                # L -> dict of online feature arrays
        self.shadow = {}            # L -> set of experts currently in tier
        self.model = None
        self._pending = {}          # (L, t) -> {e: predicted keep prob}

    # ------------------------------ helpers ------------------------------
    def _state(self, L):
        st = self.st.get(L)
        if st is None:
            st = {
                "cf": np.zeros(513),
                "lu": np.full(513, -1, dtype=np.int32),
                "uc": np.zeros(513),
                "ia": np.zeros(513),
                "rw": np.zeros(513),
                "tlast": np.full(513, -1, dtype=np.int32),
                "tenter": np.full(513, -1, dtype=np.int32),
            }
            self.st[L] = st
            self.shadow[L] = set()
        return st

    def _features(self, st, t, experts):
        cf, lu, uc, ia, rw, tlast = (
            st["cf"], st["lu"], st["uc"], st["ia"], st["rw"], st["tlast"])
        rows = []
        for e in experts:
            g = min(500, t - int(lu[e])) if lu[e] >= 0 else 500
            h = min(500, t - int(tlast[e])) if tlast[e] >= 0 else 500
            f = [st["c"][e], cf[e], g, uc[e], ia[e], np.log1p(rw[e])]
            if FEAT_MODE == 0:
                f.append(h)
            rows.append(f)
        return np.asarray(rows, dtype=np.float32)

    def _fp(self, train):
        items = sorted((L, c) for L, c in train.items() if isinstance(L, int))
        return (len(items), tuple(
            (L, len(c), tuple(c[0][0][:3]) if c else (),
             tuple(c[-1][0][:3]) if c else ()) for L, c in items))

    # --------------------------- fit (offline) ---------------------------
    def _build(self, train):
        X, y = [], []
        S, C = self.S, self.C
        for L, cycles in sorted(train.items()):
            if not isinstance(L, int) or not cycles:
                continue
            n = len(cycles)
            # next-use at each cycle (backward scan), int32 to keep it cheap
            nu = np.full(513, INF, dtype=np.int32)
            nt = np.empty((n, 513), dtype=np.int32)
            for t in range(n - 1, -1, -1):
                nt[t] = nu
                nu = nu.copy()
                nu[np.asarray(cycles[t][0], dtype=np.int32)] = t
            a, ti = set(), set()
            c = np.zeros(513)
            cf = np.zeros(513)
            lu = np.full(513, -1, dtype=np.int32)
            uc = np.zeros(513)
            ia = np.zeros(513)
            rw = np.zeros(513)
            tlast = np.full(513, -1, dtype=np.int32)
            tenter = np.full(513, -1, dtype=np.int32)
            for t, (sel, dec, stats) in enumerate(cycles):
                s = set(sel)
                for e in s & ti:
                    tlast[e] = t
                ti -= s
                a |= s
                c *= 0.5
                c[sel] += 1
                cf *= CF_DECAY
                cf[sel] += 1
                if stats is not None and hasattr(stats, "shape") and stats.ndim == 2:
                    rw *= RW_DECAY
                    rw[:512] += stats[1] * RW_SCALE
                for e in sel:
                    gap = t - int(lu[e]) if lu[e] >= 0 else 100
                    ia[e] = 0.7 * ia[e] + 0.3 * gap
                    lu[e] = t
                    uc[e] += 1
                if len(a) > S:
                    cands = sorted(a - s)
                    k = min(len(a) - S, len(cands))
                    v = sorted(cands, key=lambda e: c[e])[:k]
                    if v:
                        # Belady's combined-cache optimum at (L, t): the C
                        # experts with smallest next-use; current selections
                        # get priority exactly as in score2t.bound().
                        keepset = set(sorted(
                            a | ti, key=lambda e: (e not in s, int(nt[t, e])))[:C])
                        rows = []
                        for e in v:
                            g = min(500, t - int(lu[e])) if lu[e] >= 0 else 500
                            h = min(500, t - int(tlast[e])) if tlast[e] >= 0 else 500
                            f = [c[e], cf[e], g, uc[e], ia[e], np.log1p(rw[e])]
                            if FEAT_MODE == 0:
                                f.append(h)
                            rows.append(f)
                        X.extend(rows)
                        for e in v:
                            a.discard(e)
                            lab = 1 if e in keepset else 0
                            y.append(lab)
                            if lab:
                                ti.add(e)
                                tenter[e] = t
                            else:
                                tlast[e] = t
                if len(ti) > self.T:
                    cands = sorted(ti)
                    k = len(ti) - self.T
                    v = sorted(cands, key=lambda e: int(tenter[e]))[:k]
                    for e in v:
                        ti.discard(e)
                        tlast[e] = t
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8)

    def fit(self, train):
        key = (self.S, self.T, self._fp(train))
        if key in Policy._model_cache:
            self.model = Policy._model_cache[key]
            return
        X, y = self._build(train)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        if len(pos) < 10 or len(neg) < 10:
            self.model = None
            Policy._model_cache[key] = None
            return
        rng = np.random.default_rng(0)
        half = min(len(pos), len(neg), MAX_TRAIN // 2)
        idx = np.concatenate((rng.choice(pos, half, replace=False),
                              rng.choice(neg, half, replace=False)))
        rng.shuffle(idx)
        Xs = X[idx]
        mu = Xs.mean(axis=0)
        sd = Xs.std(axis=0) + 1e-6
        clf = LogisticRegression(C=1.0, max_iter=300, solver='lbfgs', random_state=0)
        clf.fit((Xs - mu) / sd, y[idx])
        self.model = (clf, mu, sd)
        Policy._model_cache[key] = self.model

    # --------------------------- online policy ---------------------------
    def observe(self, L, t, sel, dec, stats):
        st = self._state(L)
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        st["c"] = c
        cf = st["cf"]
        cf *= CF_DECAY
        cf[sel] += 1
        if stats is not None and hasattr(stats, "shape") and stats.ndim == 2:
            rw = st["rw"]
            rw *= RW_DECAY
            rw[:512] += stats[1] * RW_SCALE
        shadow = self.shadow[L]
        lu, uc, ia, tlast = st["lu"], st["uc"], st["ia"], st["tlast"]
        for e in sel:
            if e in shadow:
                tlast[e] = t
                shadow.discard(e)
            gap = t - int(lu[e]) if lu[e] >= 0 else 100
            ia[e] = 0.7 * ia[e] + 0.3 * gap
            lu[e] = t
            uc[e] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        if self.model is not None and v:
            st = self._state(L)
            X = self._features(st, t, v)
            clf, mu, sd = self.model
            p = clf.predict_proba((X - mu) / sd)[:, 1]
            self._pending[(L, t)] = {e: float(p[i]) for i, e in enumerate(v)}
        return v

    def tier_keep(self, L, t, e):
        probs = self._pending.get((L, t))
        if probs is not None:
            p = probs.pop(e, None)
        else:
            p = None
        if p is None:
            if self.model is None:
                p = 1.0
            else:
                st = self._state(L)
                clf, mu, sd = self.model
                p = float(clf.predict_proba((self._features(st, t, [e]) - mu) / sd)[0, 1])
        if p > THRESH:
            self.tl[(L, e)] = t
            self.shadow[L].add(e)
            self._state(L)["tenter"][e] = t
            return True
        self._state(L)["tlast"][e] = t
        return False

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        st = self._state(L)
        for e in v:
            self.shadow[L].discard(e)
            st["tlast"][e] = t
        return v
