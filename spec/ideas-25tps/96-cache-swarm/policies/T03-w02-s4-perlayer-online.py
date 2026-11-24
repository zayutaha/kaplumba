import numpy as np

class Policy:
    """Per-layer linear next-use-distance models with online reappearance adaptation.

    fit(train): for each layer, train ridge on P(reuse within 8 cycles) from
    per-expert features (decayed counts 0.5/0.8/0.95, lifetime freq, age,
    used-last-cycle, prefill/rows/row0 traces). A pooled model is the fallback.

    observe(): keep Today's 0.5-decayed count and tier last-touch state, update
    counters, and when an expert reappears nudge that layer's weights toward the
    observed log-gap using the feature row and prediction stored at its previous
    appearance (past only).

    Decisions: arena evicts the largest predicted distance (tie: Today's c05),
    tier keeps predicted distance <= log1p(HORIZON), tier drops the largest
    predicted distance (tie: tier LRU).
    """
    LR = 0.02
    HORIZON = 8          # reuse window (cycles) for the binary training label
    THRESH = 0.85        # minimum predicted reuse probability for tier admission
    NF = 10

    def __init__(self, S, T):
        self.c = {}                 # Today-compatible decayed count, per layer
        self.tl = {}                # Today-compatible tier last touch
        self.st = {}                # per-layer feature state
        self.models = {}            # per-layer trained model dicts
        self.pooled = None          # fallback model
        self.prevx = {}             # (512, NF) standardized row at last appearance
        self.prevp = {}             # (512,) prediction stored at last appearance
        self.prevt = {}             # (512,) last appearance cycle
        self.predcache = {}         # (L, t) -> predictions

    # ---------- feature state ----------
    @staticmethod
    def _new():
        z = np.zeros(512, dtype=np.float32)
        return {
            "c05": z.copy(), "c08": z.copy(), "c095": z.copy(),
            "freq": z.copy(), "pf": z.copy(), "rw": z.copy(), "r0": z.copy(),
            "last": np.full(512, -10000, dtype=np.int32),
        }

    def _decay(self, st, dec, stats):
        st["c05"] *= 0.5
        st["c08"] *= 0.8
        st["c095"] *= 0.95
        st["pf"] *= 0.98
        st["rw"] *= 0.98
        st["r0"] *= 0.98
        if isinstance(stats, tuple):                    # prefill: (label, share[512])
            a = np.asarray(stats[1], dtype=np.float32)
            st["pf"] += a
            st["rw"] += a
        elif stats is not None:                         # decode: (3, 512)
            st["rw"] += np.asarray(stats[0], dtype=np.float32)
            np.maximum(st["r0"], np.asarray(stats[2], dtype=np.float32), out=st["r0"])

    def _rows(self, st, t, idx):
        last = st["last"][idx]
        age = np.minimum(t - last, 1024).astype(np.float32)
        c05 = st["c05"][idx]
        return np.column_stack((
            c05, st["c08"][idx], st["c095"][idx],
            np.log1p(st["freq"][idx]),
            np.log1p(1.0 + age),
            (last == t - 1).astype(np.float32),
            np.log1p(1.0 + c05),
            st["pf"][idx], st["rw"][idx], st["r0"][idx],
        )).astype(np.float32)

    # ---------- training ----------
    @staticmethod
    def _ridge(X, y, lam=1.0):
        n = len(y)
        my = float(np.mean(y)) if n else 0.0
        if n == 0:
            return None
        X = np.asarray(X, dtype=np.float64)
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-3] = 1.0
        Z = (X - mu) / sd
        yv = np.asarray(y, dtype=np.float64) - my
        A = Z.T @ Z + lam * np.eye(X.shape[1])
        w = np.linalg.solve(A, Z.T @ yv)
        return {"w": np.clip(w, -10.0, 10.0).astype(np.float64),
                "mu": mu, "sd": sd, "my": my, "n": n}

    def fit(self, train):
        allX, ally = [], []
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            n = len(cycles)
            if n < 8:
                continue
            # Future labels only: 1 if this expert reappears within HORIZON cycles.
            labels = [None] * n
            seen = {}
            for t in range(n - 1, -1, -1):
                d = {}
                for e in cycles[t][0]:
                    d[e] = 1.0 if (seen.get(e, n) - t) <= self.HORIZON else 0.0
                labels[t] = d
                for e in cycles[t][0]:
                    seen[e] = t
            st = self._new()
            xs, ys = [], []
            for t, (sel, dec, stats) in enumerate(cycles):
                self._decay(st, dec, stats)
                sa = np.asarray(sel, dtype=np.int32)
                st["c05"][sa] += 1.0
                st["c08"][sa] += 1.0
                st["c095"][sa] += 1.0
                st["freq"][sa] += 1.0
                xs.append(self._rows(st, t, sa))
                ys.extend(labels[t][e] for e in sel)
                st["last"][sa] = t
            X = np.concatenate(xs, axis=0)
            y = np.asarray(ys, dtype=np.float64)
            allX.append(X); ally.append(y)
            if len(y) >= 200:
                self.models[L] = self._ridge(X, y)
        if allX:
            self.pooled = self._ridge(np.concatenate(allX), np.concatenate(ally))

    def _model(self, L):
        return self.models.get(L) or self.pooled

    def _zp(self, model, rows):
        z = (np.asarray(rows, dtype=np.float64) - model["mu"]) / model["sd"]
        return z, model["my"] + z @ model["w"]

    # ---------- online state ----------
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        tl = self.tl
        st = self.st.setdefault(L, self._new())
        self._decay(st, dec, stats)
        sa = np.asarray(sel, dtype=np.int32)
        st["c05"][sa] += 1.0
        st["c08"][sa] += 1.0
        st["c095"][sa] += 1.0
        st["freq"][sa] += 1.0

        model = self._model(L)
        if model is None:
            st["last"][sa] = t
            return
        px = self.prevx.setdefault(L, np.zeros((512, self.NF), dtype=np.float32))
        pp = self.prevp.setdefault(L, np.full(512, np.nan, dtype=np.float32))
        pt = self.prevt.setdefault(L, np.full(512, -1, dtype=np.int32))
        w = model["w"]
        for e in sa:                       # reappearance: supervised by past gap only
            if pt[e] >= 0 and not np.isnan(pp[e]):
                obs = 1.0 if (t - pt[e]) <= self.HORIZON else 0.0
                w += self.LR * (obs - pp[e]) * px[e]
                np.clip(w, -10.0, 10.0, out=w)
        rows = self._rows(st, t, sa)
        z, p = self._zp(model, rows)
        px[sa] = z
        pp[sa] = p
        pt[sa] = t
        st["last"][sa] = t

    def _preds(self, L, t):
        cache = self.predcache.get(L)
        if cache is not None and cache[0] == t:
            return cache[1]
        st = self.st.get(L) or self._new()
        model = self._model(L)
        if model is None:
            p = np.zeros(512)
        else:
            _, p = self._zp(model, self._rows(st, t, np.arange(512)))
        self.predcache[L] = (t, p)
        return p

    # ---------- decisions ----------
    def arena_victims(self, L, t, cands, k):
        cc = self.c[L]
        p = self._preds(L, t)          # p = reuse probability; distance is inverse
        return sorted(cands, key=lambda e: (cc[e], float(p[e])))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        p = self._preds(L, t)
        return float(p[e]) >= self.THRESH

    def tier_victims(self, L, t, cands, k):
        p = self._preds(L, t)
        tl = self.tl
        return sorted(cands, key=lambda e: (float(p[e]), tl.get((L, e), -1)))[:k]
