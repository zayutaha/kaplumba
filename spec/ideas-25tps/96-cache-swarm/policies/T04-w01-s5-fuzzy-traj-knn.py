import numpy as np
import math

# ---- tunable constants (one experiment, iterated with --quick) ----
K_NEIGH = 12        # number of nearest training cycles combined
SIM_POW = 3.0       # sharpening exponent on cosine similarity
TAU_T = 12.0        # temporal prior width in cycles (0 -> disabled)
HORIZON = 16        # how many future training cycles enter the Belady forecast
GAMMA = 0.82        # discount on future cycles (Belady: sooner use = higher)
ALPHA = 0.65        # weight of retrieved-Belady forecast vs recency fallback
PROJ_DIM = 64       # random-projection dimension of the cycle fingerprint
SEED = 1234


class Policy:
    """Fuzzy nearest-training-cycle trajectory retrieval (Belady imitation).

    fit(): for every training cycle at every layer store
      * a compact fingerprint (random projection of the normalized selected-expert
        indicator, so similar sel-sets map near each other), and
      * a discounted FUTURE-use vector F[i,e] = sum_{d=1..H} gamma^(d-1) 1[e in sel_{i+d}],
        i.e. the Belady "use him soon" signal read off the TRAINING trajectory.

    At each test cycle the current fingerprint retrieves the K nearest training
    cycles of the SAME layer (numpy cosine similarity + mild temporal prior).
    Their F vectors are combined into a per-expert forecast; that forecast is
    blended with a decayed-count recency fallback.  Arena victims, tier keep
    priority and tier victims all use the blended score.  No test-cycle future
    information is ever used; exact replay is not required (fuzzy matching).
    """

    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}          # layer -> decayed-count vector (recency fallback)
        self.tl = {}         # (layer, expert) -> last tier-touch cycle (LRU tie-break)
        self.prio = {}       # (layer, expert) -> forecast priority stamped by tier_keep
        self.cur = {}        # layer -> blended priority vector for the current cycle
        self.fp = None       # per-layer fingerprint matrix  (n, PROJ_DIM), unit rows
        self.fut = None      # per-layer forecast matrix     (n, 512), float32
        self.proj = None     # (512, PROJ_DIM) fixed random projection
        self.nlayer = 0

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        self.nlayer = max(layers) + 1
        rs = np.random.RandomState(SEED)
        self.proj = rs.randn(512, PROJ_DIM).astype(np.float32) / math.sqrt(PROJ_DIM)
        self.fp = [None] * self.nlayer
        self.fut = [None] * self.nlayer
        for L in layers:
            cyc = list(train[L])
            n = len(cyc)
            X = np.zeros((n, 512), dtype=np.float32)
            for i, (sel, dec, stats) in enumerate(cyc):
                a = np.asarray(sel, dtype=np.int32)
                if a.size:
                    X[i, a] = 1.0
            # unit-norm fingerprints -> dot product == cosine similarity
            with np.errstate(all="ignore"):   # numpy 2.0 emits spurious matmul warnings
                Fp = X @ self.proj
            nrm = np.sqrt((Fp * Fp).sum(axis=1, keepdims=True))
            self.fp[L] = Fp / np.maximum(nrm, 1e-8)
            # Belady-style discounted future-use signal: each source cycle i
            # gets its own window of the NEXT HORIZON training cycles.
            F = np.zeros((n, 512), dtype=np.float32)
            for i in range(n):
                w = 1.0
                for d in range(1, HORIZON + 1):
                    j = i + d
                    if j >= n:
                        break
                    a = np.asarray(cyc[j][0], dtype=np.int32)
                    if a.size:
                        F[i, a] += w
                    w *= GAMMA
            self.fut[L] = F

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513, dtype=np.float64)
            self.c[L] = c
        c *= 0.5
        c[sel] += 1.0

        a = np.asarray(sel, dtype=np.int32)
        x = np.zeros(512, dtype=np.float32)
        if a.size:
            x[a] = 1.0
        with np.errstate(all="ignore"):
            fp = x @ self.proj
        fp /= max(float(np.sqrt((fp * fp).sum())), 1e-8)

        if self.fp is not None and L < self.nlayer and self.fp[L] is not None:
            with np.errstate(all="ignore"):
                sims = self.fp[L] @ fp                   # (n,) cosine similarities
            if TAU_T > 0:
                idx = np.arange(len(sims), dtype=np.float32)
                sims = sims * np.exp(-np.abs(idx - float(t)) / TAU_T)
            k = min(K_NEIGH, len(sims))
            top = np.argpartition(sims, -k)[-k:]
            w = np.maximum(sims[top], 1e-6) ** SIM_POW
            sw = float(w.sum())
            if sw <= 0:
                w = np.ones(k, dtype=np.float64) / k
            else:
                w = w / sw
            with np.errstate(all="ignore"):
                score = w @ self.fut[L][top]             # (512,)
            smax = float(score.max())
            if smax > 1e-8:
                score = score / smax
            cvec = c[:512]
            cmax = float(cvec.max())
            rec = cvec / cmax if cmax > 1e-8 else cvec
            self.cur[L] = ALPHA * score + (1.0 - ALPHA) * rec
        else:
            cvec = c[:512]
            cmax = float(cvec.max())
            self.cur[L] = cvec / cmax if cmax > 1e-8 else cvec.copy()

    # -------------------------------------------------------- arena_victims
    def arena_victims(self, L, t, cands, k):
        p = self.cur.get(L)
        c = self.c.get(L)
        if p is None or c is None or k <= 0:
            return list(cands[:k])
        return sorted(cands, key=lambda e: (float(p[e]), float(c[e]), e))[:k]

    # ------------------------------------------------------------- tier_keep
    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        p = self.cur.get(L)
        self.prio[(L, e)] = float(p[e]) if p is not None else 0.0
        return True

    # ---------------------------------------------------------- tier_victims
    def tier_victims(self, L, t, cands, k):
        p = self.cur.get(L)
        if p is None or k <= 0:
            return sorted(cands, key=lambda e: (self.tl.get((L, e), -1), e))[:k]
        return sorted(cands, key=lambda e: (float(p[e]), self.tl.get((L, e), -1), e))[:k]
