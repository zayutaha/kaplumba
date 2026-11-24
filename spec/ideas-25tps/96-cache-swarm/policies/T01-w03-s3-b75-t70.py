import numpy as np

# Hybrid tier ADMISSION: blend of static training frequency and online decayed count.
# Only tier_keep() differs from T05-w01-s5-fwd-norm.py; fit/observe/arena_victims/
# tier_victims are byte-identical.
#   score = ALPHA * rank(MG[L][e]) + (1-ALPHA) * rank(c[L][e])
# ranks are percentile ranks in [0,1] among all 512 experts at layer L.
# admit iff score >= THRESH.  ALPHA=1 -> freq-only, ALPHA=0 -> today-only.
ALPHA = 0.75
THRESH = 0.70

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
    """Per-layer successor/co-occurrence model; tier eviction by blended
    predicted near-future demand. Arena = Today (irrelevant when tier_keep=True)."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        # caches local to tier_keep (fit stays byte-identical)
        self._fr = {}     # layer -> static freq percentile rank vector (cached once)
        self._cr = {}     # layer -> (t, online-count percentile rank vector)

    def fit(self, train):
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

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        # ---- (a) static per-layer training frequency percentile rank ----
        fr = self._fr.get(L)
        if fr is None:
            MG = self.MG.get(L)
            if MG is None:
                MG = np.zeros(512, dtype=np.float64)
                for L2, mg in self.MG.items():
                    MG += mg[:512]
            fr = ranks(np.asarray(MG[:512], dtype=np.float64))
            self._fr[L] = fr
        f_rank = fr[e] if 0 <= e < 512 else 0.0
        # ---- (b) online decayed-count percentile rank (c constant within a cycle) ----
        c = self.c.get(L)
        if c is None:
            c_rank = 0.5
        else:
            cr = self._cr.get(L)
            if cr is None or cr[0] != t:
                cr = (t, ranks(np.asarray(c[:512], dtype=np.float64)))
                self._cr[L] = cr
            c_rank = cr[1][e] if 0 <= e < 512 else 0.0
        score = ALPHA * f_rank + (1.0 - ALPHA) * c_rank
        if score >= THRESH:
            return True
        return False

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
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
