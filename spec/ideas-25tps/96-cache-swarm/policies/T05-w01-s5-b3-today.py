import numpy as np

W_TRANS = 1.0   # forward successor demand
W_REV = 0.0
W_CO = 0.0
W_FREQ = 0.0
W_TODAY = 0.25
W_LRU = 0.3
W_PREV = 0.0    # bonus if candidate appeared in previous cycle
HORIZON = 1
DECAY = 1.0
NORM = 1        # 0 raw, 1 row-conditional P(e next|f now), 2 col-normalised, 3 PMI ratio
RANKMODE = 1    # 1 percentile-rank components, 0 raw component values
SMOOTH = 1.0


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


def scale(x):
    return ranks(x) if RANKMODE else np.asarray(x, dtype=np.float64)


class Policy:
    """Layer-wise successor model with row-conditional normalisation;
    tier eviction by predicted near-future demand + recency."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        self.prev = {}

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
                tr /= np.maximum(tr.sum(axis=1, keepdims=True), SMOOTH)
            elif NORM == 2:
                tr /= np.maximum(tr.sum(axis=0, keepdims=True), SMOOTH)
            elif NORM == 3:
                tr /= np.maximum(tr.sum(axis=1, keepdims=True), SMOOTH)
                tr /= np.maximum(tr.sum(axis=0, keepdims=True), SMOOTH) / max(1.0, len(cycles))
            self.W[L], self.CO[L], self.MG[L] = tr, co, mg

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.prev[L] = self.cur.get(L)
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        return True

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
                    score += W_TRANS * scale(W[x][:, a].sum(axis=0))
                if W_REV:
                    score += W_REV * scale(W[a][:, x].sum(axis=1))
        if W_CO:
            CO = self.CO.get(L)
            if CO is not None and x is not None and len(x):
                co = CO[a][:, x].sum(axis=1)
                if NORM:
                    co = co / np.maximum(self.MG[L][a], 1.0)
                score += W_CO * scale(co)
        if W_FREQ:
            MG = self.MG.get(L)
            if MG is not None:
                score += W_FREQ * scale(MG[a])
        if W_TODAY:
            c = self.c.get(L)
            if c is not None:
                score += W_TODAY * scale(np.array([c[e] for e in cands], dtype=np.float64))
        if W_LRU:
            score += W_LRU * scale(np.array([-self.tl.get((L, e), 0) for e in cands], dtype=np.float64))
        if W_PREV:
            p = self.prev.get(L)
            if p is not None and len(p):
                score += W_PREV * np.isin(a, p).astype(np.float64)
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
