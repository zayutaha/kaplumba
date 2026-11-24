import numpy as np

K = 24            # number of most-similar historical cycles used
POW = 2           # sharpening exponent on set similarity
SIM = 1           # 1 = Jaccard(|A∩B|/|A∪B|), 0 = overlap/|cur|
W_KNN = 1.0
W_TRANS = 0.0     # optional additive per-expert successor model
W_LRU = 0.0       # optional recency term


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[o] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Set-level sequence model for tier eviction.

    fit(): store, per layer, the binary selected-sets of consecutive training
    cycles and the successor set that followed each one.
    observe(): keep the current cycle's selected set.
    tier_victims(): find the K historical sets most similar (Jaccard) to the
    current set; a tier-resident expert's predicted near-future demand is the
    similarity-weighted count of how often it appeared in the cycle following
    each of those neighbours. Evict the lowest-demand experts. Arena is Today
    (with tier_keep always True the arena choice cannot change cache contents).
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.S = {}
        self.N = {}
        self.SS = {}
        self.W = {}

    def fit(self, train):
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            A, B, tr = [], [], np.zeros((512, 512), dtype=np.float32)
            for i in range(len(cycles) - 1):
                s, _, _ = cycles[i]
                nxt, _, _ = cycles[i + 1]
                a = np.zeros(512, dtype=np.int16); a[s] = 1
                b = np.zeros(512, dtype=np.float32); b[nxt] = 1.0
                A.append(a); B.append(b)
                tr[np.ix_(s, nxt)] += 1.0
            S = np.asarray(A, dtype=np.int16)
            N = np.asarray(B, dtype=np.float32)
            self.S[L] = S
            self.N[L] = N
            self.SS[L] = S.sum(axis=1).astype(np.float32)
            tr /= np.maximum(tr.sum(axis=1, keepdims=True), 1.0)
            self.W[L] = tr

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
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
        n = len(cands)
        a = np.asarray(cands, dtype=np.int32)
        x = self.cur.get(L)
        score = np.zeros(n, dtype=np.float64)
        if W_KNN and x is not None and len(x) and L in self.S:
            S, N, ss = self.S[L], self.N[L], self.SS[L]
            y = np.zeros(512, dtype=np.int16); y[x] = 1
            ov = S @ y                              # integer overlap, no FP flags
            if SIM:
                sim = ov / np.maximum(ss + len(x) - ov, 1)
            else:
                sim = ov / max(1, len(x))
            top = np.argsort(-sim)[:min(K, len(sim))]
            d = (np.asarray(sim[top], dtype=np.float64) ** POW) @ N[top][:, a]
            score += W_KNN * ranks(d)
        if W_TRANS and L in self.W and x is not None and len(x):
            score += W_TRANS * ranks(self.W[L][x][:, a].sum(axis=0))
        if W_LRU:
            score += W_LRU * ranks(np.array([-self.tl.get((L, e), 0) for e in cands], dtype=np.float64))
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
