import numpy as np

K = 32
POW = 2
SIM = 1        # 0 overlap/|cur|, 1 Jaccard
H = 20        # successor target = UNION of the next H training cycles
W_KNN = 1.0
W_TRANS = 0.0
W_LRU = 0.0


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[o] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Set-level successor model: similar historical selected-sets -> experts
    used in any of the following H cycles (H=1 = strict next cycle)."""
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
            n = len(cycles)
            for i in range(n - 1):
                s, _, _ = cycles[i]
                nxt, _, _ = cycles[i + 1]
                a = np.zeros(512, dtype=np.float32); a[s] = 1.0
                b = np.zeros(512, dtype=np.float32)
                for j in range(i + 1, min(n, i + 1 + H)):
                    b[cycles[j][0]] = 1.0
                A.append(a); B.append(b)
                tr[np.ix_(s, nxt)] += 1.0
            self.S[L] = np.asarray(A, dtype=np.float32)
            self.N[L] = np.asarray(B, dtype=np.float32)
            self.SS[L] = self.S[L].sum(axis=1)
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
            y = np.zeros(512, dtype=np.float32); y[x] = 1.0
            ov = S @ y
            if SIM == 0:
                sim = ov / max(1.0, len(x))
            else:
                sim = ov / np.maximum(ss + len(x) - ov, 1.0)
            top = np.argsort(-sim)[:min(K, len(sim))]
            d = (sim[top] ** POW) @ N[top][:, a]
            score += W_KNN * ranks(d)
        if W_TRANS and L in self.W and x is not None and len(x):
            score += W_TRANS * ranks(self.W[L][x][:, a].sum(axis=0))
        if W_LRU:
            score += W_LRU * ranks(np.array([-self.tl.get((L, e), 0) for e in cands], dtype=np.float64))
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
