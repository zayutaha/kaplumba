import numpy as np

# (1) kNN set-successor model, byte-identical to T05-w01-s5-knn-k24jac.py
K = 24
POW = 2
SIM = 1        # 0 overlap/|cur|, 1 Jaccard
# (2) recency-weighted per-layer co-occurrence fit, as T02-w02-s2 (DECAY=0.99)
DECAY = 0.99
# rank-blend weight in tier_victims; 0 reproduces the kNN base exactly
LAMBDA = 0.25


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[o] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Rank-blend kNN successor rank with time-weighted co-occurrence affinity.
    observe/arena_victims/tier_keep are byte-identical to the kNN base
    (Today decayed-count arena, admit all). Only fit() learns an extra co matrix
    and tier_victims() adds LAMBDA * ranks(co affinity)."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.S = {}
        self.N = {}
        self.SS = {}
        self.W = {}
        self.co = None

    def fit(self, train):
        # ---- kNN successor structures (unchanged) ----
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            A, B, tr = [], [], np.zeros((512, 512), dtype=np.float32)
            for i in range(len(cycles) - 1):
                s, _, _ = cycles[i]
                nxt, _, _ = cycles[i + 1]
                a = np.zeros(512, dtype=np.float32); a[s] = 1.0
                b = np.zeros(512, dtype=np.float32); b[nxt] = 1.0
                A.append(a); B.append(b)
                tr[np.ix_(s, nxt)] += 1.0
            self.S[L] = np.asarray(A, dtype=np.float32)
            self.N[L] = np.asarray(B, dtype=np.float32)
            self.SS[L] = self.S[L].sum(axis=1)
            tr /= np.maximum(tr.sum(axis=1, keepdims=True), 1.0)
            self.W[L] = tr
        # ---- recency-weighted co-occurrence fit (T02-w02-s2) ----
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            co = self.co[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)   # newest cycle -> 1.0
                co[np.ix_(a, a)] += np.float32(w)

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
        # kNN successor rank (base)
        if x is not None and len(x) and L in self.S:
            S, N, ss = self.S[L], self.N[L], self.SS[L]
            y = np.zeros(512, dtype=np.float32); y[x] = 1.0
            ov = S @ y
            if SIM == 0:
                sim = ov / max(1.0, len(x))
            else:
                sim = ov / np.maximum(ss + len(x) - ov, 1.0)
            top = np.argsort(-sim)[:min(K, len(sim))]
            d = (sim[top] ** POW) @ N[top][:, a]
            score += ranks(d)
        # time-weighted co-occurrence affinity rank
        if LAMBDA and x is not None and len(x) and self.co is not None and L < len(self.co):
            aff = self.co[L][a][:, x].sum(axis=1)
            score += LAMBDA * ranks(aff)
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
