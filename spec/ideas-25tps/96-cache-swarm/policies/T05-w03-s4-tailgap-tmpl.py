"""T05-w03-s4: narrow long-horizon reuse-gap tail overlay on the kNN tier signal.

Base = byte-copy of policies/T05-w01-s5-knn-k24jac.py (K=24 Jaccard successor
rank blend; arena/tier_keep = Today).  Added:
  * fit(): per-(L,e) inter-use gap list from TRAINING cycles; a robust gap
    g_e = median of gaps in [5,50] is kept only for experts with >=3 such
    samples (the long-horizon reuse tail).
  * tier_victims(): the exact kNN score is kept for every candidate; only
    candidates whose learned g_e >= G get SIGN*PEN added (PEN in rank units).
    All other relative ordering is untouched.  PEN=0 or G=inf reproduces the
    base scoring exactly.

SIGN = -1 demotes the long-gap tail (pushes it toward eviction, since lower
score = evicted first in the base).  SIGN = +1 is the literal `score += PEN`
spelling; both are swept as a diagnostic.
"""
import numpy as np

K = 24
POW = 2
SIM = 1        # 0 overlap/|cur|, 1 Jaccard
W_KNN = 1.0
W_TRANS = 0.0
W_LRU = 0.0

G = 5.0        # tail threshold on learned median gap
PEN = 0.25     # rank-unit perturbation to tail candidates
SIGN = -1      # -1 = demote (toward eviction), +1 = protect
GAP_LO = 5
GAP_HI = 50
MIN_SAMPLES = 3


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
    used in the following cycle, plus a narrow long-gap tail overlay."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.S = {}
        self.N = {}
        self.SS = {}
        self.W = {}
        self.gap = {}          # NEW: (L,e) -> median gap in [5,50] (>=3 samples)

    def fit(self, train):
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
            # NEW: robust long-horizon inter-use gap per expert (training cycles only)
            last = {}
            glist = {}
            for t, (sel, _, _) in enumerate(cycles):
                for e in sel:
                    prev = last.get(e)
                    if prev is not None:
                        g = t - prev
                        if GAP_LO <= g <= GAP_HI:
                            glist.setdefault(e, []).append(g)
                    last[e] = t
            for e, gl in glist.items():
                if len(gl) >= MIN_SAMPLES:
                    self.gap[(L, e)] = float(np.median(gl))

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
        # NEW: narrow long-gap tail perturbation; all other ordering untouched
        if PEN and SIGN:
            gap = self.gap
            for i, e in enumerate(cands):
                ge = gap.get((L, e))
                if ge is not None and ge >= G:
                    score[i] += SIGN * PEN
        order = sorted(range(n), key=lambda i: (float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
