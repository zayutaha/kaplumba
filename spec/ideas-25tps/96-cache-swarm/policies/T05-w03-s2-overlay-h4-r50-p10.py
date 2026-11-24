"""T05-w03-s2: narrow periodicity 'due' protection OVERLAY on the kNN tier signal.

Base = T05-w01-s5-knn-k16.py (74.43 quick). fit()/observe()/arena_victims()/
tier_keep()/tier_victims() are the base policy plus ONLY:
  * fit(): an exact-period detector from T05-w01-s2 (gaps in [2,50], >=4 gaps,
    >=4 uses, dominant-gap regularity >= 0.15) -> self.per[(L,e)] = (p, reg)
  * observe(): a per-(L,e) last-use phase anchor self.last[(L,e)] = t
  * tier_victims(): one extra leading sort key not_due (0 = 'due' periodic
    expert with 0 <= last + p - t <= H, else 1), demoting due experts to the
    END of the kNN victim order so they survive until their predicted reuse.

arena_victims() and tier_keep() are byte-identical to the base. PROTECT=False
is the inert control (H < 0 equivalently): it must reproduce 74.43 quick.
"""
import numpy as np
import collections

# base kNN constants (unchanged)
K = 16
POW = 2
SIM = 0
W_KNN = 1.0
W_TRANS = 0.0
W_LRU = 0.0

# overlay knobs
PROTECT = True
H = 4
MIN_GAPS = 4
MIN_USES = 4
FRAC = 0.15
MIN_REG = 0.50
MIN_PER = 10


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[o] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Set-level successor model + narrow periodicity 'due' overlay."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.S = {}
        self.N = {}
        self.SS = {}
        self.W = {}
        self.last = {}       # overlay: (L, e) -> last use cycle (phase anchor)
        self.per = {}        # overlay: (L, e) -> (exact period, regularity)

    def fit(self, train):
        # ---- base fit(), byte-identical ----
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
        # ---- overlay: exact-period detector (T05-w01-s2) ----
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            uses = collections.defaultdict(list)
            for t, (sel, dec, stats) in enumerate(cycles):
                for e in sel:
                    uses[e].append(t)
            for e, ts in uses.items():
                gaps = [b - a for a, b in zip(ts, ts[1:]) if 2 <= b - a <= 50]
                if len(gaps) < MIN_GAPS:
                    continue
                cnt = collections.Counter(gaps)
                p, n = cnt.most_common(1)[0]
                reg = n / len(gaps)
                if n >= MIN_USES - 1 and reg >= FRAC and reg >= MIN_REG and p >= MIN_PER:
                    self.per[(L, e)] = (p, reg)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t
            self.last[(L, e)] = t   # overlay: phase anchor

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        return True

    def _notdue(self, L, e, t):
        if not PROTECT:
            return 1
        pe = self.per.get((L, e))
        if pe is None:
            return 1
        last = self.last.get((L, e))
        if last is None:
            return 1
        dt = last + pe[0] - t
        return 0 if 0 <= dt <= H else 1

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
        nd = [self._notdue(L, e, t) for e in cands]
        order = sorted(range(n), key=lambda i: (nd[i], float(score[i]), -self.tl.get((L, cands[i]), 0)))
        return [cands[i] for i in order[:k]]
