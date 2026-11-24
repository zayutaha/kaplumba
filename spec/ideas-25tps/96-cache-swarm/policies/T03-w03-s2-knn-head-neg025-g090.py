"""T03-w03-s2 — kNN successor tier signal (T05-w01-s5) + learned next-use head.

fit()/tier_victims() are copied byte-for-byte from T05-w01-s5-knn-k16.py.
The added head is a pooled LogisticRegression over 5 features:
  (a) kNN predicted next-cycle probability d(e), (b) raw co-affinity to sel,
  (c) Today decayed count c05, (d) log1p(age since last use), (e) freq/t.
Label: expert reappears within H=8 cycles (training cycles only).

Online P drives the OTHER two decisions:
  arena_victims : evict lowest (c05 - ALPHA * P)
  tier_keep     : per-cycle top GATE_FRAC fraction of evictees by P (inert if GATE_MODE=0)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --- base kNN policy (T05-w01-s5) constants, unchanged ---
K = 16
POW = 2
SIM = 0
W_KNN = 1.0
W_TRANS = 0.0
W_LRU = 0.0

# --- learned head knobs (module level for tuning) ---
H = 8
CAP = 64.0
ALPHA = -0.25
GATE_MODE = 1          # 0 = inert (admit all), 1 = top-GATE_FRAC by P among this cycle's evictees
GATE_FRAC = 0.9
_MODEL_CACHE = {}


def ranks(x):
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[o] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


def _features(sel, c, last, total, co, S, N, SS, t):
    """[512,5] features for current cycle, state BEFORE this cycle's update."""
    y = np.zeros(512, dtype=np.float32)
    y[sel] = 1.0
    ov = S @ y
    sim = ov / max(1.0, len(sel))
    top = np.argsort(-sim)[:min(K, len(sim))]
    d = (sim[top] ** POW) @ N[top]                 # (a)
    F = np.empty((512, 5), dtype=np.float64)
    F[:, 0] = d
    F[:, 1] = co[sel].sum(axis=0)                  # (b)
    F[:, 2] = c[:512]                              # (c)
    F[:, 3] = np.log1p(np.maximum(0.0, t - last))  # (d)
    F[:, 4] = total / (t + 1.0)                    # (e)
    return F


class Policy:
    """Set-level successor model: similar historical selected-sets -> experts
    used in the following cycle."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.S = {}
        self.N = {}
        self.SS = {}
        self.W = {}
        self.co = {}
        self.last = {}
        self.total = {}
        self.P = {}
        self.admit = {}
        self.learned = None

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        sig = tuple((L, len(train[L]), tuple(train[L][0][0][:6]),
                     tuple(train[L][-1][0][:6])) for L in layers)
        mdl = _MODEL_CACHE.get(sig)
        if mdl is None:
            Xs, ys = [], []
            for L in layers:
                cycles = list(train[L]); n = len(cycles)
                if n < 2:
                    continue
                A, B, tr = [], [], np.zeros((512, 512), dtype=np.float32)
                for i in range(n - 1):
                    s, _, _ = cycles[i]
                    nxt, _, _ = cycles[i + 1]
                    a = np.zeros(512, dtype=np.float32); a[s] = 1.0
                    b = np.zeros(512, dtype=np.float32); b[nxt] = 1.0
                    A.append(a); B.append(b)
                    tr[np.ix_(s, nxt)] += 1.0
                Sx = np.asarray(A, dtype=np.float32)
                Nx = np.asarray(B, dtype=np.float32)
                SSx = Sx.sum(axis=1)
                co = np.zeros((512, 512), dtype=np.float32)
                nxt = np.full((n, 512), CAP, dtype=np.float64)
                seen = np.full(512, n + CAP, dtype=np.float64)
                for i in range(n - 1, -1, -1):
                    nxt[i] = np.minimum(seen - i, CAP)
                    for e in cycles[i][0]:
                        seen[e] = i
                for i in range(n - 1):
                    co[np.ix_(cycles[i][0], cycles[i + 1][0])] += 1.0
                c = np.zeros(513); last = np.full(512, -1.0); total = np.zeros(512)
                for i, (sel, dec, stats) in enumerate(cycles):
                    if dec:
                        F = _features(sel, c, last, total, co, Sx, Nx, SSx, i)
                        recent = np.zeros(512, dtype=bool)
                        for j in range(max(0, i - 10), i):
                            recent[cycles[j][0]] = True
                        recent[sel] = False
                        cand = np.flatnonzero(recent)
                        if len(cand) > 80:
                            cand = cand[np.argsort(-c[cand])[:80]]
                        if len(cand):
                            Xs.append(F[cand])
                            ys.append((nxt[i][cand] <= H).astype(int))
                    c *= 0.5; c[sel] += 1.0
                    last[sel] = i
                    total[sel] += 1.0
            if not Xs:
                _MODEL_CACHE[sig] = (None, 0.0)
                mdl = (None, 0.0)
            else:
                Xtr = np.vstack(Xs); ytr = np.concatenate(ys)
                sc = StandardScaler().fit(Xtr)
                lr = LogisticRegression(max_iter=200, C=1.0).fit(sc.transform(Xtr), ytr)
                w = lr.coef_[0]
                W = w / sc.scale_
                b = float(lr.intercept_[0] - np.dot(w, sc.mean_ / sc.scale_))
                mdl = (W, b)
                _MODEL_CACHE[sig] = mdl
        self.learned = mdl
        # --- exact copy of base fit() below ---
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
        # training-derived co matrix for online feature (b)
        for L in layers:
            cycles = list(train[L]); co = np.zeros((512, 512), dtype=np.float32)
            for i in range(len(cycles) - 1):
                co[np.ix_(cycles[i][0], cycles[i + 1][0])] += 1.0
            self.co[L] = co

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        last = self.last.setdefault(L, np.full(512, -1.0))
        total = self.total.setdefault(L, np.zeros(512))
        W, b = self.learned if self.learned is not None else (None, 0.0)
        if W is not None and L in self.S and L in self.co:
            F = _features(sel, c, last, total, self.co[L], self.S[L], self.N[L], self.SS[L], t)
            with np.errstate(all="ignore"):
                z = F @ W + b
            z = np.nan_to_num(z, nan=-30.0, posinf=30.0, neginf=-30.0)
            self.P[L] = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        else:
            self.P[L] = np.full(512, 0.5)
        # base observe update (byte-equivalent, after feature extraction)
        c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t
            last[e] = t
            total[e] += 1.0

    # --------------------------------------------------------- arena_victims
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        P = self.P.get(L)
        if ALPHA and P is not None:
            key = lambda e: float(c[e] - ALPHA * P[e])
        else:
            key = lambda e: float(c[e])
        v = sorted(cands, key=key)[:k]
        if GATE_MODE:
            x = max(1, int(round(GATE_FRAC * k)))
            self.admit[(L, t)] = set(sorted(v, key=lambda e: -float(P[e]))[:x]) if P is not None else set(v)
        else:
            self.admit[(L, t)] = set(v)
        return v

    # ------------------------------------------------------------- tier_keep
    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = -t
        return e in self.admit.get((L, t), ())

    # ----------------------------------------------------------- tier_victims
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
