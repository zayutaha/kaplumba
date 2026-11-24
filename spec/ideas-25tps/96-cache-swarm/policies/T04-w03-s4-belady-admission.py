"""T04-w03-s4 — Belady-OPTIMAL admission label learned from TRAINING cycles.

Base = T05-w01-s5-fwd-norm.py (forward successor tier eviction, W_TRANS=1).
UNCHANGED byte-for-byte: fit()'s W/CO/MG construction, arena_victims(),
tier_victims(), and the 3 original observe() lines.  ONLY the admission
decision changes (tier_keep), plus:
  - fit(): after W is built, a SECOND pass replays TRAINING cycles with
    Today's arena rule + a Belady combined cache (capacity C = S+T).
    Every arena evictee e at cycle t is labelled y=1 iff e survives in the
    Belady combined cache after cycle t.  A StandardScaler + LogisticRegression
    is fit on decision-time-observable features (recency, train frequency,
    last-use stats[0:3], forward demand sum_{f in sel} W[f,e], same-cycle
    co-selection sum).  Weights are folded to a single dot + sigmoid.
  - observe(): 4 appended bookkeeping lines record last-use cycle/stats so the
    same features exist online; arena/tier eviction behaviour is untouched.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ---- base constants (unchanged from T05-w01-s5-fwd-norm.py) ----
W_TRANS = 1.0   # forward successor demand: sum_{f in cur} W[f,e]
W_REV = 0.0     # reverse affinity: sum_{f in cur} W[e,f]
W_CO = 0.0      # same-cycle co-selection affinity with current set
W_FREQ = 0.0    # marginal training frequency of expert e
W_TODAY = 0.0   # Today's decayed recency count of e
W_LRU = 0.0     # last-use recency
HORIZON = 1
DECAY = 1.0
NORM = 1        # 1 = divide transition rows by source frequency (conditional P)

# ---- admission-head knobs ----
THRESH = 0.20        # admit iff P(Belady_keep) >= THRESH ; 0.0 = admit-all control
MAX_SAMPLES = 100000


def ranks(x):
    """percentile ranks of 1-D array in [0,1] (higher x -> higher rank)."""
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


def _feat(rec, freq, s0, s1, s2, fwd, co):
    """7 decision-time-observable features -> tuple."""
    return (np.log1p(max(0.0, float(rec))),
            np.log1p(max(0.0, float(freq))),
            np.log1p(max(0.0, float(s0))),
            np.log1p(10.0 * max(0.0, float(s1))),
            float(s2),
            max(0.0, float(fwd)),
            np.log1p(max(0.0, float(co))))


class Policy:
    """Base T05 forward eviction + supervised Belady admission gate."""
    def __init__(self, S, T):
        self.S_cap = S
        self.T_cap = T
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        # --- new bookkeeping for the admission head ---
        self.lastuse = {}   # (L,e) -> last-use cycle
        self.lstats = {}    # (L,e) -> last-use stats[:,e] (3,)
        self.hw = None      # folded logistic weights
        self.hb = 0.0
        self.train_n = 0

    # ---------------------------------------------------------------- fit
    def fit(self, train):
        # ===== BEGIN byte-for-byte W/CO/MG build from base =====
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
        # ===== END byte-for-byte W/CO/MG build from base =====

        # ===== NEW: Belady-optimal admission labelling on TRAINING cycles =====
        layers = sorted(k for k in train if isinstance(k, int))
        Xs, ys = [], []
        C = self.S_cap + self.T_cap
        for L in layers:
            cycles = list(train[L])
            n = len(cycles)
            if n < 2:
                continue
            W, CO, MG = self.W[L], self.CO[L], self.MG[L]
            # next-use index for each cycle (as in score2t.bound)
            nxt = [None] * n
            seen = {}
            for t in range(n - 1, -1, -1):
                nxt[t] = dict(seen)
                for e in cycles[t][0]:
                    seen[e] = t
            bc = set()                       # Belady combined cache, capacity S+T
            c = np.zeros(513)                # Today's decayed arena counter
            arena = set()                    # Today's arena (capacity S)
            last = np.full(512, -1, dtype=np.int64)
            lst = np.zeros((512, 3), dtype=np.float32)
            for t, (sel, dec, stats) in enumerate(cycles):
                s = set(sel)
                arena |= s
                c *= 0.5; c[sel] += 1        # observe() order: count updated BEFORE eviction
                ev = []
                if len(arena) > self.S_cap:
                    cands = sorted(arena - s)
                    k = min(len(arena) - self.S_cap, len(cands))
                    ev = sorted(cands, key=lambda e: c[e])[:k]
                    for e in ev:
                        arena.discard(e)
                bc |= s
                if len(bc) > C:
                    bc = set(sorted(bc, key=lambda e: (e not in s, nxt[t].get(e, 10**9)))[:C])
                if ev:
                    ar = np.asarray(sel, dtype=np.int32)
                    eva = np.asarray(ev, dtype=np.int32)
                    fwd_v = W[ar][:, eva].sum(axis=0)
                    co_v = CO[eva][:, ar].sum(axis=1)
                    for i, e in enumerate(ev):
                        rec = t - int(last[e]) if last[e] >= 0 else t + 1
                        Xs.append(_feat(rec, MG[e], lst[e, 0], lst[e, 1], lst[e, 2],
                                        fwd_v[i], co_v[i]))
                        ys.append(1 if e in bc else 0)
                for e in sel:
                    last[e] = t
                    if dec and isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[1] == 512:
                        lst[e] = stats[:, e]
        self.train_n = len(ys)
        if ys:
            X = np.asarray(Xs, dtype=np.float64)
            y = np.asarray(ys, dtype=np.int32)
            if len(y) > MAX_SAMPLES:
                idx = np.linspace(0, len(y) - 1, MAX_SAMPLES).astype(int)
                X, y = X[idx], y[idx]
            sc = StandardScaler().fit(X)
            lr = LogisticRegression(max_iter=200, C=1.0, solver="lbfgs").fit(sc.transform(X), y)
            w = lr.coef_[0]
            # fold scaling into weights for fast online inference
            self.hw = w / sc.scale_
            self.hb = float(lr.intercept_[0] - np.dot(w, sc.mean_ / sc.scale_))

    # ---------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t
            # --- appended bookkeeping (no effect on arena/tier decisions) ---
            self.lastuse[(L, e)] = t
            if dec and isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[1] == 512:
                self.lstats[(L, e)] = stats[:, e].copy()

    # ----------------------------------------------------- arena_victims
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    # --------------------------------------------------------- tier_keep
    def tier_keep(self, L, t, e):
        if self.hw is None or THRESH <= 0.0:
            return True
        W = self.W.get(L)
        CO = self.CO.get(L)
        MG = self.MG.get(L)
        x = self.cur.get(L)
        rec = t - int(self.lastuse.get((L, e), 0))
        lm = self.lstats.get((L, e))
        if lm is None:
            s0 = s1 = s2 = 0.0
        else:
            s0, s1, s2 = float(lm[0]), float(lm[1]), float(lm[2])
        fwd = 0.0
        co = 0.0
        if W is not None and x is not None and len(x):
            fwd = float(W[x][:, e].sum())
        if CO is not None and x is not None and len(x):
            co = float(CO[e, x].sum())
        f = np.asarray([_feat(rec, MG[e] if MG is not None else 0.0,
                             s0, s1, s2, fwd, co)], dtype=np.float64)
        z = float(np.dot(f, self.hw) + self.hb)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return bool(p >= THRESH)

    # ------------------------------------------------------- tier_victims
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
