import numpy as np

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

# tier ADMISSION gate: percentile over positive per-layer training decode frequencies
PCT = 85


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
    """Forward-transition tier eviction (T05-w01-s5-fwd-norm) + static per-layer
    training-popularity admission gate for the OS-cache tier."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        self.f = []
        self.global_freq = {}
        self.threshold = 0.0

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

        # --- appended: training decode frequency for the admission gate (from T01-w01-s1-p75) ---
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.f = [dict() for _ in range(nl)]
        global_counts = np.zeros(512, dtype=np.float64)
        total_decode_cycles = 0
        positive = []
        for L, cycles in train.items():
            dec_sel = [sel for (sel, dec, stats) in cycles if dec]
            n = len(dec_sel)
            if n == 0:
                continue
            total_decode_cycles += n
            counts = np.zeros(512, dtype=np.float64)
            for sel in dec_sel:
                a = np.asarray(sel, dtype=np.int32)
                a = a[(a >= 0) & (a < 512)]
                if len(a):
                    counts[a] += 1.0
            for e in np.nonzero(counts)[0]:
                fv = float(counts[e]) / n
                self.f[L][int(e)] = fv
                positive.append(fv)
            global_counts += counts
        if total_decode_cycles:
            for e in np.nonzero(global_counts)[0]:
                self.global_freq[int(e)] = float(global_counts[e]) / total_decode_cycles
        self.threshold = float(np.percentile(np.asarray(positive, dtype=np.float64), PCT)) if positive else 0.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
        if fv is None:
            fv = self.global_freq.get(e, 0.0)
        if fv >= self.threshold:
            self.tl[(L, e)] = -t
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
