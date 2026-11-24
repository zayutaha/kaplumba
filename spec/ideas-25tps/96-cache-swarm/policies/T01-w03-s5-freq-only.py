import numpy as np

# ---- base T05-w01-s5-fwd-norm tier-eviction constants (UNCHANGED) ----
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

# ---- two-stage admission parameters (T01-w03-s5) ----
PCT = 75        # static popularity gate: per-layer decode-frequency percentile (as s1-p75)
ALPHA = 0.3     # online reuse-gap EMA (as s3)
G = float("inf")        # online reuse-gap admission threshold (swept 16/32/64; inf = no gap gate)
MIN_USES = 2    # >= 1 observed gap needed for a layer-specific EMA (as s3)
GAP_GATE = False # False => frequency-only control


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
    """Fwd-norm tier-eviction base + conjunctive tier admission:
    admit an arena evictee only if (i) its per-layer training decode frequency
    clears the p75 threshold (global-frequency fallback) AND (ii) its online
    reuse-gap EMA is <= G (global-EMA fallback for never-repeated experts).
    Arena / tier-victim ordering logic is the untouched T05-w01-s5 base."""
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.W = {}
        self.CO = {}
        self.MG = {}
        self.cur = {}
        # new state: static popularity gate
        self.f = []
        self.global_freq = {}
        self.threshold = 0.0
        # new state: online reuse-gap gate (per layer and global fallback)
        self.last = {}
        self.ema = {}
        self.nuse = {}
        self.lastg = {}
        self.emag = {}
        self.nuseg = {}

    def fit(self, train):
        # ---- original T05-w01-s5 fit body, preserved verbatim ----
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
        # ---- appended: s1-p75 static frequency statistics (new state only;
        #      does not alter any weight / transition / eviction computation) ----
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
        # original base work, preserved verbatim
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        for e in sel:
            self.tl[(L, e)] = -t
        # added: online inter-arrival EMA at (L,e), with global per-e fallback
        for e in sel:
            key = (L, e)
            self.nuse[key] = self.nuse.get(key, 0) + 1
            prev = self.last.get(key)
            if prev is not None:
                gap = t - prev
                old = self.ema.get(key)
                self.ema[key] = gap if old is None else ALPHA * gap + (1.0 - ALPHA) * old
            self.last[key] = t

            self.nuseg[e] = self.nuseg.get(e, 0) + 1
            prevg = self.lastg.get(e)
            if prevg is not None:
                gap = t - prevg
                oldg = self.emag.get(e)
                self.emag[e] = gap if oldg is None else ALPHA * gap + (1.0 - ALPHA) * oldg
            self.lastg[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def _freq_ok(self, L, e):
        fv = self.f[L].get(e) if 0 <= L < len(self.f) else None
        if fv is None:
            fv = self.global_freq.get(e, 0.0)
        return fv >= self.threshold

    def _gap_ok(self, L, e):
        if not GAP_GATE:
            return True
        key = (L, e)
        g = self.ema.get(key)
        if g is None or self.nuse.get(key, 0) < MIN_USES:
            # layer-specific history missing -> global per-e EMA (as s3)
            g = self.emag.get(e)
            if g is None or self.nuseg.get(e, 0) < MIN_USES:
                return False   # never-repeated expert: no gap evidence -> drop
        return g <= G

    def tier_keep(self, L, t, e):
        return self._freq_ok(L, e) and self._gap_ok(L, e)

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
