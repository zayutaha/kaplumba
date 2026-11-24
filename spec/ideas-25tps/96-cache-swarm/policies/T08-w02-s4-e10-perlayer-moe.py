import numpy as np

# Per-layer regret/quality-based mixture of tier-eviction experts.
# Experts: CO  = conditional co-selection with the currently active experts,
#          FWD = forward successor mass from the currently active experts,
#          MG  = marginal training frequency of the candidate.
# Per-layer weights: w_j(L) ~ exp(ETA * z_j(L)), where z_j(L) is the across-layer
# z-score of a training-time predictive-quality statistic q_j(L) (how well
# signal j predicts the next cycle's experts from the current cycle's experts).
ETA = 10.0


def _ranks(x):
    """Percentile ranks of a 1-D array in [0, 1] (higher value -> higher rank)."""
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Mixture-of-experts tier eviction with weights learned per layer at fit.

    Arena eviction and tier admission are EXACTLY Today (decayed count 0.5;
    tier_keep records touch time and keeps all evictees).  Only tier victim
    ordering uses the learned per-layer mixture.
    """

    def __init__(self, S, T):
        self.c = {}                 # Today's arena decayed count
        self.tl = {}                # Today's tier touch time (LRU tie-break)
        self.cur = {}               # layer -> current selected experts
        self.con = {}               # layer -> CO / (row marginal + 1)
        self.wn = {}                # layer -> W / (row marginal + 1)
        self.mgn = {}               # layer -> MG / total
        self.w = {}                 # layer -> float[3] mixture weights
        self.q = {}                 # layer -> float[3] raw quality statistic

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        wd = np.zeros((nl, 512, 512), dtype=np.float32)
        mg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            cm, wm = co[L], wd[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                cm[np.ix_(a, a)] += 1.0
                mg[L][a] += 1.0
            for i in range(len(cycles) - 1):
                a = np.asarray(cycles[i][0], dtype=np.int32)
                b = np.asarray(cycles[i + 1][0], dtype=np.int32)
                wm[np.ix_(a, b)] += 1.0

        cmarg = co.sum(axis=1)              # co-selection marginal per expert
        wmarg = wd.sum(axis=1)              # forward-transition row marginal
        mgtot = mg.sum(axis=1)
        for L in layers:
            self.con[L] = co[L] / (cmarg[L][:, None] + 1.0)
            self.wn[L] = wd[L] / (wmarg[L][:, None] + 1.0)
            self.mgn[L] = mg[L] / (mgtot[L] + 1.0)

        # Training-time predictive quality of each expert on consecutive pairs.
        q = np.zeros((nl, 3), dtype=np.float64)
        for L in layers:
            cL, fL, mL = self.con[L], self.wn[L], self.mgn[L]
            acc = np.zeros(3, dtype=np.float64)
            npairs = 0
            cycles = train[L]
            for i in range(len(cycles) - 1):
                a = np.asarray(cycles[i][0], dtype=np.int32)
                b = np.asarray(cycles[i + 1][0], dtype=np.int32)
                if not len(b):
                    continue
                if len(a):
                    acc[0] += float(cL[np.ix_(a, b)].mean())
                    acc[1] += float(fL[np.ix_(a, b)].mean())
                acc[2] += float(mL[b].mean())
                npairs += 1
            q[L] = acc / max(1, npairs)

        # Standardize each signal's quality across layers, then softmax by ETA.
        qq = q[layers]
        mu = qq.mean(axis=0)
        sd = qq.std(axis=0)
        z = (qq - mu) / (sd + 1e-12)
        for row, L in enumerate(layers):
            self.q[L] = q[L]
            e = ETA * z[row]
            e -= e.max()
            p = np.exp(e)
            self.w[L] = p / p.sum()

        # Diagnostics (DERIVED): are the learned weights actually specialized?
        W = np.array([self.w[L] for L in layers])
        print("T08DIAG eta=%g layers=%d qmu=%s qsd=%s" %
              (ETA, len(layers), np.round(mu, 6).tolist(), np.round(sd, 6).tolist()))
        print("T08DIAG w_mean=%s w_std=%s w_min=%s w_max=%s argmax_counts=%s" %
              (np.round(W.mean(axis=0), 3).tolist(), np.round(W.std(axis=0), 3).tolist(),
               np.round(W.min(axis=0), 3).tolist(), np.round(W.max(axis=0), 3).tolist(),
               np.bincount(W.argmax(axis=1), minlength=3).tolist()))
        print("T08DIAG per_layer_w=" + " ".join(
            "%d:%s" % (L, np.round(self.w[L], 3).tolist()) for L in layers))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        n = len(cands)
        if not n:
            return []
        if n <= k:
            return list(cands)
        w = self.w.get(L)
        if w is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        x = self.cur.get(L)
        one = np.ones(n, dtype=np.float64)
        if x is not None and len(x) and L in self.con:
            s_co = self.con[L][np.ix_(a, x)].sum(axis=1)
            r_co = _ranks(s_co)
            r_fw = _ranks(self.wn[L][np.ix_(x, a)].sum(axis=0))
        else:
            r_co = one
            r_fw = one
        r_mg = _ranks(self.mgn[L][a]) if L in self.mgn else one
        score = w[0] * r_co + w[1] * r_fw + w[2] * r_mg
        order = sorted(range(n), key=lambda i: (float(score[i]), self.tl.get((L, cands[i]), -1), cands[i]))
        return [cands[i] for i in order[:k]]
