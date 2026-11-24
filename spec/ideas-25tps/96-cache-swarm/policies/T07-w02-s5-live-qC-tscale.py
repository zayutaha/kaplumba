"""T07-w02-s5: live-stats-density tier admission, selectivity scaled with T.

Distinct from dead T07-w01-s5 (theta=30/T on a 0.5-decayed count, row0 in arena,
same score for tier eviction). Here:

  * Arena = Today exactly (decayed 0.5 count, no stats).
  * Tier eviction = T02-w01-s4 co-occurrence affinity with current sel, LRU tie-break.
  * Tier ADMISSION is gated by LIVE demand density from dense-decode stats:
        d[e] = stats[0,e] + stats[1,e]     (variant A; B=stats1, C=stats0)
    threshold = quantile_q of the NONZERO d distribution for the current layer,
    recomputed whenever a fresh dense stats vector arrives.
  * q = 1 - T/S  (T=20 -> 0.5, T=30 -> 0.25, T=40 -> 0.0 == admit all).
    So we admit roughly the top T/S fraction of currently-demanded experts.
  * No dense stats for a layer yet -> fall back to admit-all (Today).
"""
import numpy as np

D_VARIANT = "C"      # A = stats0+stats1, B = stats1, C = stats0
Q_MODE = "tscale"    # "tscale" -> q = 1 - T/S ; "fixed" -> Q_FIXED
Q_FIXED = 0.25
DECAY = 0.9          # smoothed live demand: an evictee is NOT in this cycle's sel,
                     # so its CURRENT demand is 0; a decayed accumulator captures
                     # the recent demand that justifies keeping it in the tier.


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}          # Today arena decayed-count
        self.tl = {}         # tier LRU timestamps
        self.cur = {}        # layer -> current selected experts (for co-occ)
        self.ds = {}         # layer -> decayed live demand accumulator (513,)
        self.thr = {}        # layer -> admission threshold from live demand
        self.co = None       # (L,512,512) co-selection counts
        self.q = (1.0 - T / max(1, S)) if Q_MODE == "tscale" else Q_FIXED

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel sorted unique -> indices unique

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena bookkeeping
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        # current sel for co-occurrence tier eviction
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        # live demand from dense-decode stats
        if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2:
            if D_VARIANT == "A":
                dv = stats[0] + stats[1]
            elif D_VARIANT == "B":
                dv = stats[1]
            else:
                dv = stats[0]
            dv = np.asarray(dv, dtype=np.float64)
            # decayed live-demand accumulator: keeps recent demand of experts
            # that are evicted from arena this cycle (and so are not in sel now)
            ds = self.ds.setdefault(L, np.zeros(513, dtype=np.float64))
            ds *= DECAY
            ds[:512] += dv
            if self.q <= 0.0:
                self.thr[L] = 0.0          # q=0 -> admit all (T=40)
            else:
                nz = ds[:512][ds[:512] > 0]
                self.thr[L] = float(np.quantile(nz, self.q)) if nz.size else 0.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        ds = self.ds.get(L)
        thr = self.thr.get(L)
        if ds is None or thr is None:
            # no dense stats yet -> fall back to admit-all (Today)
            self.tl[(L, e)] = t
            return True
        admit = bool(ds[e] >= thr)
        if admit:
            self.tl[(L, e)] = t
        return admit

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
