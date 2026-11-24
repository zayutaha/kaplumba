"""T06-w01-s5 — joint cross-layer + co-occurrence TIER eviction score (integration test).

fit(train):
  * C[e,f] += 1 whenever e,f appear in the same cycle in ANY layer (global,
    cross-layer co-occurrence), normalized by the number of layers so its scale
    matches per-layer counts;
  * co[L][e,f] += 1 whenever e,f are co-selected in layer L (per-layer matrix;
    board evidence T02-w01-s4 shows the per-layer signal is the strong one).

observe(): exact Today arena bookkeeping, plus
  * h[e]: decayed (0.5/cycle) cross-layer hotness from experts used by EARLIER
    layers at the same cycle t (snapshot before this layer's experts are added);
  * last[e]: global last-touch time, rec(e) = 1/(1+log1p(now-last[e]));
  * the current cycle's selected set (recent window) for affinity lookups.

tier_victims() evicts the k lowest-score candidates:
  score[e] = CW*c[L][e] + ALPHA*h[e] + BETA*co-affinity(e)
             + XL_BETA*global-affinity(e) + GAMMA*rec(e)
with Today's frozen arena->tier time as tie-break.  arena_victims and tier_keep
are byte-for-byte Today.
"""
import numpy as np

CW = 0.3        # weight on Today's per-layer decayed count
ALPHA = 10.0    # cross-layer hotness
BETA = 1.0      # per-layer co-occurrence affinity (raw, current-cycle window)
XL_BETA = 0.1   # global cross-layer co-occurrence affinity
GAMMA = 50.0    # global recency


class Policy:
    def __init__(self, S, T):
        self.c = {}                       # Today's per-layer decayed counts
        self.tl = {}                      # (L, e) -> arena->tier time (Today tie-break)
        self.co = None                    # (n_layers, 512, 512) per-layer co-counts
        self.C = None                     # (512, 512) global cross-layer co-counts / n_layers
        self.h = np.zeros(512)            # decayed hotness from completed cycles
        self.cur_h = np.zeros(512)        # hotness accumulated within current cycle
        self.xh = np.zeros(512)           # cross-layer hotness snapshot (excludes current layer)
        self.last = np.zeros(512, dtype=np.int64)
        self.now = 0
        self.cur_t = -1
        self.cur_sel = np.zeros(512, dtype=np.int32)
        self.cu = []                      # experts observed so far in the current cycle

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        self.co = np.zeros((max(layers) + 1, 512, 512))
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0
        C = np.zeros((512, 512))
        n = max(len(train[L]) for L in layers)
        for t in range(n):
            u = set()
            for L in layers:
                cyc = train[L]
                if t < len(cyc):
                    u.update(cyc[t][0])
            a = np.asarray(sorted(u), dtype=np.int32)
            if len(a):
                C[np.ix_(a, a)] += 1.0
        self.C = C / max(1, len(layers))

    def _roll(self, t):
        if t <= self.cur_t:
            return
        self.cur_t = t
        self.h *= 0.5
        self.h += self.cur_h
        self.cur_h[:] = 0.0
        self.cu = []

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        self._roll(t)
        self.xh[:] = self.h + self.cur_h     # only earlier layers of this cycle
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        a = np.asarray(sel, dtype=np.int32)
        self.cur_h[a] += 1.0
        self.last[a] = self.now
        self.cur_sel = a
        self.cu.extend(sel)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        a = np.asarray(cands, dtype=np.int32)
        tl = self.tl
        if self.co is None or L >= len(self.co):
            return sorted(cands, key=lambda e: tl.get((L, e), -1))[:k]
        s = CW * self.c[L][a] + ALPHA * self.xh[a]
        x = self.cur_sel
        if len(x):
            s = s + BETA * self.co[L][np.ix_(a, x)].sum(axis=1)
            if self.C is not None:
                s = s + XL_BETA * self.C[np.ix_(a, x)].sum(axis=1)
        s = s + GAMMA / (1.0 + np.log1p(self.now - self.last[a]))
        order = sorted(range(len(cands)), key=lambda i: (float(s[i]), tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
