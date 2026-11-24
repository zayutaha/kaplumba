import numpy as np

# Burst-aware TIER ADMISSION gate.
# Per-(L,e) baseline gap = median inter-reuse interval learned from TRAIN cycles.
# Online we track the two most recent observed gaps. An arena-evictee is admitted
# to the OS tier iff its latest gap is <= FACTOR * its own baseline (still hot),
# OR (optional) its gaps are shrinking (last < prev) => mid-burst.
# No baseline history -> admit (Today behaviour), so the tier still warms.
# Arena accounting, arena_victims, tier_victims are byte-identical to Today.

FACTOR = 0.5
USE_TREND = False


class Policy:
    def __init__(self, S, T):
        self.c = {}          # today's arena decayed count (decay 0.5) -- untouched
        self.tl = {}         # tier last-admission time -- LRU victim ordering
        self.baseline = {}   # (L, e) -> median inter-reuse gap from training
        self.last = {}       # (L, e) -> cycle of most recent reference
        self.lastgap = {}    # (L, e) -> most recent observed inter-reuse gap
        self.prevgap = {}    # (L, e) -> gap before that

    def fit(self, train):
        for L, cycs in train.items():
            times = {}
            for t, (sel, dec, stats) in enumerate(cycs):
                for e in sel:
                    times.setdefault(e, []).append(t)
            for e, ts in times.items():
                if len(ts) < 3:      # need >= 2 gaps
                    continue
                gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
                self.baseline[(L, e)] = float(np.median(gaps))

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (keeps arena_victims identical to baseline)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            key = (L, e)
            prev = self.last.get(key)
            if prev is not None:
                gap = t - prev
                self.prevgap[key] = self.lastgap.get(key)
                self.lastgap[key] = gap
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        key = (L, e)
        b = self.baseline.get(key)
        admit = True
        if b is not None:
            lg = self.lastgap.get(key)
            if lg is not None:
                admit = lg <= FACTOR * b
                if USE_TREND:
                    pg = self.prevgap.get(key)
                    if pg is not None and lg < pg:
                        admit = True
        if admit:
            self.tl[(L, e)] = t
        return admit

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
