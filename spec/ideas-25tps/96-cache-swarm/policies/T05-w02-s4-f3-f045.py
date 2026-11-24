import numpy as np

# Refinement probe around the winning relative-short-gap drop rule.
FACTOR = 0.45
ABSK = 0          # if >0, also require lg <= ABSK
MINGAPS = 2       # training gaps required
DECODE_ONLY = 0   # if 1, baseline from decode cycles only
STAT = 0          # 0 median, 1 mean, 2 min


class Policy:
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.baseline = {}
        self.last = {}; self.lastgap = {}; self.prevgap = {}

    def fit(self, train):
        for L, cycs in train.items():
            times = {}
            for t, (sel, dec, stats) in enumerate(cycs):
                if DECODE_ONLY and not dec:
                    continue
                for e in sel:
                    times.setdefault(e, []).append(t)
            for e, ts in times.items():
                if len(ts) - 1 < MINGAPS:
                    continue
                gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
                self.baseline[(L, e)] = float(np.median(gaps) if STAT == 0 else (sum(gaps) / len(gaps) if STAT == 1 else min(gaps)))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        for e in sel:
            key = (L, e); prev = self.last.get(key)
            if prev is not None:
                gap = t - prev
                self.prevgap[key] = self.lastgap.get(key)
                self.lastgap[key] = gap
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        key = (L, e); b = self.baseline.get(key); drop = False
        if b is not None:
            lg = self.lastgap.get(key)
            if lg is not None and lg < FACTOR * b and (ABSK == 0 or lg <= ABSK):
                drop = True
        if not drop:
            self.tl[(L, e)] = t
        return not drop

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
