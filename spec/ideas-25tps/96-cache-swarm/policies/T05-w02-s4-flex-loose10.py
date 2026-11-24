import numpy as np

# Flexible relative-gap gate probe. MODE 0: admit iff lg <= F*b (hot).
# MODE 1: admit iff lg >= F*b (cool/due). MODE 2: drop only iff lg < F*b.
# MODE 3: drop only iff lg > F*b AND gaps growing.
FACTOR = 10.0
MODE = 0
USE_TREND = False


class Policy:
    def __init__(self, S, T):
        self.c = {}; self.tl = {}; self.baseline = {}
        self.last = {}; self.lastgap = {}; self.prevgap = {}

    def fit(self, train):
        for L, cycs in train.items():
            times = {}
            for t, (sel, dec, stats) in enumerate(cycs):
                for e in sel:
                    times.setdefault(e, []).append(t)
            for e, ts in times.items():
                if len(ts) < 3:
                    continue
                gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
                self.baseline[(L, e)] = float(np.median(gaps))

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
        key = (L, e); b = self.baseline.get(key); admit = True
        if b is not None:
            lg = self.lastgap.get(key)
            if lg is not None:
                pg = self.prevgap.get(key)
                if MODE == 0:
                    admit = lg <= FACTOR * b
                elif MODE == 1:
                    admit = lg >= FACTOR * b
                elif MODE == 2:
                    admit = not (lg < FACTOR * b)
                else:
                    admit = not (lg > FACTOR * b and pg is not None and lg >= pg)
                if USE_TREND and pg is not None and lg < pg:
                    admit = True
        if admit:
            self.tl[(L, e)] = t
        return admit

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
