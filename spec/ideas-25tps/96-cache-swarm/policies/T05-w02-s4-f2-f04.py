import numpy as np

# Relative gap/age tier-admission probe (flex2).
# MODE 2: drop iff lg < F*b. MODE 4: drop iff age > F*b.
# MODE 5: drop iff lg < F*b AND age > G*b. MODE 6: drop iff lg < F*b AND pg < F*b.
# MODE 7: drop iff lg < F*b AND (age > G*b OR pg < F*b).
FACTOR = 0.4
G2 = 1.0
MODE = 2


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
        key = (L, e); b = self.baseline.get(key); drop = False
        if b is not None:
            lg = self.lastgap.get(key); pg = self.prevgap.get(key)
            lr = self.last.get(key)
            age = (t - lr) if lr is not None else 0
            if MODE == 2:
                drop = lg is not None and lg < FACTOR * b
            elif MODE == 4:
                drop = age > FACTOR * b
            elif MODE == 5:
                drop = (lg is not None and lg < FACTOR * b) and age > G2 * b
            elif MODE == 6:
                drop = (lg is not None and lg < FACTOR * b) and (pg is not None and pg < FACTOR * b)
            else:
                drop = (lg is not None and lg < FACTOR * b) and (age > G2 * b or (pg is not None and pg < FACTOR * b))
        if not drop:
            self.tl[(L, e)] = t
        return not drop

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
