import numpy as np

# Burst-aware TIER ADMISSION gate (relative gap-to-baseline, per (layer, expert)).
# fit(): per-(L,e) baseline = MEDIAN inter-reuse gap from training cycles (>=2 gaps).
# Online: track the most recent observed inter-reuse gap. When an arena evictee is
# considered for the OS tier, DROP it iff its latest gap is much shorter than its
# own baseline (lg < 0.5 * baseline): a compact reference pair well below the
# expert's normal rhythm marks a burst whose tail has already passed, so it is a
# poor tier resident. Otherwise admit (Today behaviour), so the tier still warms.
# No baseline / no observed gap -> admit.
# Arena accounting, arena_victims and tier_victims are byte-identical to Today.

FACTOR = 0.5


class Policy:
    def __init__(self, S, T):
        self.c = {}          # today's arena decayed count (decay 0.5) -- untouched
        self.tl = {}         # tier last-admission time -- LRU victim ordering
        self.baseline = {}   # (L, e) -> median inter-reuse gap from training
        self.last = {}       # (L, e) -> cycle of most recent reference
        self.lastgap = {}    # (L, e) -> most recent observed inter-reuse gap

    def fit(self, train):
        for L, cycs in train.items():
            times = {}
            for t, (sel, dec, stats) in enumerate(cycs):
                for e in sel:
                    times.setdefault(e, []).append(t)
            for e, ts in times.items():
                if len(ts) - 1 < 2:   # need >= 2 observed gaps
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
                self.lastgap[key] = t - prev
            self.last[key] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        key = (L, e)
        b = self.baseline.get(key)
        lg = self.lastgap.get(key) if b is not None else None
        drop = lg is not None and lg < FACTOR * b
        if not drop:
            self.tl[(L, e)] = t
        return not drop

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
