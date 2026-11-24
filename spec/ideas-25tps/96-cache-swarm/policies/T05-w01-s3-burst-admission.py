import numpy as np
from collections import defaultdict

# Burst-aware selective tier admission.
# fit() learns, per (layer, expert), the probability that the next use follows
# within SHORTG cycles (a burst continuation) rather than a 5-50 cycle dormancy.
# Observed gaps are also bucketed by the burst length that preceded them.
# At an arena eviction we admit to the tier only when the predicted continuation
# probability clears THRESH; Today's arena (decayed count) and tier (insertion
# time LRU) eviction rules are reproduced exactly.
THRESH = 0.6
SHORTG = 2
PRIOR = 4.0          # pseudocount strength for shrinkage to the layer mean
EW = 0.7             # weight on per-expert estimate vs burst-length bucket
GAPDEC = 0.8         # decay per already-elapsed cycle beyond the last use (g>1)


class Policy:
    def __init__(self, S, T):
        # Mixed binds our methods to this instance, so we own every piece of
        # state that Today's arena_victims / tier_victims would normally use.
        self.c = {}
        self.tl = {}
        self.last = defaultdict(dict)
        self.burst = defaultdict(dict)
        self.p_short = {}
        self.p_burst = {}
        self.layer_prior = {}

    def fit(self, train):
        for L, cyc in train.items():
            last = {}
            burst = {}
            short = defaultdict(lambda: [0, 0])
            layer = [0, 0]
            bstat = defaultdict(lambda: [0, 0])
            for t, (sel, dec, stats) in enumerate(cyc):
                for e in sel:
                    prev = burst.get(e, 1)
                    b = prev + 1 if last.get(e, -99) == t - 1 else 1
                    if e in last:
                        s = 1 if t - last[e] <= SHORTG else 0
                        short[e][0] += s
                        short[e][1] += 1
                        layer[0] += s
                        layer[1] += 1
                        bb = min(prev, 6)
                        bstat[bb][0] += s
                        bstat[bb][1] += 1
                    last[e] = t
                    burst[e] = b
            lp = (layer[0] + PRIOR * 0.5) / (layer[1] + PRIOR) if layer[1] else 0.5
            self.layer_prior[L] = lp
            self.p_short[L] = {e: (v[0] + PRIOR * lp) / (v[1] + PRIOR)
                               for e, v in short.items()}
            for bb, v in bstat.items():
                self.p_burst[(L, bb)] = (v[0] + PRIOR * lp) / (v[1] + PRIOR)

    def observe(self, L, t, sel, dec, stats):
        # Today's decayed count (0.5) — arena eviction is unchanged.
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        last = self.last[L]
        burst = self.burst[L]
        for e in sel:
            burst[e] = burst.get(e, 0) + 1 if last.get(e, -99) == t - 1 else 1
            last[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]

    def tier_keep(self, L, t, e):
        last = self.last[L].get(e)
        if last is None:
            p = self.layer_prior.get(L, 0.5)
        else:
            g = t - last
            b = min(self.burst[L].get(e, 1), 6)
            pe = self.p_short.get(L, {}).get(e)
            pb = self.p_burst.get((L, b), self.layer_prior.get(L, 0.5))
            p = pb if pe is None else EW * pe + (1.0 - EW) * pb
            if g > 1:
                p *= GAPDEC ** (g - 1)
        admit = p >= THRESH
        if admit:
            # Today's tier insertion-time stamp, so LRU ordering is unchanged.
            self.tl[(L, e)] = t
        return admit
