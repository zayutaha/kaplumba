"""T05-w01-s2: periodic-expert detection and phase-aware retention.

fit(train): per (layer, expert) gap histogram over training cycles; detect a
dominant EXACT period p in [2,50] with enough repeats and regularity.
observe(): Today's decayed arena counts plus per-(L,e) last-use time (phase).
arena_victims/tier_victims: Today's proven ordering (decayed count / frozen
tier-entry time) but periodic experts whose predicted next use (last + p) is
near are protected from eviction.  No generic EWMA gap prediction is used.
"""
import numpy as np
import collections


class Policy:
    def __init__(self, S, T):
        self.c = {}          # Today's decayed count per layer
        self.tl = {}         # (L, e) -> arena->tier move time (Today LRU)
        self.last = {}       # (L, e) -> last use cycle (phase anchor)
        self.per = {}        # (L, e) -> (period, regularity)
        self.min_uses = 4
        self.min_gaps = 4
        self.frac = 0.15
        self.horizon = 4

    def fit(self, train):
        for L, cycles in train.items():
            uses = collections.defaultdict(list)
            for t, (sel, dec, stats) in enumerate(cycles):
                for e in sel:
                    uses[e].append(t)
            for e, ts in uses.items():
                gaps = [b - a for a, b in zip(ts, ts[1:]) if 2 <= b - a <= 50]
                if len(gaps) < self.min_gaps:
                    continue
                cnt = collections.Counter(gaps)
                p, n = cnt.most_common(1)[0]
                if n >= self.min_uses - 1 and n / len(gaps) >= self.frac:
                    self.per[(L, e)] = (p, n / len(gaps))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        last = self.last
        for e in sel:
            last[(L, e)] = t

    def _prot(self, L, e, t):
        """1 iff this expert has a learned exact period and its phase says the
        next use is imminent (within horizon cycles)."""
        pe = self.per.get((L, e))
        if pe is None:
            return 0
        last = self.last.get((L, e))
        if last is None:
            return 0
        dt = last + pe[0] - t
        if dt < -1:
            return -0.5
        if 0 <= dt <= self.horizon:
            return pe[1] / (1.0 + dt)
        return 0.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: (self._prot(L, e, t), c[e]))[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        tl = self.tl
        return sorted(cands, key=lambda e: (self._prot(L, e, t), tl.get((L, e), -1)))[:k]
