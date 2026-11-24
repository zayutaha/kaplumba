"""T02-w03-s1 screen: true tier LRU as tie-break inside the champion.

Same as T02-w02-s2-co-time-weighted-fit (time-decayed co-occurrence affinity),
but the tier-victim tie-break uses tl[(L,e)] re-stamped on tier HITS rather than
frozen at arena->tier move time. Shadow TI mirrors the scorer's tier set exactly
so hit detection is precise. Arena eviction / admission / affinity unchanged.
"""
import numpy as np

DECAY = 0.99


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.marg = None
        self.cur = {}
        self.A = {}
        self.TI = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], self.marg[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)
                co[np.ix_(a, a)] += np.float32(w)
                mg[a] += np.float32(w)

    def observe(self, L, t, sel, dec, stats):
        TI = self.TI.setdefault(L, set())
        for e in sel:
            if e in TI:
                self.tl[(L, e)] = t
        TI.difference_update(sel)
        self.A.setdefault(L, set()).update(sel)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.A.setdefault(L, set()).difference_update(v)
        return v

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.TI.setdefault(L, set()).add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        else:
            a = np.asarray(cands, dtype=np.int32)
            aff = self.co[L][a][:, x].sum(axis=1)
            order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
            v = [cands[i] for i in order[:k]]
        self.TI.setdefault(L, set()).difference_update(v)
        return v
