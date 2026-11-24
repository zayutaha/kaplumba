"""T02-w01-s5 flex probe: two-queue tier eviction with alternative use counters.

Arena behaviour is EXACTLY Today.  Only tier victim ordering changes:
cold queue (low use-counter) evicted first in LRU order, then hot queue.
SIGNAL selects the use counter; THRESH selects the hot/cut threshold.
"""
import numpy as np


class Policy:
    SIGNAL = "demotions"   # tierhits | uses | demotions | demc | curc
    THRESH = 4

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.tier = {}
        self.uses = {}
        self.tierhits = {}
        self.demotions = {}
        self.demc = {}
        self.now = 0

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        u = self.uses; h = self.tierhits; ti = self.tier.setdefault(L, set())
        for e in sel:
            u[(L, e)] = u.get((L, e), 0) + 1
            if e in ti:
                h[(L, e)] = h.get((L, e), 0) + 1
            ti.discard(e)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.tier.setdefault(L, set()).add(e)
        self.demotions[(L, e)] = self.demotions.get((L, e), 0) + 1
        self.demc[(L, e)] = float(self.c[L][e])
        return True

    def tier_victims(self, L, t, cands, k):
        L_ = L
        sig = self.SIGNAL
        if sig == "uses": src = self.uses
        elif sig == "tierhits": src = self.tierhits
        elif sig == "demotions": src = self.demotions
        elif sig == "demc": src = self.demc
        else: src = None
        th = self.THRESH
        if src is not None:
            val = lambda e: src.get((L_, e), 0)
        else:  # current decayed arena count
            c = self.c.get(L_)
            val = (lambda e: float(c[e])) if c is not None else (lambda e: 0.0)
        tl = self.tl
        hot = [e for e in cands if val(e) >= th]
        cold = [e for e in cands if val(e) < th]
        v = sorted(cold, key=lambda e: tl.get((L_, e), -1))[:k]
        if len(v) < k:
            v = v + sorted(hot, key=lambda e: tl.get((L_, e), -1))[:k - len(v)]
        self.tier[L_].difference_update(v)
        return v
