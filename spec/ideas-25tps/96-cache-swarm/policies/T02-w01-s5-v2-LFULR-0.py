"""T02-w01-s5 flex2: multi-queue tier eviction by cumulative use counter.

Arena = EXACTLY Today.  Modes:
  2Q    : two queues split by uses>=THRESH, each ordered by Today LRU
  LFU   : generalised multi-queue -- sort by (uses, LRU), low uses evicted first
  2QLR  : two queues, hot queue ordered by last-use time
  LFULR : generalised multi-queue -- sort by (uses, -last-use, LRU)
"""
import numpy as np


class Policy:
    MODE = "LFULR"
    THRESH = 0

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.tier = {}
        self.uses = {}
        self.lastuse = {}
        self.now = 0

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        now = self.now
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        u = self.uses; lu = self.lastuse; ti = self.tier.setdefault(L, set())
        for e in sel:
            key = (L, e)
            u[key] = u.get(key, 0) + 1
            lu[key] = now
            ti.discard(e)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.tier.setdefault(L, set()).add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        L_ = L; u = self.uses; lu = self.lastuse; tl = self.tl
        keyu = lambda e: u.get((L_, e), 0)
        keylru = lambda e: tl.get((L_, e), -1)
        mode = self.MODE
        if mode == "LFU":
            v = sorted(cands, key=lambda e: (keyu(e), keylru(e)))[:k]
        elif mode == "LFULR":
            v = sorted(cands, key=lambda e: (keyu(e), -lu.get((L_, e), -1), keylru(e)))[:k]
        else:
            th = self.THRESH
            hot = [e for e in cands if keyu(e) >= th]
            cold = [e for e in cands if keyu(e) < th]
            if mode == "2QLR":
                v = sorted(cold, key=keylru)[:k]
                if len(v) < k:
                    v = v + sorted(hot, key=lambda e: (-lu.get((L_, e), -1), keylru(e)))[:k - len(v)]
            else:
                v = sorted(cold, key=keylru)[:k]
                if len(v) < k:
                    v = v + sorted(hot, key=keylru)[:k - len(v)]
        self.tier[L_].difference_update(v)
        return v
