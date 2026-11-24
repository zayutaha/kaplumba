"""T02-w01-s5 flex3: 2Q tier eviction, alternative use-counter definitions.

Arena = EXACTLY Today.  Use counter can be per-(layer,expert) or global per
expert, all-cycles or decode-only, cumulative or slowly decayed.
"""
import numpy as np


class Policy:
    THRESH = 30
    SCOPE = "local"      # local | global
    DECODE_ONLY = 0
    DECAY = 0.995

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.tier = {}
        self.u = {}
        self.now = 0

    def _vec(self, key):
        v = self.u.get(key)
        if v is None:
            v = np.zeros(513); self.u[key] = v
        return v

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        key = ("g",) if self.SCOPE == "global" else (L,)
        v = self._vec(key)
        if self.DECAY != 1.0:
            v *= self.DECAY
        if (not self.DECODE_ONLY) or dec:
            v[sel] += 1
        self.tier.setdefault(L, set()).difference_update(sel)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        self.tier.setdefault(L, set()).add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        key = ("g",) if self.SCOPE == "global" else (L,)
        v = self.u.get(key)
        if v is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        th = self.THRESH
        tl = self.tl
        hot = [e for e in cands if v[e] >= th]
        cold = [e for e in cands if v[e] < th]
        out = sorted(cold, key=lambda e: tl.get((L, e), -1))[:k]
        if len(out) < k:
            out = out + sorted(hot, key=lambda e: tl.get((L, e), -1))[:k - len(out)]
        self.tier[L].difference_update(out)
        return out
