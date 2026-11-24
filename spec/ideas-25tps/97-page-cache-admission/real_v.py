import numpy as np
"""realistic two-tier: tier keeps long-term frequent experts (decay R); arena prefers evicting experts that still
have a page-cache copy (cheap reload) by bonus RB; keep_copy only if long-term count >= K."""
R, RB, K = {VAR}
class Policy:
    def __init__(self, S, T): self.c = {}; self.f = {}; self.tier = {}
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.f.setdefault(L, np.zeros(513)); f *= R; f[sel] += 1
    def keep_copy(self, L, t, e):
        ok = self.f.get(L, np.zeros(513))[e] + 1 >= K
        if ok: self.tier.setdefault(L, set()).add(e)
        return ok
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; tr = self.tier.get(L, set()); a = np.asarray(cands, dtype=int)
        key = c[a] - RB * np.array([e in tr for e in cands], float)
        return [cands[i] for i in np.argsort(key, kind="stable")[:k]]
    def tier_victims(self, L, t, cands, k):
        a = np.asarray(cands, dtype=int); key = self.f[L][a] + 0.5 * self.c[L][a]
        v = [cands[i] for i in np.argsort(key, kind="stable")[:k]]
        tr = self.tier.get(L, set()); tr -= set(v); return v
