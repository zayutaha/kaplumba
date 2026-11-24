import numpy as np

# Cross-layer co-occurrence: co[e, x] = times expert e was used at a layer AFTER
# layer that used x, in the same cycle. Tier victims = lowest affinity to the
# experts routed at earlier layers of the current cycle.
class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = np.zeros((512, 512), dtype=np.float32)
        self.ctx = {}                # L -> context expert ids for current cycle
        self.cur_ctx = set()
        self.last_t = -1

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        n = max(len(train[L]) for L in layers)
        for t in range(n):
            prev = set()
            for L in layers:
                cyc = train[L]
                if t >= len(cyc):
                    continue
                s = set(cyc[t][0])
                if prev and s:
                    a = np.asarray(sorted(s), dtype=np.int32)
                    x = np.asarray(sorted(prev), dtype=np.int32)
                    self.co[np.ix_(a, x)] += 1.0
                prev |= s

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        if t != self.last_t:
            self.cur_ctx = set()
            self.last_t = t
        self.ctx[L] = np.asarray(sorted(self.cur_ctx), dtype=np.int32)
        self.cur_ctx.update(sel)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.ctx.get(L)
        if x is None or not len(x) or not cands:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
