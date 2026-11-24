import math
import numpy as np

MODE = "CO"           # CO / ONCE / TC
KEEP_FRAC = 0.55
COH_W = 2.0
HL = 48.0
DISTINCT_W = 48
SCORE = "COH"          # CO / H / DISTINCT


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c = {}
        self.tl = {}
        self.step = 0
        self.h = {}
        self.hlast = {}
        self.dlast = {}
        self.victims = ()
        self.vscore = {}
        self.cur = {}
        self.co = None
        self.dropped = {}
        self.simti = {}

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0

    def _h(self, e):
        v = self.h.get(e, 0.0)
        if v:
            v *= 0.5 ** ((self.step - self.hlast.get(e, self.step)) / HL)
        return v

    def _score(self, L, e):
        if SCORE in ("CO", "COH") and self.co is not None and L < len(self.co):
            x = self.cur.get(L)
            if x is not None and len(x):
                v = float(self.co[L][e][x].sum())
                return v + (COH_W * self._h(e) if SCORE == "COH" else 0.0)
        if SCORE == "DISTINCT":
            d = 0
            dl = self.dlast.get(e)
            if dl:
                for last in dl.values():
                    if self.step - last <= DISTINCT_W:
                        d += 1
            return d
        return self._h(e)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.step += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        self.simti.setdefault(L, set()).difference_update(sel)
        for e in sel:
            prev = self._h(e)
            self.h[e] = prev + 1.0
            self.hlast[e] = self.step
            self.dlast.setdefault(e, {})[L] = self.step

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.victims = v
        self.vscore = {e: self._score(L, e) for e in v}
        return v

    def tier_keep(self, L, t, e):
        admit = True
        v = self.victims
        if MODE == "CO" and len(v) > 1:
            se = self.vscore.get(e, 0.0)
            better = sum(1 for x in v if self.vscore.get(x, 0.0) > se)
            admit = better < max(1, int(math.ceil(KEEP_FRAC * len(v))))
        elif MODE == "ONCE":
            dr = self.dropped.setdefault(L, set())
            if e not in dr and len(v) > 1:
                se = self.vscore.get(e, 0.0)
                better = sum(1 for x in v if self.vscore.get(x, 0.0) > se)
                if better >= max(1, int(math.ceil(KEEP_FRAC * len(v)))):
                    dr.add(e)
                    admit = False
        elif MODE == "TC":
            ti = self.simti.get(L, set())
            if len(ti) >= self.T:
                old = min(ti, key=lambda x: self.tl.get((L, x), -1))
                admit = self._score(L, e) >= self._score(L, old)
        if admit:
            self.tl[(L, e)] = t
            self.simti.setdefault(L, set()).add(e)
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        v = sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        self.simti.setdefault(L, set()).difference_update(v)
        return v
