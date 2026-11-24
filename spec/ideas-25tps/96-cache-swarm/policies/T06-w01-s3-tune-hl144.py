import math
import numpy as np

# ---- tuning knobs (final config chosen after --quick sweeps) ----
MODE = "REL"          # REL = keep top KEEP_FRAC of this cycle's arena evictees by score
KEEP_FRAC = 0.90      # fraction of arena evictees admitted to the tier
HL = 144.0             # half-life (in observe steps = layer-cycles) of global usage
DISTINCT_W = 48       # window (observe steps) for distinct-layer count
DISTINCT_WT = 0.0     # weight of distinct-layer count in the admission score
ABS_THRESH = -1.0     # optional absolute floor on the score (disabled by default)


class Policy:
    """Selective tier admission from cross-layer usage.

    Today admits EVERY arena evictee to the OS-cache tier, which fills the tier
    with one-hit experts. We score each evictee by its decayed usage across ALL
    layers (plus an optional distinct-layer recency count) and admit only the
    warmest fraction of the current cycle's evictees. Arena eviction, tier LRU
    eviction and all Today bookkeeping are reproduced locally so the Mixed
    wrapper cannot silently change behaviour.
    """

    def __init__(self, S, T):
        self.c = {}                 # per-layer decayed counts (Today arena)
        self.tl = {}                # (layer, expert) -> insertion time (Today tier LRU)
        self.alpha = 0.5 ** (1.0 / HL)
        self.step = 0               # monotonic observe-step counter
        self.h = {}                 # expert -> decayed cross-layer usage
        self.hlast = {}             # expert -> step of last use anywhere
        self.dlast = {}             # expert -> {layer: last step used there}
        self.victims = ()           # arena evictees of the current (L, t)
        self.vscore = {}            # admission scores of those evictees

    def _h(self, e):
        v = self.h.get(e, 0.0)
        if v:
            v *= self.alpha ** (self.step - self.hlast.get(e, self.step))
        return v

    def _score(self, L, e):
        s = self._h(e)
        if DISTINCT_WT:
            d = 0
            dl = self.dlast.get(e)
            if dl:
                for last in dl.values():
                    if self.step - last <= DISTINCT_W:
                        d += 1
            s += DISTINCT_WT * d
        return s

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        self.step += 1
        for e in sel:
            prev = self.h.get(e, 0.0)
            if prev:
                prev *= self.alpha ** (self.step - self.hlast.get(e, self.step))
            self.h[e] = prev + 1.0
            self.hlast[e] = self.step
            self.dlast.setdefault(e, {})[L] = self.step

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.victims = v
        if MODE == "REL":
            self.vscore = {e: self._score(L, e) for e in v}
        return v

    def tier_keep(self, L, t, e):
        admit = True
        v = self.victims
        if MODE == "REL" and len(v) > 1:
            se = self.vscore.get(e, 0.0)
            better = sum(1 for x in v if self.vscore.get(x, 0.0) > se)
            keepn = max(1, int(math.ceil(KEEP_FRAC * len(v))))
            admit = better < keepn
        elif MODE == "ABS":
            admit = self._score(L, e) >= ABS_THRESH
        if admit:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
