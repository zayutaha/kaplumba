import numpy as np

# Online EMA of inter-arrival gaps between consecutive references to an expert.
ALPHA = 0.3
G = 128.0          # admit an evictee to the OS-cache tier iff EMA gap <= G cycles
MIN_USES = 2      # need >= 2 observed references (i.e. >= 1 gap) to be admissible


class Policy:
    """Today's arena logic unchanged. Tier admission gated by predicted reuse interval:
    experts with a short EMA inter-arrival gap are kept in the tier, one-off / long-gap
    experts are dropped. Tier victims remain LRU by admission time."""

    def __init__(self, S, T):
        self.c = {}        # today's arena decayed count (decay 0.5) -- untouched
        self.tl = {}       # tier last-admission time -- LRU victim ordering
        # per-(layer, expert) reference tracking
        self.last = {}     # (L, e) -> cycle t of most recent reference
        self.ema = {}      # (L, e) -> EMA inter-arrival gap
        self.nuse = {}     # (L, e) -> number of observed references
        # global (across layers) fallback
        self.lastg = {}    # e -> cycle t of most recent reference anywhere
        self.emag = {}     # e -> global EMA gap
        self.nuseg = {}    # e -> global observed references

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (keeps arena_victims identical to baseline)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1

        for e in sel:
            key = (L, e)
            self.nuse[key] = self.nuse.get(key, 0) + 1
            prev = self.last.get(key)
            if prev is not None:
                gap = t - prev
                old = self.ema.get(key)
                self.ema[key] = gap if old is None else ALPHA * gap + (1.0 - ALPHA) * old
            self.last[key] = t

            self.nuseg[e] = self.nuseg.get(e, 0) + 1
            prevg = self.lastg.get(e)
            if prevg is not None:
                gap = t - prevg
                oldg = self.emag.get(e)
                self.emag[e] = gap if oldg is None else ALPHA * gap + (1.0 - ALPHA) * oldg
            self.lastg[e] = t

    def _admit(self, L, e):
        key = (L, e)
        g = self.ema.get(key)
        if g is None or self.nuse.get(key, 0) < MIN_USES:
            # layer-specific history missing -> global fallback
            g = self.emag.get(e)
            if g is None or self.nuseg.get(e, 0) < MIN_USES:
                return False
        return g <= G

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if not self._admit(L, e):
            return False
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
