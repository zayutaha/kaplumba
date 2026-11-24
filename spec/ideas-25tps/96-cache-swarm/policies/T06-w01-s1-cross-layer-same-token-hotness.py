import numpy as np

# Tuned cross-layer same-token hotness policy.
# Tier eviction score = per-layer decayed usage + ALPHA * cross-layer same-token
# reuse (number of earlier layers in this cycle that used the same expert).
# ALPHA = 0.25 is the single tuned parameter (quick runs: 1.0 -> 69.86,
# 0.25 -> 70.29; pure cross-layer-only -> 62.88, all MEASURED quick).
ALPHA = 0.25
DECAY = 0.95


class Policy:
    """Arena = Today's decayed-count (0.5); tier_keep = Today's keep-all.

    Cycles are time-major, so at (L, t) earlier layers of cycle t have routed.
    self.cross[e] counts those earlier layers using e for this same token/cycle.
    Adding ALPHA*cross[e] to the decayed per-layer frequency rewards experts
    that are hot at this layer AND reused across layers of the same token.
    Tie-break is Today's tier LRU timestamp.
    """

    def __init__(self, S, T):
        self.c = {}                  # Today's arena decayed count
        self.tl = {}                 # Today's tier last-touch
        self.f = {}                  # per-layer decayed score
        self.cross = np.zeros(513)   # same-cycle earlier-layer reuse count
        self.last_t = -1

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.f.setdefault(L, np.zeros(513)); f *= DECAY
        if t != self.last_t:
            self.cross[:] = 0
            self.last_t = t
        a = np.asarray(sel, dtype=np.int32)
        f[a] += 1.0 + ALPHA * self.cross[a]
        self.cross[a] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        f = self.f.get(L)
        if f is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (f[e], self.tl.get((L, e), -1)))[:k]
