import numpy as np

class Policy:
    """Online routing-stats admission gate for the OS-cache tier.

    Arena behaviour is EXACTLY Today's (decayed membership count, decay 0.5,
    evict lowest). Tier admission is gated on an EMA (alpha=0.2) of the decode
    routing pick count stats[0,e]: an arena evictee enters the tier only if it
    is an above-average contributor at its layer. Tier victim selection stays
    LRU. All four methods are local so no wrapper-state fallback occurs.

    Variant knob GATE_STAT: 0 = pick count (base mechanism), 1 = routing-weight
    sum stats[1]. A separate file with GATE_STAT=1 is scored as an extra row.
    """
    ALPHA = 0.2
    GATE_STAT = 0
    MIN_SEEN = 8

    def __init__(self, S, T):
        self.c = {}       # L -> decayed pick counts (Today arena), length 513
        self.tl = {}      # (L, e) -> last tier insertion time (Today LRU)
        self.pk = {}      # L -> EMA of stats[0] (picks over live rows)
        self.wt = {}      # L -> EMA of stats[1] (routing-weight sum)
        self.seen = {}    # L -> bool[512], experts observed at this layer

    def observe(self, L, t, sel, dec, stats):
        # ---- EXACT Today arena bookkeeping ----
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # ---- online routing-stat EMAs ----
        pk = self.pk.setdefault(L, np.zeros(512))
        wt = self.wt.setdefault(L, np.zeros(512))
        seen = self.seen.setdefault(L, np.zeros(512, dtype=bool))
        if dec and isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2:
            a = self.ALPHA
            pk *= (1.0 - a); pk += a * stats[0]
            wt *= (1.0 - a); wt += a * stats[1]
            seen[sel] = True

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        m = self.pk if self.GATE_STAT == 0 else self.wt
        v = m.get(L)
        if v is None:
            self.tl[(L, e)] = t
            return True
        seen = self.seen[L]
        n = int(seen.sum())
        if n >= self.MIN_SEEN:
            thr = float(v[seen].mean())
        else:
            # sparse layer history: pool all layers' seen experts (global mean)
            chunks = [m[LL][self.seen[LL]] for LL in m if self.seen[LL].any()]
            thr = float(np.concatenate(chunks).mean()) if chunks else 0.0
        if v[e] >= thr:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
