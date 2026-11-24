import numpy as np

# Rank-normalized ensemble blend of two tier-eviction signals:
#   (a) co-occurrence affinity with the currently active experts (fit on train)
#   (b) decayed usage count (DECAY=0.95)
# ALPHA is the weight on affinity; (1-ALPHA) on decayed frequency.
ALPHA = 0.25
DECAY = 0.95


def _rank_norm(vals):
    """Min-max normalized ascending ranks within this candidate set, in [0, 1]."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    denom = float(n - 1) if n > 1 else 1.0
    for pos, i in enumerate(order):
        ranks[i] = pos / denom
    return ranks


class Policy:
    """Tier victims = lowest rank-normalized blend of affinity and decayed usage.

    Arena eviction is EXACTLY Today (decayed-count 0.5); tier_keep keeps all
    evictions and maintains self.tl for LRU tie-breaks, exactly like Today.
    """

    def __init__(self, S, T):
        self.c = {}        # Today's arena decayed count
        self.tl = {}       # Today's tier last-touch (LRU tie-break)
        self.freq = {}     # long-run decayed usage count for tier ordering
        self.co = None     # per-layer (512,512) float32 co-selection counts
        self.cur = {}      # per-layer current selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            co = self.co[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        f = self.freq.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        n = len(cands)
        if n <= k:
            return list(cands)
        f = self.freq.get(L)
        fr = _rank_norm([float(f[e]) for e in cands]) if f is not None else [0.0] * n
        x = self.cur.get(L)
        if x is not None and len(x) and self.co is not None and L < len(self.co):
            a = np.asarray(cands, dtype=np.int32)
            aff = self.co[L][a][:, x].sum(axis=1)
            ar = _rank_norm([float(v) for v in aff])
        else:
            ar = [0.0] * n
        score = [ALPHA * ar[i] + (1.0 - ALPHA) * fr[i] for i in range(n)]
        order = sorted(range(n), key=lambda i: (score[i], self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
