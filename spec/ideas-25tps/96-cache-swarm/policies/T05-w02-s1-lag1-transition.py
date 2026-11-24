import numpy as np

class Policy:
    """Tier eviction by DIRECTED time-lagged transition affinity.

    fit(train) iterates each layer's training cycle series in time order and
    accumulates trans[L][x, e] += 1 for every consecutive pair (sel_t, sel_{t+1})
    with x in sel_t and e in sel_{t+1}. This is a directed proxy for "e follows
    x" and hence for Belady's imminent next use.

    observe() keeps Today's arena state EXACTLY (c *= 0.5; c[sel] += 1) and also
    records the current cycle's selected set. arena_victims and tier_keep are
    byte-equivalent to Today. Only tier_victims changes: each candidate e is
    scored by sum(trans[L][x, e]) over the currently active experts x, and the k
    lowest-scoring candidates are evicted with tier-LRU as tie-break.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.trans = None          # (L, 512, 512) float32 directed transition counts
        self.cur = {}              # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.trans = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            tr = self.trans[L]
            prev = None
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                if not len(a):
                    prev = None
                    continue
                if prev is not None:
                    tr[np.ix_(prev, a)] += 1.0   # unique indices in both axes
                prev = a

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.trans is None or L >= len(self.trans) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.trans[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
