import numpy as np

class Policy:
    """Tier eviction by DRAFT-WEIGHTED expert co-occurrence affinity.

    Identical to T02-w01-s4-cooccurrence.py except fit(): on dense decode
    training cycles (stats is np.ndarray[3,512]) a selected expert's edge
    weight is outer-strength(1+wsum-cycle-mean/mean) instead of 1; prefill/None cycles
    stay uniform. Arena = Today exactly, tier_keep = Today, tier_victims
    = lowest weighted affinity with current selected set, LRU tie-break.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.marg = None
        self.cur = {}

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], self.marg[L]
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape == (3, 512):
                    s = np.asarray(1.0 + (stats[1, a] - float(np.mean(stats[1, a]))) / max(float(np.mean(stats[1, a])), 1e-6), dtype=np.float32)
                else:
                    s = np.ones(len(a), dtype=np.float32)
                co[np.ix_(a, a)] += np.outer(s, s)
                mg[a] += 1.0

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
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
