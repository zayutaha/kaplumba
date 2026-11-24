import numpy as np

# ALPHA=0 must reproduce champion T02-w02-s2 exactly (72.54 full / quick).
ALPHA = 0.25
CAP = 1.0       # stats[1][sel] p99 ~= 0.59, max ~= 2.23 (MEASURED); trim the top tail
DECAY = 0.99

class Policy:
    """Champion time-weighted co-affinity tier eviction, with the ACTIVE QUERY
    weighted by routing mass (not the victims).

    fit() is byte-for-byte T02-w02-s2-co-time-weighted-fit (lambda 0.99).
    arena_victims()/tier_keep()/observe()'s count update are byte-for-byte Today.
    In tier_victims(): aff = sum_x act[x] * co[L][cand, x], where act is a small
    perturbation of the binary active set derived from the per-expert routing
    weight of the currently active experts. The perturbation is normalized by
    the ACTIVE-SET mean so mean(act) ~= 1 and ALPHA is the perturbation strength;
    a global 512-expert mean (~0.008, MEASURED) would saturate the [0,3] clip
    and erase the ordering signal. ALPHA=0 gives the champion exactly.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None
        self.marg = None
        self.cur = {}
        self.w = {}             # layer -> clipped routing-weight vector, or None

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = np.zeros((nl, 512, 512), dtype=np.float32)
        self.marg = np.zeros((nl, 512), dtype=np.float32)
        for L, cycles in train.items():
            co, mg = self.co[L], self.marg[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                w = DECAY ** (n - 1 - i)
                co[np.ix_(a, a)] += np.float32(w)
                mg[a] += np.float32(w)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        if isinstance(stats, np.ndarray) and stats.shape == (3, 512):
            self.w[L] = np.clip(np.asarray(stats[1], dtype=np.float32), 0.0, CAP)
        else:
            self.w[L] = None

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
        cm = self.co[L][a][:, x]
        wvec = self.w.get(L)
        if ALPHA == 0.0 or wvec is None or wvec.shape != (512,):
            aff = cm.sum(axis=1)
        else:
            ww = wvec[x]
            mu = float(ww.mean()) if ww.size else 0.0
            act = np.clip(1.0 + ALPHA * (ww / max(mu, 1e-6) - 1.0), 0.0, 3.0)
            aff = (cm * act[None, :]).sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
