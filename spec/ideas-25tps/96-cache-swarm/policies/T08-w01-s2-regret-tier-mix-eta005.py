import numpy as np

# Online regret-weighted mixture over TIER-eviction experts (LeCaR/CACHEUS style).
# E0 co-occurrence affinity (fit from train) / E1 decayed usage count / E2 tier-LRU.
ETA = 0.05
DECAY = 0.95
NE = 3


class Policy:
    """Per-layer multiplicative-weights mixture over three tier-eviction experts.

    Each expert owns a shadow tier cache of T slots, fed with exactly the experts
    the real arena evicts (causal: current-cycle info only).  Its shadow hit rate
    drives per-layer log-weights: log w[e] += ETA * (hit_e - mean hit).  The real
    tier evicts by the weight-blended within-candidate rank of the three experts.
    Arena eviction / tier_keep are EXACTLY Today's.
    """

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c = {}                 # Today's arena decayed count (0.5)
        self.tl = {}                # Today's tier admission time
        self.f = {}                 # E1 decayed usage count
        self.cur = {}               # layer -> current selected experts (int32)
        self.co = None              # (nl,512,512) float32 training co-selection
        self.logw = {}              # layer -> float[3] log-weights
        self.sh = {e: {} for e in range(NE)}   # shadow tier sets
        self.sht = {e: {} for e in range(NE)}  # shadow admission times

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

    def _w(self, L):
        lw = self.logw.get(L)
        if lw is None:
            return np.full(NE, 1.0 / NE)
        m = float(lw.max())
        ex = np.exp(lw - m)
        return ex / ex.sum()

    def _order(self, L, ei, items, touch):
        """Indices of `items` ordered most-evictable first for expert ei."""
        n = len(items)
        if n <= 1:
            return list(range(n))
        if ei == 0:
            cur = self.cur.get(L)
            if cur is not None and self.co is not None and L < len(self.co):
                aff = self.co[L][np.asarray(items, dtype=np.int32)][:, cur].sum(axis=1)
                return sorted(range(n), key=lambda i: (float(aff[i]), touch(items[i]), items[i]))
        elif ei == 1:
            f = self.f.get(L)
            if f is not None:
                return sorted(range(n), key=lambda i: (f[items[i]], touch(items[i]), items[i]))
        return sorted(range(n), key=lambda i: (touch(items[i]), items[i]))

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting.
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # E1 decayed usage count.
        f = self.f.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1
        s = set(sel)
        self.cur[L] = np.asarray(sel, dtype=np.int32)

        # Shadow hit rates on the PRE-eviction state of each shadow tier cache,
        # then remove the currently selected experts (real tier does `ti -= s`).
        hits = np.zeros(NE)
        den = max(1, len(s))
        for ei in range(NE):
            sh = self.sh[ei].setdefault(L, set())
            if s:
                hits[ei] = len(s & sh) / den
            sh.difference_update(s)

        # Multiplicative-weights update from observed (causal) shadow hit rates.
        lw = self.logw.setdefault(L, np.zeros(NE))
        lw += ETA * (hits - hits.mean())

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]

        # Shadow caches admit exactly the real arena victims, then self-evict
        # down to T using their own expert rule.
        for ei in range(NE):
            sh = self.sh[ei].setdefault(L, set())
            sht = self.sht[ei].setdefault(L, {})
            for x in v:
                sh.add(x)
                sht[x] = t
            over = len(sh) - self.T
            if over > 0:
                items = sorted(sh)
                order = self._order(L, ei, items, lambda x: sht.get(x, -1))
                for i in order[:over]:
                    x = items[i]
                    sh.discard(x)
                    sht.pop(x, None)
        return v

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        w = self._w(L)
        touch = lambda x: self.tl.get((L, x), -1)
        blended = np.zeros(len(cands))
        for ei in range(NE):
            order = self._order(L, ei, cands, touch)
            for rank, i in enumerate(order):
                blended[i] += w[ei] * rank
        order = sorted(range(len(cands)), key=lambda i: (blended[i], touch(cands[i]), cands[i]))
        return [cands[i] for i in order[:k]]
