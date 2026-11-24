import numpy as np

class Policy:
    """Bagged / recency-weighted co-occurrence affinity tier eviction.

    fit(train) shards each layer's training cycles into K contiguous time blocks
    and fits one symmetric co-selection count matrix per shard (float32).
    Cycle i of n receives weight REC**(n-1-i) (REC=1.0 -> uniform). At
    tier_victims time each shard scores the candidates by raw co-selection
    affinity with the currently active experts; the K scores are converted to
    tie-aware percentile ranks over the candidate set and averaged, so shard
    size / weight scale cannot bias the combination. Victims are the k lowest
    mean-rank candidates, tie-broken by tier LRU. K=1, REC=1.0 reproduces the
    single-matrix raw-affinity policy (T02-w01-s4). Arena bookkeeping and
    tier_keep are byte-equivalent to Today / T02-w01-s4.
    """
    K = 4
    REC = 0.999

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.co = None          # list per layer: (K, 512, 512) float32 co-counts
        self.cur = {}           # layer -> np.int32 array of currently selected experts
        self.k = self.K
        self.rec = self.REC

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        self.co = [None] * nl
        K = self.k
        rec = self.rec
        for L, cycles in train.items():
            n = len(cycles)
            if not n:
                continue
            kk = min(K, n)
            if kk <= 0:
                continue
            if rec == 1.0:
                w = np.ones(n, dtype=np.float32)
            else:
                w = (float(rec) ** np.arange(n - 1, -1, -1, dtype=np.float64)).astype(np.float32)
            shards = np.zeros((kk, 512, 512), dtype=np.float32)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                s = (i * kk) // n
                shards[s][np.ix_(a, a)] += w[i]
            self.co[L] = shards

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
        if x is None or self.co is None or L >= len(self.co) or self.co[L] is None or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        m = len(cands)
        if m == 1:
            return list(cands[:k])
        sh = self.co[L]
        ranksum = np.zeros(m, dtype=np.float64)
        denom = float(m - 1)
        for s in range(sh.shape[0]):
            aff = sh[s][a][:, x].sum(axis=1)
            # tie-aware percentile rank: count strictly below / (m-1)
            r = np.searchsorted(np.sort(aff), aff, side="left")
            ranksum += r
        ranksum /= (denom * sh.shape[0])
        order = sorted(range(m), key=lambda i: (float(ranksum[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
