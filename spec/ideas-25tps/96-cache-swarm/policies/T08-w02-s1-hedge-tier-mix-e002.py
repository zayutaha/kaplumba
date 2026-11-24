import math
import numpy as np

# Online Hedge (regret-weighted) mixing of four tier-victim signals.
ETA = 0.02
FLOOR = 0.01
N_EXP = 4
DECAY = 0.95


def ranks(x):
    """Percentile ranks in [0, 1]; higher input value -> higher rank."""
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) / (n - 1)
    return r


class Policy:
    """Tier victims from four rank-normalized signals mixed with online Hedge weights.

        (a) forward transition demand  W[f, e] summed over current selected f
        (b) symmetric co-selection    CO[e, x] summed over current selected x
        (c) decayed usage frequency   f[e] updated in observe()
        (d) tier recency (LRU)        last touch time of e in the tier

    At each observe() the loss of expert j is 1 iff any candidate that expert
    alone would have evicted at the previous tier_victims() call for this layer
    is selected in the current cycle. Weights are multiplied by exp(-ETA*loss),
    normalized, floored at 0.01 and renormalized. Arena and tier_keep are
    byte-for-byte Today's behaviour.
    """

    def __init__(self, S, T):
        self.c = {}                 # today's arena decayed count (decay 0.5)
        self.tl = {}                # today's tier last-touch: tl[(L, e)] = t
        self.W = {}                 # layer -> forward transition counts
        self.CO = {}                # layer -> symmetric co-selection counts
        self.freq = {}              # layer -> decayed usage counts
        self.cur = {}               # layer -> current selected experts (np.int32)
        self.w = [1.0 / N_EXP] * N_EXP
        self.last_evict = {}        # layer -> [set of victims per expert]

    def fit(self, train):
        layers = [L for L in train if isinstance(L, int)]
        for L in layers:
            cycles = train[L]
            wmat = np.zeros((512, 512), dtype=np.float32)
            comat = np.zeros((512, 512), dtype=np.float32)
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                comat[np.ix_(a, a)] += 1.0
            for i in range(len(cycles) - 1):
                wmat[np.ix_(cycles[i][0], cycles[i + 1][0])] += 1.0
            self.W[L] = wmat
            self.CO[L] = comat

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (keeps arena_victims identical to baseline)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # signal (c): decayed long-run usage count
        f = self.freq.setdefault(L, np.zeros(513)); f *= DECAY; f[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

        # online regret from the victims each expert alone chose last time
        prev = self.last_evict.setdefault(L, [set() for _ in range(N_EXP)])
        curset = set(sel)
        raw = []
        for j in range(N_EXP):
            loss = 1 if (prev[j] & curset) else 0
            raw.append(self.w[j] * math.exp(-ETA * loss))
        z = sum(raw)
        if z > 0:
            w = [max(v / z, FLOOR) for v in raw]
            z = sum(w)
            self.w = [v / z for v in w]

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        n = len(cands)
        if not n:
            return []
        a = np.asarray(cands, dtype=np.int32)
        x = self.cur.get(L)
        W = self.W.get(L)
        CO = self.CO.get(L)
        f = self.freq.get(L)

        # Every signal is converted to percentile ranks over cands; higher = keep.
        # tl stores absolute touch times (Today's convention), so higher = more
        # recent = more worth keeping (equivalent to -(-t) with negative-time storage).
        r_lru = ranks(np.array([self.tl.get((L, e), -1) for e in cands], dtype=np.float64))
        r_fwd = (ranks(W[x][:, a].sum(axis=0))
                 if W is not None and x is not None and len(x) else None)
        r_co = (ranks(CO[a][:, x].sum(axis=1))
                if CO is not None and x is not None and len(x) else None)
        r_freq = ranks(f[a].astype(np.float64)) if f is not None else None
        rank_list = (r_fwd, r_co, r_freq, r_lru)

        # Remember what each expert ALONE would evict, for next observe()'s regret.
        self.last_evict[L] = []
        score = np.zeros(n, dtype=np.float64)
        for j, rj in enumerate(rank_list):
            if rj is None:
                self.last_evict[L].append(set())
                continue
            order = sorted(range(n), key=lambda i: (float(rj[i]),
                                                    self.tl.get((L, cands[i]), -1)))
            self.last_evict[L].append({cands[i] for i in order[:k]})
            score += self.w[j] * rj

        order = sorted(range(n), key=lambda i: (float(score[i]),
                                                self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
