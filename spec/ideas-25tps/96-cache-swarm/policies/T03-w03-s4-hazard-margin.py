import numpy as np
from sklearn.linear_model import LogisticRegression

# Joint learned hazard as a MARGIN-ONLY overlay on the decay99 co-occurrence policy.
# fit(): per-layer 0.99-decayed co matrix (identical to T08-w01-s4-decay99) + ONE
# pooled logistic P(reuse within H=8) on [co-affinity to current sel, c05,
# log1p(age), lifetime_freq/t].  Online rules of the control are kept intact;
# the hazard only reorders candidates whose primary score is tied/near-tied.
DECAY = 0.99
H = 8
EPS = 0.10                 # margin strength (quick screen: 0 / 0.1 / 0.3)
_NSAMP = 48                # training experts sampled per cycle (DERIVED: CPU cap)
_LOOKBACK = 32             # pool = experts seen in previous 32 cycles, minus current sel
_CACHE = {}                # module-level memo: one fit per distinct train fingerprint


class Policy:
    """Tier eviction by decayed co-affinity (control); learned hazard breaks only
    near-ties at both arena and tier.  All five methods defined locally."""

    def __init__(self, S, T):
        self.c = {}            # Today's 0.5-decayed count per layer
        self.tl = {}           # tier LRU timestamps
        self.co = None         # (L, 512, 512) float32 decay99 co counts
        self.cur = {}          # layer -> int32 array of selected experts
        self.last = {}         # layer -> last-seen cycle per expert
        self.freq = {}         # layer -> lifetime selection count per expert
        self.mu = self.sg = self.w = self.b = None

    # ---------------------------------------------------------------- fit ----
    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        # fingerprint distinguishes sc1/sc2 train halves (length alone does not)
        fp = hash(tuple((L, len(train[L]), tuple(train[L][0][0][:8]),
                         tuple(train[L][-1][0][:8])) for L in layers))
        key = (nl, fp)
        got = _CACHE.get(key)
        if got is None:
            co = np.zeros((nl, 512, 512), dtype=np.float32)
            for L, cycles in train.items():
                m = co[L]
                n = len(cycles)
                for i, (sel, dec, stats) in enumerate(cycles):
                    a = np.asarray(sel, dtype=np.int32)
                    m[np.ix_(a, a)] += DECAY ** (n - 1 - i)

            Xs, ys = [], []
            for L, cycles in train.items():
                n = len(cycles)
                if n <= H + 4:
                    continue
                c = np.zeros(513)
                last = np.full(513, -1000000, dtype=np.int64)
                freq = np.zeros(513, dtype=np.float32)
                for t, (sel, dec, stats) in enumerate(cycles):
                    a = np.asarray(sel, dtype=np.int32)
                    c *= 0.5
                    c[a] += 1.0
                    if t < 4 or t > n - H - 1:
                        last[a] = t
                        freq[a] += 1
                        continue
                    pool = set()
                    for u in range(max(0, t - _LOOKBACK), t):
                        pool.update(cycles[u][0])
                    pool.difference_update(sel)
                    if not pool:
                        last[a] = t
                        freq[a] += 1
                        continue
                    p = np.asarray(sorted(pool), dtype=np.int32)
                    if len(p) > _NSAMP:
                        rng = np.random.RandomState(1234 + L * 1000 + t)
                        p = rng.choice(p, _NSAMP, replace=False).astype(np.int32)
                    aff = co[L][p][:, a].sum(axis=1)
                    age = np.minimum(t - last[p], 1000000).astype(np.float64)
                    F = np.column_stack([aff, c[p], np.log1p(age),
                                         freq[p] / max(1, t + 1)]).astype(np.float64)
                    Xs.append(F)
                    fut = set()
                    for u in range(t + 1, min(n, t + H + 1)):
                        fut.update(cycles[u][0])
                    ys.append(np.isin(p, np.asarray(sorted(fut), dtype=np.int32)).astype(np.int32))
                    last[a] = t
                    freq[a] += 1

            X = np.concatenate(Xs)
            y = np.concatenate(ys)
            mu = X.mean(axis=0)
            sg = X.std(axis=0) + 1e-6
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
            lr.fit((X - mu) / sg, y)
            got = (co, mu, sg, lr.coef_[0].astype(np.float64), float(lr.intercept_[0]))
            _CACHE[key] = got
        self.co, self.mu, self.sg, self.w, self.b = got

    # ------------------------------------------------------------- helpers ---
    def _proba(self, L, t, a, x):
        aff = self.co[L][a][:, x].sum(axis=1)
        la = self.last[L]
        fr = self.freq[L]
        c = self.c[L]
        age = np.minimum(t - la[a], 1000000).astype(np.float64)
        F = np.column_stack([aff, c[a], np.log1p(age),
                             fr[a] / max(1, t + 1)]).astype(np.float64)
        z = (F - self.mu) / self.sg
        z = z @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    @staticmethod
    def _rank_asc(P):
        """Fractional rank in [0,1]: 0 = lowest predicted reuse (most evictable)."""
        n = len(P)
        order = np.argsort(P, kind="mergesort")
        r = np.empty(n, dtype=np.float64)
        r[order] = np.arange(n, dtype=np.float64) / max(1, n - 1)
        return r

    # -------------------------------------------------------------- online ---
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        la = self.last.setdefault(L, np.full(513, -1000000, dtype=np.int64))
        fr = self.freq.setdefault(L, np.zeros(513, dtype=np.float32))
        la[sel] = t
        fr[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        if EPS == 0.0 or self.w is None or self.co is None or L >= len(self.co):
            return sorted(cands, key=lambda e: c[e])[:k]
        x = self.cur.get(L)
        if x is None or not len(cands):
            return sorted(cands, key=lambda e: c[e])[:k]
        a = np.asarray(cands, dtype=np.int32)
        prank = self._rank_asc(self._proba(L, t, a, x))
        # c05 - EPS*rank_P(P descending)  ==  c05 + EPS*rank_asc(P) up to a constant:
        # low predicted reuse -> lower score -> evicted first; only breaks close c05.
        keys = [(float(c[e]) + EPS * prank[i], e) for i, e in enumerate(cands)]
        keys.sort()
        return [e for _, e in keys[:k]]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)),
                       key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        if EPS == 0.0 or self.w is None:
            return [cands[i] for i in order[:k]]
        arank = np.empty(len(cands), dtype=np.float64)
        for r, i in enumerate(order):
            arank[i] = r / max(1, len(cands) - 1)
        prank = self._rank_asc(self._proba(L, t, a, x))
        score = [arank[i] + EPS * prank[i] for i in range(len(cands))]
        order2 = sorted(range(len(cands)),
                        key=lambda i: (score[i], self.tl.get((L, cands[i]), -1), cands[i]))
        return [cands[i] for i in order2[:k]]
