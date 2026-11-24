import numpy as np
from sklearn.linear_model import LogisticRegression

np.seterr(all="ignore")   # lbfgs line-search transient overflow warnings are harmless

# T04-w01-s4: cross-layer same-cycle Belady imitation.
# fit(): for each target layer L, label expert e positive if e is selected at L
# within the next K cycles (short-horizon Belady label, TRAINING cycles only).
# Features available at (L,t): sums over earlier layers L'<L of their CURRENT
# cycle select-mask / pick-count / routing-weight / row-0 flag, plus layer id,
# plus LOCAL controls (Today's decayed count, last-use age, training frequency)
# so the imitator can reproduce the LRU backbone. One shared logistic model over
# all layers. tier_victims evicts the lowest predicted-future-use candidates;
# arena eviction and tier_keep remain byte-identical to Today.

K = 2
NS = 512
MAXSAMP = 100000
C_REG = 0.1


class Policy:
    def __init__(self, S, T):
        self.c = {}                    # Today's decayed arena counts
        self.tl = {}                   # tier LRU timestamps
        self.cur_t = -1
        self.agg = None                # running sum over layers already seen at this t
        self.agg_for_L = None          # snapshot: sum over layers < L at this t
        self.last = {}                 # layer -> {expert: last selection t}
        self.freq = None               # (nl, NS) training selection frequency
        self.model = None
        self.mu = None
        self.sd = None

    # ---------------- fit: Belady labels + strictly-available features -------
    def fit(self, train):
        layers = sorted(int(L) for L in train if isinstance(L, int))
        if not layers:
            return
        nl = max(layers) + 1
        maxlen = max(len(train[L]) for L in layers)
        sm = np.zeros((nl, maxlen, NS), dtype=np.float32)
        s0 = np.zeros((nl, maxlen, NS), dtype=np.float32)
        s1 = np.zeros((nl, maxlen, NS), dtype=np.float32)
        s2 = np.zeros((nl, maxlen, NS), dtype=np.float32)
        loc = np.zeros((nl, maxlen, NS), dtype=np.float32)
        age = np.full((nl, maxlen, NS), 128.0, dtype=np.float32)
        self.freq = np.zeros((nl, NS), dtype=np.float32)
        for L in layers:
            cyc = train[L]
            d = np.zeros(NS, dtype=np.float32)
            last = np.full(NS, -10000, dtype=np.int32)
            for t, (sel, dec, stats) in enumerate(cyc):
                a = np.asarray(sel, dtype=np.int32)
                d *= 0.5
                if len(a):
                    sm[L, t, a] = 1.0
                    d[a] += 1.0
                    last[a] = t
                    self.freq[L, a] += 1.0
                loc[L, t] = d
                age[L, t] = np.minimum(t - last, 128).astype(np.float32)
                if isinstance(stats, np.ndarray) and stats.shape == (3, NS):
                    s0[L, t] = stats[0]
                    s1[L, t] = stats[1]
                    s2[L, t] = stats[2]
            if cyc:
                self.freq[L] /= len(cyc)

        cs = np.zeros((maxlen, NS), dtype=np.float32)
        c0 = np.zeros((maxlen, NS), dtype=np.float32)
        c1 = np.zeros((maxlen, NS), dtype=np.float32)
        c2 = np.zeros((maxlen, NS), dtype=np.float32)
        Xs, ys = [], []
        for L in layers:
            cyc = train[L]
            n = len(cyc)
            fut = np.zeros((n, NS), dtype=np.float32)
            for t in range(n):
                for u in range(t + 1, min(n, t + 1 + K)):
                    a = np.asarray(cyc[u][0], dtype=np.int32)
                    if len(a):
                        fut[t, a] = 1.0
            # cs..c2 still contain only layers < L
            for t in range(n):
                cand = set()
                for u in (t - 1, t - 2, t - 3):
                    if u >= 0:
                        cand.update(cyc[u][0])
                cand.difference_update(cyc[t][0])
                if not cand:
                    continue
                e = np.asarray(sorted(cand), dtype=np.int32)
                Xs.append(np.column_stack((
                    cs[t, e], c0[t, e], np.log1p(c1[t, e]), c2[t, e],
                    np.full(len(e), L / 47.0, dtype=np.float32),
                    loc[L, t, e], np.log1p(age[L, t, e]), self.freq[L, e])))
                ys.append(fut[t, e])
            cs += sm[L]
            c0 += s0[L]
            c1 += s1[L]
            c2 += s2[L]

        if not Xs:
            return
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        if len(y) > MAXSAMP:
            idx = np.random.RandomState(0).choice(len(y), MAXSAMP, replace=False)
            X, y = X[idx], y[idx]
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-6] = 1.0
        self.model = LogisticRegression(C=C_REG, max_iter=200, solver="lbfgs")
        self.model.fit((X - self.mu) / self.sd, y)

    # ---------------- observe: time-major cross-layer prefix -----------------
    def observe(self, L, t, sel, dec, stats):
        if t != self.cur_t:
            self.cur_t = t
            self.agg = [np.zeros(NS, dtype=np.float32), np.zeros(NS, dtype=np.float32),
                        np.zeros(NS, dtype=np.float32), np.zeros(NS, dtype=np.float32)]
        # snapshot for this layer = signals of earlier layers at the SAME cycle t
        self.agg_for_L = tuple(x.copy() for x in self.agg)
        selm = np.zeros(NS, dtype=np.float32)
        a = np.asarray(sel, dtype=np.int32)
        if len(a):
            selm[a] = 1.0
        if isinstance(stats, np.ndarray) and stats.shape == (3, NS):
            r0, r1, r2 = stats[0], stats[1], stats[2]
        else:
            r0 = r1 = r2 = np.zeros(NS, dtype=np.float32)
        ag = self.agg
        ag[0] += selm
        ag[1] += r0
        ag[2] += r1
        ag[3] += r2
        # Today's arena state, unchanged
        c = self.c.setdefault(L, np.zeros(NS + 1))
        c *= 0.5
        c[sel] += 1
        last = self.last.setdefault(L, {})
        for x in sel:
            last[x] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        if self.model is None or self.agg_for_L is None or not cands:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        e = np.asarray(cands, dtype=np.int32)
        a0, a1, a2, a3 = self.agg_for_L
        last = self.last.get(L, {})
        age = np.array([np.log1p(min(t - last.get(int(x), -10000), 128)) for x in e],
                       dtype=np.float32)
        fr = self.freq[L, e] if self.freq is not None and 0 <= L < len(self.freq) else 0.0
        X = np.column_stack((a0[e], a1[e], np.log1p(a2[e]), a3[e],
                             np.full(len(e), L / 47.0, dtype=np.float32),
                             self.c[L][e], age, fr))
        p = self.model.decision_function((X - self.mu) / self.sd)
        order = sorted(range(len(cands)), key=lambda i: (float(p[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
