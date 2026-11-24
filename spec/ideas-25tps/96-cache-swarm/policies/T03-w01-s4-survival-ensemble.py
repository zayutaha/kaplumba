"""T03-w01-s4: multi-horizon survival ensemble for BOTH cache levels.

Fit: five binary logistic classifiers P(reuse within H), H = 2,4,8,16,32, on
spec-94 features collected from lfud0 arena evictions in the training half
(labels = next-use distance inside the training cycles only).  At decision time

    S(e) = sum_H (1 - p_H(e))        # expected number of horizons survived

Higher S => reuse predicted farther in the future => less valuable.
Arena evicts the k highest-S candidates; tier admits an arena evictee iff
S <= theta; tier evicts the k highest-S residents.  theta is chosen by a
small internal two-tier simulation on a validation slice of the training half.

All four methods are implemented locally because the official Mixed wrapper
copies the policy's observe() over Today's, so Today's state would otherwise
be stale.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HORIZONS = (2, 4, 8, 16, 32)
RATES = (0.5, 0.8, 0.95)
CAP = 64


def _cut_of(cycles):
    d = [i for i, c in enumerate(cycles) if c[1]]
    return d[len(d) // 2] if d else 0


def _feature_seq(L, cycles):
    """Per-cycle spec-94 features (512 x 15), next-use distance, selected ids."""
    n = len(cycles)
    last = np.full(512, -1e6, dtype=float)
    cnt = np.zeros((3, 512))
    total = np.zeros(512)
    nxt = np.full((n, 512), CAP, dtype=float)
    seen = np.full(512, n + CAP, dtype=float)
    for t in range(n - 1, -1, -1):
        nxt[t] = np.minimum(seen - t, CAP)
        for e in cycles[t][0]:
            seen[e] = t
    wdec = np.zeros((2, 512))
    now = np.zeros((3, 512))
    dec_rate = np.array([[0.5], [0.85]])
    out = []
    for t, (sel, dec, sm) in enumerate(cycles):
        wdec *= dec_rate
        now = sm if (sm is not None and isinstance(sm, np.ndarray)) else np.zeros((3, 512))
        wdec += now[1]
        for i, a in enumerate(RATES):
            cnt[i] *= a
        for e in sel:
            last[e] = t
            cnt[:, e] += 1
            total[e] += 1
        age = np.minimum(t - last, 1000)
        X = np.column_stack([age, np.log1p(age), total / (t + 1), cnt.T,
                             np.full(512, float(L)), (age == 0).astype(float),
                             now.T, wdec.T, np.zeros(512), np.zeros(512)])
        out.append((X, nxt[t], sel))
    return out


def _collect(seqs, slots=40):
    """Training samples from lfud0 arena evictions, one label vector per horizon."""
    Xs, ys = [], [[] for _ in HORIZONS]
    for seq in seqs.values():
        arena = set()
        for X, nx, sel in seq:
            arena.update(sel)
            if len(arena) > slots:
                cand = np.array(sorted(arena))
                val = X[cand, 3]
                keep = cand[np.argsort(-val, kind='stable')[:slots]]
                ev = np.setdiff1d(cand, keep)
                arena = set(keep.tolist())
                ev = ev[X[ev, 0] < 200]
                if len(ev):
                    Xs.append(X[ev])
                    for i, H in enumerate(HORIZONS):
                        ys[i].append((nx[ev] <= H).astype(int))
    if not Xs:
        return None, None
    return np.vstack(Xs), [np.concatenate(y) for y in ys]


def _survival(models, scales, X):
    Xs = scales[0].transform(X)
    P = np.column_stack([m.predict_proba(Xs)[:, 1] for m in models])
    return (1.0 - P).sum(axis=1)


def _tune_theta(seqs, models, scales, S=40, T=30):
    """Choose the admission threshold on a validation slice of the train half."""
    Pseq = {}
    for L, seq in seqs.items():
        Pseq[L] = [np.column_stack([m.predict_proba(sc.transform(X))[:, 1]
                                    for m, sc in zip(models, scales)])
                   for X, _nx, _sel in seq]
    Ls = sorted(seqs)
    n = max(len(s) for s in seqs.values())
    # validation = last third of the train-half cycles (seqs are already that half)
    val_from = {L: (2 * len(seqs[L])) // 3 for L in Ls}
    best, bth = -1.0, 1.5
    for theta in np.arange(0.25, 5.25, 0.25):
        free = acc = 0
        arenas = {L: set() for L in Ls}
        tiers = {L: set() for L in Ls}
        for t in range(n):
            for L in Ls:
                if t >= len(seqs[L]):
                    continue
                sel = seqs[L][t][2]
                s = set(sel)
                if t >= val_from[L]:
                    free += len(s & arenas[L]) + len(s & tiers[L])
                    acc += len(s)
                tiers[L] -= s
                arenas[L] |= s
                sc = (1.0 - Pseq[L][t]).sum(axis=1)
                if len(arenas[L]) > S:
                    cands = sorted(arenas[L] - s)
                    k = len(arenas[L]) - S
                    v = sorted(cands, key=lambda e: (-sc[e], e))[:k]
                    arenas[L].difference_update(v)
                    for e in v:
                        if sc[e] <= theta:
                            tiers[L].add(e)
                if len(tiers[L]) > T:
                    cands = sorted(tiers[L])
                    k = len(tiers[L]) - T
                    v = sorted(cands, key=lambda e: (-sc[e], e))[:k]
                    tiers[L].difference_update(v)
        rate = free / max(1, acc)
        if rate > best:
            best, bth = rate, float(theta)
    return bth, best


class Policy:
    _CACHE = {}

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.models = None
        self.scales = None
        self.theta = 1.5
        self.state = {}
        self.tl = {}
        self._scache = None

    def fit(self, train):
        half = {L: c[:_cut_of(c)] for L, c in train.items()}
        fp = (len(half), tuple((L, len(c), sum(len(s) for s, _d, _m in c),
                                sum(e for s, _d, _m in c for e in s))
                               for L, c in sorted(half.items())))
        cached = Policy._CACHE.get(fp)
        if cached is None:
            seqs = {L: _feature_seq(L, half[L]) for L in half}
            X, ys = _collect(seqs, slots=40)
            if X is None:
                Policy._CACHE[fp] = (None, None, 1.5)
            else:
                sc = StandardScaler().fit(X)
                Xs = sc.transform(X)
                models = [LogisticRegression(max_iter=200, C=1.0).fit(Xs, y)
                          for y in ys]
                scales = [sc] * len(HORIZONS)
                theta, _val = _tune_theta(seqs, models, scales, S=40, T=30)
                Policy._CACHE[fp] = (models, scales, theta)
            cached = Policy._CACHE[fp]
        self.models, self.scales, self.theta = cached
        self.state = {}
        self.tl = {}
        self._scache = None

    def _features(self, L, t, cands):
        st = self.state[L]
        cands = np.asarray(cands, dtype=int)
        age = np.minimum(t - st['last'][cands], 1000)
        return np.column_stack([
            age, np.log1p(age), st['total'][cands] / (t + 1),
            st['cnt'][:, cands].T, np.full(len(cands), float(L)),
            (age == 0).astype(float), st['now'][:, cands].T,
            st['wdec'][:, cands].T, np.zeros(len(cands)), np.zeros(len(cands))])

    def _score(self, L, t):
        key = (L, t)
        if self._scache is not None and self._scache[0] == key:
            return self._scache[1]
        sc = self._features(L, t, np.arange(512))
        val = _survival(self.models, self.scales, sc)
        self._scache = (key, val)
        return val

    def observe(self, L, t, sel, dec, stats):
        st = self.state.get(L)
        if st is None:
            st = {'last': np.full(512, -1e6, dtype=float),
                  'cnt': np.zeros((3, 512)), 'total': np.zeros(512),
                  'now': np.zeros((3, 512)),
                  'wdec': np.zeros((2, 512))}
            self.state[L] = st
        st['cnt'] *= np.array(RATES)[:, None]
        st['cnt'][:, sel] += 1
        st['total'][sel] += 1
        st['last'][sel] = t
        st['wdec'] *= np.array([[0.5], [0.85]])
        if stats is not None and isinstance(stats, np.ndarray) and stats.ndim == 2:
            st['now'][:] = stats
            st['wdec'] += stats[1]
        else:
            st['now'][:] = 0.0
        self._scache = None

    def arena_victims(self, L, t, cands, k):
        sc = self._score(L, t)
        return sorted(cands, key=lambda e: (-sc[e], e))[:k]

    def tier_keep(self, L, t, e):
        sc = self._score(L, t)
        keep = bool(sc[e] <= self.theta)
        if keep:
            self.tl[(L, e)] = t
        return keep

    def tier_victims(self, L, t, cands, k):
        sc = self._score(L, t)
        tl = self.tl
        return sorted(cands, key=lambda e: (-sc[e], tl.get((L, e), -1), e))[:k]
