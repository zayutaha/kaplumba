"""T03-w03-s5 -- pooled learned reuse hazard + PER-LAYER RANK-calibrated tier admission.

fit(train):
  * build per-layer 0.99-decayed co-selection matrices exactly as T08-w01-s4-decay99.py;
  * train ONE pooled logistic classifier P(reuse of an evictee within H=12 cycles) on
    eviction samples collected from ALL 48 layers together (features: layer index,
    log1p(co-affinity to current selection), Today's 0.5-decayed count, log1p(age),
    lifetime frequency / t, used-now). Labels come only from cycles of `train`;
  * calibrate, for each layer L, the cutoff q_L = (1-ADMIT_FRAC) quantile of the
    predicted-P distribution over that layer's TRAINING eviction samples.  This is a
    relative (rank) gate, replacing a32's inert absolute threshold.

Online: arena eviction is byte-for-byte Today (lowest c05); an arena evictee is admitted
to the tier iff P >= q_L; tier victims are the lowest RAW decay99 co-affinity (exactly
T08-w01-s4-decay99.py), LRU tie-break.  Thus only the ADMISSION lever is changed.

ADMIT_FRAC = 1.0 makes the gate inert and must reproduce 72.54 (decay99).

All five methods are defined locally (Mixed wrapper safe). Memoized by train signature.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DECAY = 0.99
H = 12
ARENA_S = 40
ADMIT_FRAC = 0.25
NF = 6
ZERO_SEL = np.empty(0, dtype=np.int32)
_CACHE = {}


def _cut_of(cycles):
    d = [i for i, c in enumerate(cycles) if c[1]]
    return d[len(d) // 2] if d else 0


def _sig(train):
    n = sum(len(v) for v in train.values())
    ns = sum(sum(len(s) for s, _, _ in v) for v in train.values())
    cs = sum(e for v in train.values() for s, _, _ in v for e in s)
    # cheap order-sensitive checksums to distinguish sc1/sc1-half/sc2-half
    h = 0
    for L in sorted(k for k in train if isinstance(k, int)):
        v = train[L]
        for s, _, _ in (v[0], v[-1], v[len(v) // 2]) if v else ():
            for e in s:
                h = (h * 31 + e + L + 1) % 1000000007
    return (n, ns, cs, h)


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.co = None
        self.mu = self.sd = self.coef = self.b = None
        self.q = {}
        # online state
        self.c = {}
        self.tl = {}
        self.cur = {}
        self.last = {}
        self.total = {}

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        sig = _sig(train)
        if sig in _CACHE:
            self.co, self.mu, self.sd, self.coef, self.b, pq = _CACHE[sig]
            self.q = {L: float(np.quantile(p, 1.0 - ADMIT_FRAC)) if ADMIT_FRAC < 1.0 else -1e9
                      for L, p in pq.items()}
            return

        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            self.q = {}
            _CACHE[sig] = (None, None, None, None, None, {})
            return
        nl = max(layers) + 1
        co = np.zeros((nl, 512, 512), dtype=np.float32)
        for L, cycles in train.items():
            m = co[L]
            n = len(cycles)
            for i, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                m[np.ix_(a, a)] += DECAY ** (n - 1 - i)

        # future reuse distance inside the supplied TRAINING cycles only
        nxt_all = {}
        BIG = 10 ** 6
        for L, cycles in train.items():
            n = len(cycles)
            nx = np.empty((n, 512), dtype=np.int32)
            seen = np.full(512, n + BIG, dtype=np.int32)
            for t in range(n - 1, -1, -1):
                nx[t] = np.minimum(seen - t, BIG)
                for e in cycles[t][0]:
                    seen[e] = t
            nxt_all[L] = nx

        rows, labels, lay = [], [], []
        for L in layers:
            cycles = train[L]
            cut = _cut_of(cycles)
            last = np.full(512, -10 ** 6, dtype=float)
            total = np.zeros(512, dtype=float)
            c05 = np.zeros(513, dtype=float)
            arena = set()
            for t, (sel, dec, stats) in enumerate(cycles):
                a = np.asarray(sel, dtype=np.int32)
                age0 = t - last
                last[sel] = t
                total[sel] += 1
                c05 *= 0.5
                c05[sel] += 1
                arena.update(sel)
                if len(arena) > ARENA_S:
                    cands = sorted(arena - set(sel))
                    k = min(len(arena) - ARENA_S, len(cands))
                    if k:
                        ca = np.asarray(cands, dtype=np.int32)
                        victims = ca[np.argsort(c05[ca], kind='stable')[:k]]
                        arena.difference_update(victims.tolist())
                        if dec and t < cut and len(a):
                            aff = co[L][victims][:, a].sum(axis=1)
                            age = np.minimum(t - last[victims], 1000.0)
                            recent = age < 200.0
                            for j, e in enumerate(victims):
                                if not recent[j]:
                                    continue
                                rows.append((float(L), float(np.log1p(aff[j])),
                                             float(c05[e]), float(np.log1p(age[j])),
                                             float(total[e] / (t + 1.0)),
                                             1.0 if age[j] == 0.0 else 0.0))
                                labels.append(1 if nxt_all[L][t][e] <= H else 0)
                                lay.append(L)
                elif dec and t < cut:
                    # no evictions this cycle (arena not full yet)
                    pass

        if not rows:
            self.q = {}
            _CACHE[sig] = (co, None, None, None, None, {})
            return
        X = np.asarray(rows, dtype=float)
        y = np.asarray(labels, dtype=int)
        lay = np.asarray(lay, dtype=int)
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(X), y)
        mu, sd = sc.mean_, sc.scale_
        coef, b = lr.coef_[0], float(lr.intercept_[0])
        p = 1.0 / (1.0 + np.exp(-np.clip((X - mu) / sd @ coef + b, -30.0, 30.0)))
        pq = {int(L): p[lay == L] for L in np.unique(lay)}
        self.co, self.mu, self.sd, self.coef, self.b = co, mu, sd, coef, b
        self.q = {L: float(np.quantile(v, 1.0 - ADMIT_FRAC)) if ADMIT_FRAC < 1.0 else -1e9
                  for L, v in pq.items()}
        _CACHE[sig] = (co, mu, sd, coef, b, pq)

    # -------------------------------------------------------------- observe
    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        if L not in self.last:
            self.last[L] = np.full(512, -10 ** 6, dtype=float)
            self.total[L] = np.zeros(512, dtype=float)
        self.last[L][sel] = t
        self.total[L][sel] += 1
        self.cur[L] = np.asarray(sel, dtype=np.int32)

    # --------------------------------------------------- arena: Today's rule
    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    # -------------------------------------------- learned probability, online
    def _p(self, L, t, e):
        if self.co is None or self.mu is None or L >= len(self.co):
            return 1.0
        x = self.cur.get(L, ZERO_SEL)
        aff = float(self.co[L][e][x].sum()) if len(x) else 0.0
        age = float(min(t - self.last[L][e], 1000.0))
        vec = np.array([float(L), np.log1p(aff), float(self.c[L][e]), np.log1p(age),
                        float(self.total[L][e] / (t + 1.0)), 1.0 if age == 0.0 else 0.0])
        z = float(((vec - self.mu) / self.sd) @ self.coef + self.b)
        return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))

    def tier_keep(self, L, t, e):
        ok = self._p(L, t, e) >= self.q.get(L, -1e9)
        if ok:
            self.tl[(L, e)] = t
        return bool(ok)

    # --------------------------------- tier victims: RAW decay99 co-affinity
    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
