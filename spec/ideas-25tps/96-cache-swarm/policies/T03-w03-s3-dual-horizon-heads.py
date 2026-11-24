"""T03-w03-s3: dual-horizon two-head learned model, co-occurrence tier anchor.

fit(train) trains TWO POOLED logistic heads on the same 6-dim feature vector:
  head_short: P(next use within H_SHORT = 4 cycles)
  head_long : P(next use within H_LONG  = 20 cycles)
Features (computed AFTER each cycle's state updates):
  [c05, c095, log1p(age), lifetime_freq/(t+1), used_now, log1p(co_affinity_to_sel)]
Samples = ALL arena residents of ALL decode cycles of the training half
(not just lfud0 evictees).  Standardized; models memoized by train signature.

Online:
  arena_victims = lowest p_short among candidates
  tier_keep     = admit evictee iff p_long >= THETA (THETA tuned on a validation
                  slice = last third of the training half, internal 2-tier sim)
  tier_victims  = RAW decay99 co-affinity, byte-equivalent to
                  policies/T08-w01-s4-decay99.py (tier-LRU tie-break).

ARENA_MODE = "learned" (default) or "c05" (control: Today's arena eviction).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

H_SHORT = 4
H_LONG = 20
DECAY = 0.99           # co matrix weighting, byte-equivalent to T08-w01-s4
ARENA_CAP = 40
CAP = 64               # next-use distance cap (> H_LONG)
ARENA_MODE = "learned" # control: "c05"


def _cut_of(cycles):
    d = [i for i, c in enumerate(cycles) if c[1]]
    return d[len(d) // 2] if d else 0


def _signature(train):
    parts = []
    for L in sorted(k for k in train if isinstance(k, int)):
        c = train[L]
        h = 0
        nsel = 0
        for sel, _dec, _stats in c:
            nsel += len(sel)
            for e in sel:
                h = (h * 1315423911 + e) & ((1 << 61) - 1)
        parts.append((L, len(c), nsel, h))
    return tuple(parts)


def _build_co(train):
    """Byte-equivalent to T08-w01-s4-decay99.py fit()."""
    layers = sorted(k for k in train if isinstance(k, int))
    if not layers:
        return None
    nl = max(layers) + 1
    co = np.zeros((nl, 512, 512), dtype=np.float32)
    for L, cycles in train.items():
        c = co[L]
        n = len(cycles)
        for i, (sel, _dec, _stats) in enumerate(cycles):
            a = np.asarray(sel, dtype=np.int32)
            c[np.ix_(a, a)] += DECAY ** (n - 1 - i)
    return co


def _feat(c05, c095, last, total, idx, t, co_L, sel):
    age = np.minimum(t - last[idx], 1000.0)
    aff = co_L[idx][:, sel].sum(axis=1) if len(sel) else np.zeros(len(idx))
    return np.column_stack([c05[idx], c095[idx], np.log1p(age),
                            total[idx] / (t + 1), (age == 0).astype(float),
                            np.log1p(aff)])


def _make_seqs(train, co):
    """Per-layer sample matrices and validation-slice score arrays."""
    seqs = {}
    for L, cycles in train.items():
        if L >= len(co):
            continue
        n = len(cycles)
        nxt = np.full((n, 512), CAP, dtype=float)
        seen = np.full(512, n + CAP, dtype=float)
        for t in range(n - 1, -1, -1):
            nxt[t] = np.minimum(seen - t, CAP)
            for e in cycles[t][0]:
                seen[e] = t
        val_from = (2 * n) // 3
        c05 = np.zeros(512); c095 = np.zeros(512)
        last = np.full(512, -1e6, dtype=float); total = np.zeros(512)
        arena = set()
        Xs, ys, yl = [], [], []
        fullX, sels = {}, {}
        for t, (sel, dec, _stats) in enumerate(cycles):
            if not dec:
                continue
            s = np.asarray(sel, dtype=int)
            c05 *= 0.5; c05[s] += 1
            c095 *= 0.95; c095[s] += 1
            last[s] = t; total[s] += 1
            arena.update(s)
            idx = np.array(sorted(arena), dtype=int)
            Xs.append(_feat(c05, c095, last, total, idx, t, co[L], s))
            ys.append((nxt[t, idx] <= H_SHORT).astype(int))
            yl.append((nxt[t, idx] <= H_LONG).astype(int))
            if t >= val_from:
                allidx = np.arange(512)
                fullX[t] = _feat(c05, c095, last, total, allidx, t, co[L], s)
                sels[t] = s
            if len(arena) > ARENA_CAP:
                arena = set(sorted(arena, key=lambda e: (-c05[e], e))[:ARENA_CAP])
        seqs[L] = (Xs, ys, yl, fullX, sels)
    return seqs


def _tune_theta(seqs, scaler, hs, hl, co, S=40, T=30):
    """Internal 2-tier sim on validation slice; theta = argmax hit rate."""
    P = {}
    for L, (_Xs, _ys, _yl, fullX, sels) in seqs.items():
        P[L] = {}
        for t, X in fullX.items():
            Z = scaler.transform(X)
            with np.errstate(all='ignore'):
                P[L][t] = (hs.predict_proba(Z)[:, 1], hl.predict_proba(Z)[:, 1], sels[t])
    best, bth = -1.0, 0.5
    for theta in np.arange(0.05, 1.0, 0.05):
        free = acc = 0
        arenas = {}; tiers = {}; tl = {}
        for L in sorted(seqs):
            arenas[L] = set(); tiers[L] = set()
        for t in sorted(set(t for L in seqs for t in P[L])):
            for L in sorted(seqs):
                if t not in P[L]:
                    continue
                ps, pl, sel = P[L][t]
                s = set(sel.tolist())
                free += len(s & arenas[L]) + len(s & tiers[L])
                acc += len(s)
                tiers[L] -= s
                arenas[L] |= s
                if len(arenas[L]) > S:
                    cands = sorted(arenas[L] - s)
                    k = len(arenas[L]) - S
                    v = sorted(cands, key=lambda e: (ps[e], e))[:k]
                    arenas[L].difference_update(v)
                    for e in v:
                        if pl[e] >= theta:
                            tiers[L].add(e)
                            tl[(L, e)] = t
                if len(tiers[L]) > T:
                    cands = sorted(tiers[L]); k = len(tiers[L]) - T
                    aff = co[L][:, sel].sum(axis=1)
                    order = sorted(range(len(cands)),
                                   key=lambda i: (float(aff[cands[i]]), tl.get((L, cands[i]), -1)))
                    tiers[L].difference_update({cands[i] for i in order[:k]})
        rate = free / max(1, acc)
        if rate > best:
            best, bth = rate, float(theta)
    return bth


class Policy:
    _CACHE = {}

    def __init__(self, S, T):
        self.S, self.T = S, T
        self.co = None
        self.scaler = None
        self.hs = None
        self.hl = None
        self.theta = 0.5
        self.state = {}
        self.cur = {}
        self.tl = {}
        self._scache = {}

    def fit(self, train):
        sig = _signature(train)
        cached = Policy._CACHE.get(sig)
        if cached is None:
            co = _build_co(train)
            if co is None:
                Policy._CACHE[sig] = (None, None, None, None, 0.5)
            else:
                seqs = _make_seqs(train, co)
                X = np.vstack([x for b in seqs.values() for x in b[0]])
                ys = np.concatenate([y for b in seqs.values() for y in b[1]])
                yl = np.concatenate([y for b in seqs.values() for y in b[2]])
                scaler = StandardScaler().fit(X)
                Z = scaler.transform(X)
                with np.errstate(all='ignore'):
                    hs = LogisticRegression(max_iter=200, C=1.0).fit(Z, ys)
                    hl = LogisticRegression(max_iter=200, C=1.0).fit(Z, yl)
                theta = _tune_theta(seqs, scaler, hs, hl, co, S=40, T=30)
                cached = (co, scaler, hs, hl, theta)
                Policy._CACHE[sig] = cached
            cached = Policy._CACHE[sig]
        self.co, self.scaler, self.hs, self.hl, self.theta = cached
        self.state = {}; self.cur = {}; self.tl = {}; self._scache = {}

    def observe(self, L, t, sel, dec, stats):
        st = self.state.get(L)
        if st is None:
            st = {'c05': np.zeros(512), 'c095': np.zeros(512),
                  'last': np.full(512, -1e6, dtype=float), 'total': np.zeros(512)}
            self.state[L] = st
        s = np.asarray(sel, dtype=int)
        st['c05'] *= 0.5; st['c05'][s] += 1
        st['c095'] *= 0.95; st['c095'][s] += 1
        st['last'][s] = t; st['total'][s] += 1
        self.cur[L] = s
        self._scache[(L, t)] = {}

    def _score(self, L, t, idx):
        cache = self._scache.setdefault((L, t), {})
        need = np.array([int(e) for e in idx if int(e) not in cache], dtype=int)
        if len(need):
            X = _feat(self.state[L]['c05'], self.state[L]['c095'],
                      self.state[L]['last'], self.state[L]['total'],
                      need, t, self.co[L], self.cur[L])
            Z = self.scaler.transform(X)
            with np.errstate(all='ignore'):
                ps = self.hs.predict_proba(Z)[:, 1]
                pl = self.hl.predict_proba(Z)[:, 1]
            for j, e in enumerate(need):
                cache[int(e)] = (float(ps[j]), float(pl[j]))
        return np.array([cache[int(e)] for e in idx], dtype=float)

    def arena_victims(self, L, t, cands, k):
        if ARENA_MODE == "c05":
            return sorted(cands, key=lambda e: (self.state[L]['c05'][e], e))[:k]
        p = self._score(L, t, np.asarray(cands, dtype=int))[:, 0]
        order = np.argsort(p, kind='stable')
        return [cands[i] for i in order[:k]]

    def tier_keep(self, L, t, e):
        if self.theta is None:
            self.tl[(L, e)] = t
            return True
        p = self._score(L, t, np.array([e], dtype=int))[0, 1]
        keep = bool(p >= self.theta)
        if keep:
            self.tl[(L, e)] = t
        return keep

    def tier_victims(self, L, t, cands, k):
        # Byte-equivalent to T08-w01-s4-decay99.py
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
