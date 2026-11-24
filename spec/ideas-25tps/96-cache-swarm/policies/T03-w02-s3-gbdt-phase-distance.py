"""T03-w02-s3 -- nonlinear tree model of next-use DISTANCE with cycle-phase features.

fit(train):
  For every layer, replay the training cycles and build per-(cycle, expert)
  features AFTER that cycle's counter updates:
    decayed counts (0.5 / 0.8 / 0.95), lifetime freq, age + log1p(age),
    used-now, routing stats (rows picking / routing-weight sum / row-0 pick)
    and their weight-decayed versions, layer index, AND cycle-phase features
    t mod 16, t mod 64, t mod 7.
  Label = log1p(min(cycles-to-next-use, 32)) measured from FUTURE TRAINING
  cycles only.  Samples come from the selected experts plus a small set of
  recently-seen (arena-resident) experts, so the model sees used_now=0 rows.
  A RandomForestRegressor (40 trees, depth 10) is fit on <=50k subsampled rows.

Online: the same features are recomputed each cycle; the predicted distance
drives BOTH levels:
  arena_victims = largest predicted distance (tie: Today's 0.5-decayed count),
  tier_keep     = keep iff predicted distance <= HORIZON_LOG (~16 cycles),
  tier_victims  = drop largest predicted distance (tie: tier LRU).
Falls back to Today if the model is unavailable.  All four methods are local,
so the scorer's Mixed wrapper never uses Today's unmaintained state.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

CAP = 32
NF = 18
N_TREES = 40
MAX_DEPTH = 10
MIN_LEAF = 20
MAX_ROWS = 50000
HORIZON_LOG = float(np.log1p(16.0))   # ~2.833 in log1p(cycles) units
RATES = (0.5, 0.8, 0.95)
WDEC = np.array([[0.5], [0.85]])

# The scorer fits the same training set once per (S,T) config.  Cache the model
# by a cheap signature so we train at most once per distinct trace slice.
_MODEL_CACHE = {}


def _sig(train):
    return (sum(len(v) for v in train.values()),
            sum(sum(len(s) for s, _d, _m in v) for v in train.values()),
            sum(sum(e for s, _d, _m in v for e in s) for v in train.values()),
            tuple((L, len(v)) for L, v in sorted(train.items()))[:4])


def _new_state():
    return dict(c05=np.zeros(512), c08=np.zeros(512), c095=np.zeros(512),
                last=np.full(512, -10000, dtype=np.int64), freq=np.zeros(512),
                now=np.zeros((3, 512)),
                wdec=np.zeros((2, 512)), nsel=0)


def _advance(st, sel, stats):
    """Update feature state with one cycle (sel is sorted unique)."""
    st['c05'] *= 0.5;   st['c05'][sel] += 1
    st['c08'] *= 0.8;   st['c08'][sel] += 1
    st['c095'] *= 0.95; st['c095'][sel] += 1
    st['last'][sel] = st['_t']
    st['freq'][sel] += 1
    st['wdec'] *= WDEC
    if isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[1] == 512:
        st['now'][:] = stats
        st['wdec'] += stats[1]
    else:
        st['now'][:] = 0.0
    st['nsel'] = len(sel)


def _features(L, t, ex, st):
    """Build (len(ex), NF) float32 features for experts `ex` at cycle t."""
    ex = np.asarray(ex, dtype=np.int64)
    last = st['last']
    age = np.minimum((t - last[ex]).astype(np.float64), 200.0)
    now = st['now']
    X = np.empty((len(ex), NF), dtype=np.float32)
    X[:, 0] = np.log1p(st['c05'][ex])
    X[:, 1] = np.log1p(st['c08'][ex])
    X[:, 2] = np.log1p(st['c095'][ex])
    X[:, 3] = np.log1p(st['freq'][ex])
    X[:, 4] = age
    X[:, 5] = np.log1p(np.maximum(age, 0.0))
    X[:, 6] = (age == 0).astype(np.float32)
    X[:, 7] = now[0, ex]
    X[:, 8] = np.log1p(np.maximum(now[1, ex], 0.0))
    X[:, 9] = now[2, ex]
    X[:, 10] = np.log1p(st['wdec'][0, ex])
    X[:, 11] = np.log1p(st['wdec'][1, ex])
    X[:, 12] = float(L) / 48.0
    X[:, 13] = (t % 16) / 16.0
    X[:, 14] = (t % 64) / 64.0
    X[:, 15] = (t % 7) / 7.0
    X[:, 16] = st['freq'][ex] / (t + 1.0)
    X[:, 17] = st['nsel'] / 16.0
    return X


def _fit_model(train):
    xs, ys = [], []
    rng = np.random.RandomState(0)
    for L, cycles in train.items():
        if not isinstance(L, int) or not cycles:
            continue
        n = len(cycles)
        # future next-use distance (capped) from training cycles only
        nxt = np.full((n, 512), CAP + 1, dtype=np.float32)
        seen = np.full(512, n + CAP, dtype=np.float64)
        for t in range(n - 1, -1, -1):
            nxt[t] = np.minimum(seen - t, CAP)
            seen[cycles[t][0]] = t
        st = _new_state()
        arena = set()
        for t, (sel, dec, stats) in enumerate(cycles):
            st['_t'] = t
            _advance(st, sel, stats)
            if not dec:
                continue
            s = set(sel)
            arena |= s
            # selected experts + up to 8 recently-seen arena residents
            recent = np.asarray(sorted(arena - s), dtype=np.int64)
            if len(recent):
                val = st['c05'][recent]
                take = min(8, len(recent))
                recent = recent[np.argsort(-val, kind='stable')[:take]]
            ex = np.concatenate([np.asarray(sel, dtype=np.int64), recent])
            X = _features(L, t, ex, st)
            y = np.log1p(nxt[t, ex])
            keep = np.isfinite(y) & (y <= np.log1p(CAP) + 1e-6)
            xs.append(X[keep]); ys.append(y[keep])
    if not xs:
        return None
    X = np.vstack(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    if len(y) > MAX_ROWS:
        idx = rng.choice(len(y), MAX_ROWS, replace=False)
        X, y = X[idx], y[idx]
    model = RandomForestRegressor(n_estimators=N_TREES, max_depth=MAX_DEPTH,
                                  min_samples_leaf=MIN_LEAF, max_features=0.8,
                                  random_state=0, n_jobs=1)
    model.fit(X, y)
    return model


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.model = None
        self.st = {}        # layer -> feature state
        self.c = {}         # Today's arena decayed count (0.5), length 513
        self.tl = {}        # tier LRU timestamps
        self._pred = {}     # layer -> predicted distance vector (512,)
        self._pred_key = {} # layer -> cycle t of cached prediction

    def fit(self, train):
        sig = _sig(train)
        if sig not in _MODEL_CACHE:
            try:
                _MODEL_CACHE[sig] = _fit_model(train)
            except Exception:
                _MODEL_CACHE[sig] = None
        self.model = _MODEL_CACHE[sig]

    def observe(self, L, t, sel, dec, stats):
        # Today's exact arena accounting
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        st = self.st.get(L)
        if st is None:
            st = self.st[L] = _new_state()
        st['_t'] = t
        _advance(st, sel, stats)

    def _dist(self, L, t):
        if self._pred_key.get(L) == t:
            return self._pred[L]
        if self.model is None or L not in self.st:
            d = None
        else:
            X = _features(L, t, np.arange(512), self.st[L])
            d = self.model.predict(X)
        self._pred[L] = d
        self._pred_key[L] = t
        return d

    def arena_victims(self, L, t, cands, k):
        d = self._dist(L, t)
        c = self.c[L]
        if d is None:
            return sorted(cands, key=lambda e: c[e])[:k]
        return sorted(cands, key=lambda e: (-float(d[e]), c[e], e))[:k]

    def tier_keep(self, L, t, e):
        d = self._dist(L, t)
        keep = True if d is None else bool(float(d[e]) <= HORIZON_LOG)
        if keep:
            self.tl[(L, e)] = t
        return keep

    def tier_victims(self, L, t, cands, k):
        d = self._dist(L, t)
        if d is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        return sorted(cands, key=lambda e: (-float(d[e]),
                                            self.tl.get((L, e), -1), e))[:k]
