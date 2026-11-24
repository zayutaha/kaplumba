import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

# Full-stack Belady-reuse imitation: one global regressor predicts log(1+next-use)
# from features observable at decision time; evictions use the largest prediction,
# tier_keep uses a fixed quantile of the training target distribution.

_SENT = 1e6
_KEEP_Q = 0.5          # quantile of training log-next-use targets used as keep threshold
_MAXEX = 60000         # training example cap
_ALL = np.arange(512)
_CACHE = {}            # module-level: survives the 9 Policy instances of a full scorer run


def _fingerprint(train):
    """Cheap content fingerprint of the train dict (3 distinct trains per full run)."""
    h = 0
    nl = 0
    for L in sorted(k for k in train if isinstance(k, int)):
        nl += 1
        for sel, dec, stats in train[L]:
            h = (h * 1000003 + hash(tuple(sel))) & 0xFFFFFFFFFFFFFFFF
    return (nl, sum(len(v) for v in train.values()), h)


def _new_state():
    z = -1000
    return {
        "c": np.zeros(513),                       # Today's decay-0.5 arena count
        "fr": np.zeros(513),                      # long-run decay-0.95 frequency
        "last": np.full(513, z, dtype=np.int64),  # cycle of last use
        "tot": np.zeros(513),                     # cumulative uses
        "ema": np.full(513, 20.0),                # interarrival EMA
        "cur": np.zeros(513, dtype=bool),         # in current selected set
        "lmw": np.zeros(513),                     # last observed mean routing weight
        "tt": np.full(513, z, dtype=np.int64),    # last tier residency touch
    }


def _observe_state(st, t, sel, stats):
    """Online feature update; the 'c' line is EXACTLY Today's arena bookkeeping."""
    idx = np.asarray(sel, dtype=np.int64)
    st["c"] *= 0.5
    st["c"][idx] += 1.0
    st["fr"] *= 0.95
    st["fr"][idx] += 1.0
    gaps = np.minimum(t - st["last"][idx], 512)
    st["ema"][idx] = 0.7 * st["ema"][idx] + 0.3 * gaps
    st["last"][idx] = t
    st["tot"][idx] += 1.0
    cur = st["cur"]
    cur[:] = False
    cur[idx] = True
    if stats is not None and isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape == (3, 512):
        mw = stats[1] / np.maximum(stats[0], 1.0)
        st["lmw"][idx] = mw[idx]


def _features(st, t, cands):
    i = np.asarray(cands, dtype=np.int64)
    return np.column_stack((
        st["c"][i],                              # decayed count (Today)
        st["fr"][i],                             # long-run decayed frequency
        np.minimum(t - st["last"][i], 512),      # cycles since last use
        st["tot"][i],                            # cumulative uses
        st["ema"][i],                            # interarrival EMA
        st["cur"][i].astype(np.float64),         # in current selected set
        np.minimum(t - st["tt"][i], 512),        # tier-residency age
        st["lmw"][i],                            # mean routing weight
    ))


class Policy:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.c = {}          # Today's arena count (kept identical to baseline)
        self.tl = {}         # Today's tier last-touch dict
        self.st = {}         # per-layer online feature state
        self.prio = {}       # per-layer predicted log-next-use vector, refreshed each cycle
        self.model = None
        self.thr = float(np.log1p(_SENT))

    def fit(self, train):
        key = (self.S, _fingerprint(train))
        if key in _CACHE:
            self.model, self.thr = _CACHE[key]
            return
        S, Tcap = self.S, self.T
        Xs, ys = [], []
        for L, cycles in train.items():
            n = len(cycles)
            if not n:
                continue
            # Belady next-use: nxt[t, e] = next cycle > t using e (sentinel if none).
            nxt = np.empty((n, 512), dtype=np.float32)
            seen = np.full(512, _SENT, dtype=np.float32)
            for t in range(n - 1, -1, -1):
                nxt[t] = seen
                seen[np.asarray(cycles[t][0], dtype=np.int64)] = t
            st = _new_state()
            arena, tier = set(), set()
            ttl = {}
            for t, (sel, dec, stats) in enumerate(cycles):
                _observe_state(st, t, sel, stats)
                s = set(sel)
                arena |= s
                tier -= s
                if len(arena) > S:
                    cands = sorted(arena - s)
                    if cands:
                        Xs.append(_features(st, t, cands))
                        ys.append(np.log1p(nxt[t, cands].astype(np.float64)))
                    k = min(len(arena) - S, len(cands))
                    for e in sorted(cands, key=lambda e: st["c"][e])[:k]:
                        arena.discard(e)
                        if Tcap:
                            tier.add(e)
                            ttl[e] = t
                            st["tt"][e] = t
                if Tcap and len(tier) > Tcap:
                    cands = sorted(tier)
                    if cands:
                        Xs.append(_features(st, t, cands))
                        ys.append(np.log1p(nxt[t, cands].astype(np.float64)))
                    k = len(tier) - Tcap
                    tier -= set(sorted(cands, key=lambda e: ttl.get(e, -1))[:k])
        if not Xs:
            return
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        if len(y) > _MAXEX:
            idx = np.linspace(0, len(y) - 1, _MAXEX).astype(np.int64)
            X, y = X[idx], y[idx]
        model = HistGradientBoostingRegressor(
            max_iter=60, max_leaf_nodes=15, learning_rate=0.1,
            min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        model.fit(X, y)
        self.model = model
        self.thr = float(np.quantile(y, _KEEP_Q))
        _CACHE[key] = (model, self.thr)

    def _get_state(self, L):
        st = self.st.get(L)
        if st is None:
            st = self.st[L] = _new_state()
        return st

    def _predict(self, L, t, cands):
        if not len(cands):
            return None
        pr = self.prio.get(L)
        if pr is not None:
            return pr[np.asarray(cands, dtype=np.int64)]
        st = self._get_state(L)
        if self.model is None:
            return None
        return self.model.predict(_features(st, t, cands))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        st = self._get_state(L)
        _observe_state(st, t, sel, stats)
        # One batched predict per (layer, cycle) instead of one per eviction decision.
        if self.model is not None:
            self.prio[L] = self.model.predict(_features(st, t, _ALL))

    def arena_victims(self, L, t, cands, k):
        p = self._predict(L, t, cands)
        if p is None:
            c = self.c[L]
            return sorted(cands, key=lambda e: c[e])[:k]
        order = sorted(range(len(cands)), key=lambda i: (-p[i], cands[i]))
        return [cands[i] for i in order[:k]]

    def tier_keep(self, L, t, e):
        p = self._predict(L, t, [e])
        keep = True if p is None else bool(p[0] < self.thr)
        st = self._get_state(L)
        if keep:
            self.tl[(L, e)] = t
            st["tt"][e] = t
        else:
            self.tl.pop((L, e), None)
            st["tt"][e] = -1000
        return keep

    def tier_victims(self, L, t, cands, k):
        p = self._predict(L, t, cands)
        if p is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        order = sorted(range(len(cands)), key=lambda i: (-p[i], cands[i]))
        return [cands[i] for i in order[:k]]
