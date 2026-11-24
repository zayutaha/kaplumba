import numpy as np

# ---- knobs (substituted per variant at generation time) ----
MODE = "__MODE__"        # F = per-layer decayed usage; AFF = co-affinity; RCNT = recent-use count
THETA = __THETA__        # gate threshold for F / AFF / RCNT
W = __W__                # recent window in layer-cycles (RCNT only)


class Policy:
    """Selective tier admission layered on T02's co-occurrence tier eviction.

    Arena eviction and arena state are byte-for-byte Today's (`c *= 0.5;
    c[sel] += 1`; lowest c first). Tier victims are ordered by raw co-selection
    affinity with the currently active experts (r95 a32 / T02-w01-s4, quick
    72.05). The ONLY change is `tier_keep`: an arena evictee is admitted to the
    tier only if a causal reuse proxy passes THETA. Rejected evictees never get
    a fresh `tl` timestamp (they are not inserted).
    """

    def __init__(self, S, T):
        self.c = {}                 # per-layer Today decayed-count (arena)
        self.tl = {}                # tier LRU timestamps
        self.co = None              # (L, 512, 512) f32 co-selection counts
        self.cur = {}               # L -> current active expert ids
        self.f = {}                 # L -> long-memory decayed usage (0.95)
        self.hist = {}              # L -> {expert: [recent layer-cycle indices]}
        self.admit = {}             # gate decisions for this arena-eviction batch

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

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1                                  # EXACT Today c-update
        self.cur[L] = np.asarray(sel, dtype=np.int32)
        f = self.f.setdefault(L, np.zeros(513))
        f *= 0.95
        f[sel] += 1
        h = self.hist.setdefault(L, {})
        for e in sel:
            if e in h:
                h[e].append(t)
            else:
                h[e] = [t]

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        v = sorted(cands, key=lambda e: c[e])[:k]
        self.admit = {e: self._pass(L, t, e) for e in v}
        return v

    def _pass(self, L, t, e):
        if MODE == "F":
            return bool(self.f.get(L, np.zeros(513))[e] >= THETA)
        if MODE == "AFF":
            co = self.co
            cur = self.cur.get(L)
            if co is None or cur is None or L >= len(co) or not len(cur):
                return True
            return bool(float(co[L][e][cur].sum()) >= THETA)
        if MODE == "RCNT":
            ts = self.hist.get(L, {}).get(e, ())
            n = 0
            for x in reversed(ts):
                if t - x > W:
                    break
                n += 1
                if n >= THETA:
                    return True
            return False
        return True

    def tier_keep(self, L, t, e):
        if not self.admit.get(e, True):
            return False
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        x = self.cur.get(L)
        if x is None or self.co is None or L >= len(self.co) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        a = np.asarray(cands, dtype=np.int32)
        aff = self.co[L][a][:, x].sum(axis=1)
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
