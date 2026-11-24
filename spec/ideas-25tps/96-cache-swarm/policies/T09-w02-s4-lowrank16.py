import numpy as np

# Rank of the truncated-SVD embedding of the per-layer co-selection matrix.
# Sweep by editing this single constant (8 / 16 / 32); official run uses 16.
D = 16


class Policy:
    """Engine-cheap low-rank compression of the co-occurrence winner.

    fit(train) builds the same per-layer (512,512) float32 co-selection matrix as
    T02-w01-s4, then replaces it with a rank-D truncated-SVD embedding

        embed[L] = U[:, :D] * sqrt(S[:D])          # shape (512, D)

    so that embed[L] @ embed[L].T ~= co[L] (co is symmetric). The full matrix is
    discarded. Memory per layer drops from 512*512 to 512*D floats (~1/32 at D=16).

    observe / arena_victims / tier_keep are byte-equivalent to Today/the winner.
    tier_victims scores candidate e by dot(embed[e], sum_x embed[x]) over the
    currently selected experts x -- the rank-D approximation of the winner's
    sum_x co[e, x] -- and evicts the k lowest scores with tier-LRU tie-break.
    """

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.embed = None       # list/np array (nl, 512, D) float32
        self.cur = {}           # layer -> np.int32 array of currently selected experts

    def fit(self, train):
        layers = sorted(k for k in train if isinstance(k, int))
        if not layers:
            return
        nl = max(layers) + 1
        embeds = np.zeros((nl, 512, D), dtype=np.float32)
        for L in range(nl):
            embeds[L] = 0.0
        for L, cycles in train.items():
            co = np.zeros((512, 512), dtype=np.float32)
            for sel, dec, stats in cycles:
                a = np.asarray(sel, dtype=np.int32)
                co[np.ix_(a, a)] += 1.0     # sel sorted unique -> indices unique
            # co is symmetric (co-selection counts); U ~= V, so a single
            # left-singleton embedding reconstructs it: embed @ embed.T ~= co.
            U, S, Vt = np.linalg.svd(co, full_matrices=False)
            embeds[L] = (U[:, :D] * np.sqrt(S[:D])).astype(np.float32)
            del co
        self.embed = embeds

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
        if x is None or self.embed is None or L >= len(self.embed) or not len(cands):
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        E = self.embed[L]
        q = E[x].sum(axis=0) if len(x) else np.zeros(E.shape[1], dtype=np.float32)
        a = np.asarray(cands, dtype=np.int32)
        aff = E[a] @ q
        order = sorted(range(len(cands)), key=lambda i: (float(aff[i]), self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
