import numpy as np
from collections import defaultdict

W = 2           # near-term horizon (cycles) in the hazard numerator (quick sweep optimum)
SMOOTH = 2.0    # smoothing constant added to the conditional-survival count

class Policy:
    """Per-(layer,expert) empirical reuse-interval HAZARD ranking for tier victims.

    fit(train) records, for each (L,e), the sorted list of inter-reuse gaps
    (cycle distances between consecutive selections of e inside layer L).

    observe() records the test-time cycle of last use per (L,e), while keeping
    Today's arena count update EXACTLY (c *= 0.5; c[sel] += 1).

    tier_victims() estimates, for each candidate e with age = t - last[(L,e)]:

        p_e = #{gaps g : age < g <= age+W} / (SMOOTH + #{gaps g : g > age})

    i.e. the empirical probability of reuse within the next W cycles GIVEN that
    the expert has already survived `age` cycles. The k candidates with LOWEST
    p_e (least likely to be reused soon) are evicted, with tier-LRU (self.tl)
    as tie-break. This is strictly per-(L,e) / per-layer -- never global.

    arena_victims, tier_keep and all arena bookkeeping are byte-identical to
    Today; only tier_victims (+ last-use bookkeeping) differs.
    """
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.gaps = {}   # (L,e) -> sorted np.int32 array of inter-reuse gaps
        self.last = {}   # L -> {e: last test cycle at which e was selected}

    def fit(self, train):
        for L, cycles in train.items():
            if not isinstance(L, int):
                continue
            lastseen = {}
            gl = defaultdict(list)
            for idx, (sel, dec, stats) in enumerate(cycles):
                for e in sel:
                    prev = lastseen.get(e)
                    if prev is not None:
                        gl[e].append(idx - prev)
                    lastseen[e] = idx
            for e, g in gl.items():
                if g:
                    self.gaps[(L, e)] = np.sort(np.asarray(g, dtype=np.int32))

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        last = self.last.setdefault(L, {})
        for e in sel:
            last[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        last = self.last.get(L, {})
        scored = []
        for e in cands:
            g = self.gaps.get((L, e))
            le = last.get(e)
            if g is None or len(g) == 0 or le is None:
                p = 0.0
            else:
                age = t - le
                if age < 0:
                    age = 0
                lo = int(np.searchsorted(g, age, side='right'))
                hi = int(np.searchsorted(g, age + W, side='right'))
                n_gt = len(g) - lo          # gaps > age (survived this long before)
                p = float(hi - lo) / (SMOOTH + n_gt)
            scored.append((p, self.tl.get((L, e), -1), e))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [e for _, _, e in scored[:k]]
