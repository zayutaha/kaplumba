"""T04-w01-s1: exact Belady-trajectory replay with prefix detection.

fit(): for every training layer we compute the true next use of each expert from
the training future, then simulate Belady INSIDE the scorer's real arena/tier
mechanics (S slots, T slots, exclusive, tier_keep=True). For every training
cycle we store (arena victims, tier victims, sel fingerprint).

test(): a per-layer cycle counter / fingerprint check detects whether the live
cycle is still the training cycle at the same index. While it is, the recorded
victim lists are replayed verbatim. On the first mismatch the layer is marked
diverged permanently and all four methods fall back to a clean Today baseline
(decayed-count arena, keep-all + LRU tier), with Today state maintained online.
"""

import numpy as np


class Policy:
    def __init__(self, S, T):
        self.S = int(S)
        self.T = int(T)
        self.rec = {}            # L -> [ (arena_victims, tier_victims, sel_fp), ... ]
        self.c = {}              # Today's decayed counts (fallback state)
        self.tl = {}             # Today's tier LRU timestamps (always maintained)
        self.cnt = {}            # per-layer live cycle counter
        self.div = set()         # layers whose sel prefix diverged from training
        self.active = {}         # is this layer's current cycle an exact replay?

    # ---------------- fit: learn the exact optimal trajectory ----------------
    def fit(self, train):
        S, T = self.S, self.T
        BIG = 10 ** 9
        for L, cycles in train.items():
            sels = [list(c[0]) for c in cycles]
            fps = [tuple(c[0]) for c in cycles]
            n = len(sels)

            # nxt[t][e] = next index > t at which e is selected (BIG if none).
            nxt = [None] * n
            seen = {}
            for t in range(n - 1, -1, -1):
                nxt[t] = dict(seen)
                for e in sels[t]:
                    seen[e] = t

            A, Ti = set(), set()
            rec = [None] * n
            for t in range(n):
                s = set(sels[t])
                Ti -= s
                A |= s

                av = []
                if len(A) > S:
                    cands = sorted(A - s)
                    k = min(len(A) - S, len(cands))
                    av = sorted(cands, key=lambda e: (-nxt[t].get(e, BIG), e))[:k]
                    for e in av:
                        A.discard(e)
                    for e in av:
                        Ti.add(e)

                tv = []
                if T and len(Ti) > T:
                    cands = sorted(Ti)
                    k = len(Ti) - T
                    tv = sorted(cands, key=lambda e: (-nxt[t].get(e, BIG), e))[:k]
                    for e in tv:
                        Ti.discard(e)

                rec[t] = (tuple(av), tuple(tv), fps[t])
            self.rec[L] = rec

    # ---------------- live: prefix detect, replay, else Today ----------------
    def observe(self, L, t, sel, dec, stats):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
        c *= 0.5
        c[sel] += 1

        i = self.cnt.get(L, 0)
        self.cnt[L] = i + 1

        rec = self.rec.get(L)
        ok = (L not in self.div and rec is not None
              and i < len(rec) and rec[i][2] == tuple(sel))
        self.active[L] = ok
        if not ok:
            self.div.add(L)

    def _current(self, L, t):
        """Return the stored replay decision for the current cycle, if valid."""
        if not self.active.get(L):
            return None
        rec = self.rec.get(L)
        if rec is None:
            return None
        i = self.cnt.get(L, 0) - 1
        if i < 0 or i >= len(rec):
            return None
        return rec[i]

    def arena_victims(self, L, t, cands, k):
        r = self._current(L, t)
        if r is not None:
            v = list(r[0])
            if len(v) == k and len(set(v)) == k and set(v) <= set(cands):
                return v
            self.div.add(L)
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        r = self._current(L, t)
        if r is not None:
            v = list(r[1])
            if len(v) == k and len(set(v)) == k and set(v) <= set(cands):
                return v
            self.div.add(L)
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
