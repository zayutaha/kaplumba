"""T02-w01-s5: SECOND-CHANCE / MULTI-QUEUE tier eviction ordering.

Today evicts the tier resident with the oldest (arena->tier move) timestamp.
This policy keeps arena behaviour BYTE-FOR-BYTE identical to Today and changes
ONLY the order in which tier residents are chosen as victims:

  * SC  (CLOCK / second chance): a reference bit is set when observe() sees an
    expert that is currently a tier resident (a real tier hit).  Unreferenced
    residents are evicted first in LRU order; if k exceeds their number,
    referenced residents are evicted in LRU order and the survivors' bits are
    cleared -- they consumed their second chance and join the cold queue.

  * 2Q  (multi-queue): residents are split by a cumulative tier-hit counter:
    hot (>= HIT_THRESHOLD hits) vs cold.  Cold residents are evicted first in
    LRU order, hot ones only when the cold queue is empty.  Optionally hot
    survivors are demoted after surviving a round (DEMOTE=1).

  * SC-LR: like SC, but referenced residents are ordered by last reference
    time (recency of the demonstrated usefulness) instead of move time.

All variants keep self.tl[(L,e)] = t on every tier_keep (Today's bookkeeping)
and replicate Today's decayed-count arena eviction exactly.
"""
import numpy as np


class Policy:
    MODE = "2Q"            # SC | SC-LR | 2Q
    HIT_THRESHOLD = 1000000000      # 2Q: hits needed to enter the hot queue
    DEMOTE = 0             # 2Q: 1 -> hot survivors are demoted after a round

    def __init__(self, S, T):
        self.c = {}        # Today's decayed arena pick counts
        self.tl = {}       # Today's (layer, expert) -> arena->tier move time
        self.tier = {}     # mirror of the scorer's tier set, per layer
        self.hits = {}     # (layer, expert) -> cumulative tier-hit counter
        self.ref = {}      # (layer, expert) -> reference bit (SC modes)
        self.lastref = {}  # (layer, expert) -> time of last tier hit
        self.now = 0       # monotonic time-major observe counter

    def observe(self, L, t, sel, dec, stats):
        self.now += 1
        now = self.now
        # ---- EXACT Today arena bookkeeping (arena must not change) ----
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # ---- mirror the scorer's `ti -= s` and detect tier hits ----
        ti = self.tier.setdefault(L, set())
        for e in sel:
            if e in ti:
                key = (L, e)
                self.hits[key] = self.hits.get(key, 0) + 1
                self.ref[key] = 1
                self.lastref[key] = now
            ti.discard(e)

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        # Today's LRU bookkeeping, plus membership mirror.
        self.tl[(L, e)] = t
        self.tier.setdefault(L, set()).add(e)
        return True

    def tier_victims(self, L, t, cands, k):
        tl = self.tl
        mode = self.MODE
        if mode == "2Q":
            h = self.hits
            hot = [e for e in cands if h.get((L, e), 0) >= self.HIT_THRESHOLD]
            cold = [e for e in cands if h.get((L, e), 0) < self.HIT_THRESHOLD]
            v = sorted(cold, key=lambda e: tl.get((L, e), -1))[:k]
            if len(v) < k:
                v = v + sorted(hot, key=lambda e: tl.get((L, e), -1))[:k - len(v)]
            if self.DEMOTE:
                vs = set(v)
                for e in hot:
                    if e not in vs:
                        h[(L, e)] = self.HIT_THRESHOLD - 1
        else:
            r = self.ref
            refs = [e for e in cands if r.get((L, e), 0)]
            unrefs = [e for e in cands if not r.get((L, e), 0)]
            v = sorted(unrefs, key=lambda e: tl.get((L, e), -1))[:k]
            if len(v) < k:
                if mode == "SC-LR":
                    lr = self.lastref
                    rest = sorted(refs, key=lambda e: (lr.get((L, e), -1), tl.get((L, e), -1)))
                else:
                    rest = sorted(refs, key=lambda e: tl.get((L, e), -1))
                v = v + rest[:k - len(v)]
            # survivors with a set bit consumed their second chance
            vs = set(v)
            for e in refs:
                if e not in vs:
                    r[(L, e)] = 0
        self.tier[L].difference_update(v)
        return v
