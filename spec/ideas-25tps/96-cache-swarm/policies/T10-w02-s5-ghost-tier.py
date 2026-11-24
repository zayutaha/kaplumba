from collections import deque
import numpy as np


class Policy:
    """ARC-style ghost protection for TIER VICTIMS (T10-w02-s5).

    Arena  : byte-for-byte Today (decayed count c[L] *= 0.5; c[L][sel] += 1;
             evict lowest c[e] among cands = a - s).
    Tier adm: keep ALL arena evictees, set tl[(L,e)] = t (Today). No gating
             (gating is a measured dead end: T10-w01-s1 -3.63, T07-w01-s5 -6.28,
             strict ghost admission -14.31).
    Ghost  : a bounded per-layer set of the T experts most recently evicted by
             our tier_victims (mirrors the engine ARC B1/B2 ghosts; GUESS).
    Tier victims: order candidates by
             (0 if e NOT in ghost[L] else 1, c[L][e], tl[(L,e)])
             and evict the k lowest -> non-ghosts go first; a recently
             tier-evicted expert is protected from immediate re-eviction.
             Each chosen victim is then added to ghost[L].

    All four methods are defined locally (Mixed(Today) rebinds them onto its
    wrapper), and all state is created lazily via setdefault so it lives on
    whichever instance the scorer calls.
    """

    def __init__(self, S, T):
        self.c = {}      # L -> decayed arena-count array (Today)
        self.tl = {}     # (L, e) -> last tier-insertion time (Today LRU)
        self.gdq = {}    # L -> deque(maxlen=T) of ghost experts (bounded)
        self.gset = {}   # L -> set of ghost experts (O(1) membership)
        self.T = T

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1
        self.gdq.setdefault(L, deque(maxlen=max(1, self.T)))
        self.gset.setdefault(L, set())

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        c = self.c[L]
        gs = self.gset.setdefault(L, set())
        # non-ghosts (0) evicted before ghosts (1); within a class, low decayed
        # count first (Today's frequency ordering), then oldest insertion time.
        v = sorted(cands, key=lambda e: (1 if e in gs else 0, c[e],
                                         self.tl.get((L, e), -1)))[:k]
        dq = self.gdq.setdefault(L, deque(maxlen=max(1, self.T)))
        for e in v:
            if e in gs:                      # keep deque entries unique
                dq.remove(e)
                gs.discard(e)
            if len(dq) >= dq.maxlen:         # bounded: drop oldest ghost
                gs.discard(dq.popleft())
            dq.append(e)
            gs.add(e)
        return v
