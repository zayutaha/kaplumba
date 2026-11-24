"""Frequency-gated tier admission ("one-hit-wonder filter").

Arena victim selection is byte-for-byte Today: decay the per-(layer, expert)
count by 0.5 every observe(), add 1 for this cycle's routed experts, evict the
lowest-count candidates.  The ONLY change is tier_keep(): an arena evictee is
admitted to the OS-cache tier only if its decayed count shows demonstrated
recent reuse (c[e] >= THRESH), instead of Today's keep-everything.

Why THRESH = 0.75 and not the "c[e] >= 1.5" sketch in the brief (DERIVED from
score2t.py:66-73): arena candidates are cands = a - s, i.e. experts NOT routed
at the current cycle t.  observe() at cycle t halves every count first, so for
any candidate c[e] = 0.5 * c_after(t-1) <= 0.5 * 2.0 = 1.0 (2.0 is the fixed
point of c <- 0.5*c + 1 under sustained routing).  A decayed count >= 1.5 is
therefore impossible for an eviction candidate and would disable the tier
entirely.  The reachable levels map cleanly to reuse:
  c = 0.5  -> routed exactly once in the last cycle (one-hit wonder)
  c = 0.75 -> routed in each of the last two cycles (>= 2 recent routings)
  c = 1.0  -> routed every cycle (steady hot)
Offline measurement on sc2 (cross test) confirms victim buckets
0.5:48%, 0.75:29%, 1.0:21%, with future-return probability rising
0.20 -> 0.25 -> 0.28 within t+1..t+2.  THRESH = 0.75 is thus the decayed-count
form of "at least ~2 recent routings" and drops only the one-hit long tail.

Engine feasibility (DERIVED): the engine already maintains the decayed count
per arena slot owner (LRFU/decayed frequency) for victim selection, so tier
admission needs NO new per-expert state.  tier_keep is one array read + compare
= O(1).  This matters because arena reads use F_NOCACHE and bypass the buffer
cache (ExpertStore.hpp:29-34, ExpertStore.cpp:297-303): an evicted expert is not
in the OS page cache for free, so keeping it requires a deliberate cached pread
/ F_RDADVISE placement -- a real per-eviction I/O cost.  Skipping one-shot
evictees avoids paying that cost for experts that never return.

All four methods are defined explicitly because Mixed(Today) copies only the
methods Policy defines; Today's observe/tier_keep would otherwise read an
unpopulated self.c / self.tl.
"""
import numpy as np

THRESH = 0.75  # minimum decayed count to admit an arena evictee to the tier


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}    # layer -> decayed count array (Today arena semantics)
        self.tl = {}   # (layer, expert) -> last tier-admission time (Today tier LRU)

    def observe(self, L, t, sel, dec, stats):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
        c *= 0.5
        c[sel] += 1

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        if self.c[L][e] >= THRESH:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
