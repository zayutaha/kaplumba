"""T02-w01-s5: MULTI-QUEUE (2Q) tier eviction ordered by a per-(layer,expert)
use counter -- a frequency-protected extension of strict LRU.

Today evicts the tier resident with the oldest arena->tier move timestamp.
Here the tier is split into two queues by a cumulative use counter (number of
times observe() has seen the expert at that layer):

  cold: uses <  THRESH  -> evicted first, in Today's LRU (tl) order
  hot : uses >= THRESH  -> evicted only if the cold queue cannot satisfy k,
                           again in Today's LRU order

A single recent arena->tier touch therefore no longer protects a one-hit
expert ahead of a repeatedly-used expert.  THRESH=19 was selected by a
--quick threshold sweep (see findings).

Arena eviction is EXACTLY Today's decayed-count (0.5) rule, replicated locally
because overriding observe() replaces Today's observe in the Mixed wrapper.
tier_keep is Today (keep all, self.tl[(L,e)] = t) plus a membership mirror.
Alternative SECOND-CHANCE/CLOCK variants (reference bit set on a tier hit,
unreferenced-first eviction with bit reset for survivors) were also measured
but were much weaker (+0.02 quick); see findings.
"""
import numpy as np


class Policy:
    THRESH = 19

    def __init__(self, S, T):
        self.c = {}       # Today's decayed arena pick counts
        self.tl = {}      # Today's (layer, expert) -> arena->tier move time
        self.tier = {}    # mirror of the scorer's tier membership, per layer
        self.uses = {}    # (layer, expert) -> cumulative use counter

    def observe(self, L, t, sel, dec, stats):
        # ---- EXACT Today arena bookkeeping (arena must not change) ----
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        # ---- use counter + mirror the scorer's `ti -= s` ----
        u = self.uses
        ti = self.tier.setdefault(L, set())
        for e in sel:
            key = (L, e)
            u[key] = u.get(key, 0) + 1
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
        u = self.uses
        tl = self.tl
        th = self.THRESH
        use = lambda e: u.get((L, e), 0)
        lru = lambda e: tl.get((L, e), -1)
        hot = [e for e in cands if use(e) >= th]
        cold = [e for e in cands if use(e) < th]
        v = sorted(cold, key=lru)[:k]
        if len(v) < k:
            v = v + sorted(hot, key=lru)[:k - len(v)]
        self.tier[L].difference_update(v)
        return v
