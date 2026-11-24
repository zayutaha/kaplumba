"""T06-w01-s4: global (all-layer) last-touch recency as a TIER eviction key.

In observe(L, t, sel, ...), last[e] is stamped to the current cycle t for every
expert used by ANY layer (observe is called for all layers, so the stamp is
always at least as fresh as per-layer information).

Arena eviction = Today's decayed-count(0.5) rule, replicated locally because
overriding observe() in the scorer's Mixed wrapper replaces Today's observe.
tier_keep = Today (keep all, stamp local arena->tier move time tl[(L,e)]).

Tier eviction ranks by a blend of the global last-touch stamp and Today's
frozen local tier timestamp:
    score(e) = (1 - W) * tl[(L,e)] + W * last[e]      (evict smallest)
W = 0 is exactly Today; W = 1 is pure global last-touch recency (T02-w01-s3).
MODE = 'tie' uses (tl, last) as a lexicographic key: cross-layer recency only
breaks ties among experts moved to the tier in the same cycle.
"""
import numpy as np

W = 0.02
MODE = "blend"


class Policy:
    def __init__(self, S, T):
        self.c = {}      # (layer -> Today's decayed counts), arena eviction
        self.tl = {}     # (L,e) -> cycle when e was moved arena->tier (Today)
        self.last = {}   # e -> most recent cycle in which e was used by ANY layer

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        last = self.last
        for e in sel:
            last[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        last, tl = self.last, self.tl
        if MODE == "tie":
            return sorted(cands, key=lambda e: (tl.get((L, e), -1), last.get(e, -1)))[:k]
        w = W
        if w == 0:
            return sorted(cands, key=lambda e: tl.get((L, e), -1))[:k]
        if w == 1:
            return sorted(cands, key=lambda e: (last.get(e, -1), tl.get((L, e), -1)))[:k]
        return sorted(cands, key=lambda e: (1.0 - w) * tl.get((L, e), -1) + w * last.get(e, -1))[:k]
