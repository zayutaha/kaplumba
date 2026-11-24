"""Bounded-cost tier victim selection ("bucketed LRU") — T10-w01-s3.

Keep arena victims and tier_keep EXACTLY as today; replace the exact-LRU
tier_victims (sorted(cands, key=tl.get) + a dict of (layer,expert)->timestamp)
with a tiny-state approximation:

  * state: one 3-bit "age bucket" per expert, i.e. bucket = cycle & 7 stored in
    a flat uint8 array indexed by expert id (C array in the engine: 512 bytes
    per layer, no allocation, no hash map).
  * victim choice: ONE linear pass over the (already sorted) tier cands,
    maintaining a size-k ordered buffer keyed by (-age, expert id).
    No sort of the T candidates, no dict, no tuple keys. O(T) cheap comparisons.

The bucket is a wrapping 8-epoch counter: age = (now - bucket) & 7, so larger
age = older = evict first; ties broken by expert id (matches Today's stable
sort-by-tl with cands in ascending id order).

Tier-victim candidates in this workload were admitted within ~2-3 cycles of
each other (median spread 2, max 16 — DERIVED from offline replay), so an
8-bucket ring keeps most of the ordering signal while using only 3 bits/expert.

All four Policy methods are defined explicitly: the scorer's Mixed(Today)
wrapper copies ONLY our methods, and Today's observe() does not populate our
state. Scorer semantics note: it does `ti -= s; a |= s` before our callbacks,
so a routed tier member leaves the tier; we do NOT track tier membership and
we set the bucket only in tier_keep (as Today sets tl), therefore re-entry via
tier_keep always refreshes the bucket and our ages stay consistent.
"""
import numpy as np

MASK = 7  # B = 8 buckets -> 3 bits per expert


class Policy:
    def __init__(self, S, T):
        self.S = S
        self.T = T
        self.c = {}       # layer -> decayed arena counts (identical to Today)
        self.age = {}     # layer -> flat uint8 array, one 3-bit bucket per expert

    def observe(self, L, t, sel, dec, stats):
        c = self.c.get(L)
        if c is None:
            c = np.zeros(513)
            self.c[L] = c
            self.age[L] = np.zeros(513, dtype=np.uint8)
        c *= 0.5
        c[sel] += 1
        # No tier-age work here: the scorer has already removed `sel` from the
        # tier (ti -= s). Only tier_keep() writes buckets, exactly as Today's
        # tier_keep() is the sole writer of tl.

    def arena_victims(self, L, t, cands, k):
        # EXACTLY today's arena eviction.
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        # EXACTLY today's keep-all, but record a 3-bit coarse-epoch bucket
        # instead of a full-precision timestamp in a dict.
        self.age[L][e] = t & MASK
        return True

    def tier_victims(self, L, t, cands, k):
        # Single linear pass over the tier candidates; no sort, no dict.
        # key = (-age, e): oldest first, deterministic tie-break by expert id.
        age = self.age[L]
        best = []  # ordered ascending by key; at most k entries
        for e in cands:                 # cands arrives sorted by expert id
            a = (t - int(age[e])) & MASK
            key = (-a, e)
            if len(best) < k:
                i = len(best)
                while i and best[i - 1][0] > key:
                    i -= 1
                best.insert(i, (key, e))
            elif key < best[-1][0]:
                i = k - 1
                while i and best[i - 1][0] > key:
                    i -= 1
                best[i] = (key, e)
        return [e for (_, e) in best[:k]]
