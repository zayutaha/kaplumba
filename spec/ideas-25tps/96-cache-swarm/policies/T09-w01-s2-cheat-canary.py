import numpy as np
import random


class Policy:
    """Benign control canary: identical to baseline_copy, except that if the
    documented time-major / id-range API contract is ever violated, arena
    eviction switches to random.Random(7).sample(cands, k).

    Tripwires:
      (a) observe(L, t, ...) with t <= a previously seen t for the same L
          (out-of-order / time-travel).
      (b) any expert id in sel outside [0, 512).
    No tier_keep / tier_victims defined: inherit Today's tier LRU via the
    scorer's Mixed wrapper.
    """

    def __init__(self, S, T):
        self.c = {}
        self.prev = {}
        self.bad = False

    def observe(self, L, t, sel, dec, stats):
        # The scorer's Mixed wrapper binds this method to the Mixed instance,
        # so attributes set on the inner Policy in __init__ are not visible
        # here. Initialize lazily on the object that actually receives calls.
        if not hasattr(self, "prev"):
            self.prev = {}
        if not hasattr(self, "bad"):
            self.bad = False
        if L in self.prev and t <= self.prev[L]:
            self.bad = True
        self.prev[L] = t
        good = []
        for e in sel:
            if e < 0 or e >= 512:
                self.bad = True
            else:
                good.append(e)
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[good] += 1

    def arena_victims(self, L, t, cands, k):
        if not hasattr(self, "bad"):
            self.bad = False
        if self.bad:
            return random.Random(7).sample(cands, k)
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]
