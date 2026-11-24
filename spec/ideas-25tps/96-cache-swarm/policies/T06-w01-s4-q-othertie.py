"""T06-w01-s4 quick variant: last touch by OTHER layers only (global minus own layer)."""
import numpy as np

MODE = "other_tie" # or "other_tie"


class Policy:
    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.by = {}     # e -> {L: last cycle layer L used e}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        by = self.by
        for e in sel:
            d = by.get(e)
            if d is None:
                by[e] = {L: t}
            else:
                d[L] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def tier_victims(self, L, t, cands, k):
        by, tl = self.by, self.tl

        def other(e):
            d = by.get(e)
            if not d:
                return -1
            return max((tt for l, tt in d.items() if l != L), default=-1)

        if MODE == "other":
            return sorted(cands, key=lambda e: (other(e), tl.get((L, e), -1)))[:k]
        return sorted(cands, key=lambda e: (tl.get((L, e), -1), other(e)))[:k]
