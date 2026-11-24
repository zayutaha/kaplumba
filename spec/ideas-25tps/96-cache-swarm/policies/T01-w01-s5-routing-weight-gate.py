import numpy as np

class Policy:
    """Variant of T01-w01-s5: same online EMA admission gate, but threshold on
    stats[1] (routing-weight sum) instead of stats[0] (pick count). scored as
    an extra row only; verdict of the experiment rests on the pick-count run.
    """
    ALPHA = 0.2
    GATE_STAT = 1
    MIN_SEEN = 8

    def __init__(self, S, T):
        self.c = {}
        self.tl = {}
        self.pk = {}
        self.wt = {}
        self.seen = {}

    def observe(self, L, t, sel, dec, stats):
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        pk = self.pk.setdefault(L, np.zeros(512))
        wt = self.wt.setdefault(L, np.zeros(512))
        seen = self.seen.setdefault(L, np.zeros(512, dtype=bool))
        if dec and isinstance(stats, np.ndarray) and stats.ndim == 2 and stats.shape[0] >= 2:
            a = self.ALPHA
            pk *= (1.0 - a); pk += a * stats[0]
            wt *= (1.0 - a); wt += a * stats[1]
            seen[sel] = True

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        m = self.pk if self.GATE_STAT == 0 else self.wt
        v = m.get(L)
        if v is None:
            self.tl[(L, e)] = t
            return True
        seen = self.seen[L]
        if int(seen.sum()) >= self.MIN_SEEN:
            thr = float(v[seen].mean())
        else:
            chunks = [m[LL][self.seen[LL]] for LL in m if self.seen[LL].any()]
            thr = float(np.concatenate(chunks).mean()) if chunks else 0.0
        if v[e] >= thr:
            self.tl[(L, e)] = t
            return True
        return False

    def tier_victims(self, L, t, cands, k):
        return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
