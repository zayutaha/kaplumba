class Policy:
    """Engine-cheap, dependency-free reimplementation of Today's ARENA behaviour.

    Today keeps a (513,) float64 decayed-count vector per layer:
        c = c * 0.5; c[sel] += 1
    arena victims are the k smallest decayed counts among candidates.

    This class stores ONLY the experts that have ever been selected, as
    Python floats (also IEEE-754 double), in a dict layer -> {expert: float}.
    Unseen experts stay at 0.0 in Today and are therefore omitted here; since
    arena candidates always come from previously-selected experts, this is
    score-equivalent. No numpy, zero imports.

    tier_keep / tier_victims are deliberately NOT defined, so the Mixed wrapper
    inherits Today's tier behaviour (keep all, tier-LRU eviction), exactly as
    baseline_copy.py does.
    """

    def __init__(self, S, T):
        self.c = {}

    def observe(self, L, t, sel, dec, stats):
        d = self.c.setdefault(L, {})
        for e in d:
            d[e] *= 0.5
        for e in sel:
            d[e] = d.get(e, 0.0) + 1.0

    def arena_victims(self, L, t, cands, k):
        d = self.c.get(L, {})
        return sorted(cands, key=lambda e: d.get(e, 0.0))[:k]
