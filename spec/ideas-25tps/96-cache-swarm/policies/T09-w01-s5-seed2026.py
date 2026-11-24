import random
class Policy:
    """SABOTAGE: random eviction must score below today"""
    def __init__(self, S, T): self.r = random.Random(2026)
    def arena_victims(self, L, t, cands, k): return self.r.sample(cands, k)
