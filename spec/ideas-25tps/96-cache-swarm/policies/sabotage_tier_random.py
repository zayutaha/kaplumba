import random
class Policy:
    """SABOTAGE: random TIER eviction must score below today"""
    def __init__(self, S, T): self.r = random.Random(1)
    def tier_victims(self, L, t, cands, k): return self.r.sample(cands, k)
