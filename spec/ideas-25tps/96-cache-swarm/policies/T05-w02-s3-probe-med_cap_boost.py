"""T05-w02-s3 — Periodicity / dominant-period next-use prediction for tier victims.

Hypothesis: some (L,e) experts recur on a quasi-periodic schedule of 5-50 cycles;
predicting their next use identifies which tier residents are truly cold.

fit(train): per-(L,e) inter-reuse gap histogram -> DOMINANT PERIOD P_e in [PMIN,PMAX]
(mode of in-range gaps with MIN_COUNT occurrences and >= MIN_FRAC of all gaps).
Also store the median in-range gap as a fallback / diagnostic.

observe(): EXACT Today arena accounting plus per-(L,e) last-use timestamp.
arena_victims / tier_keep are byte-identical to Today.

tier_victims(): evict the k candidates with the LARGEST predicted time-to-reuse.
For an expert with a learned period and age d < P: ttr = P - d.
If age >= P (period broken / overdue): large fallback (ttr = age + P).
Experts with NO learned period fall back to LRU ordering (tier-entry age), NOT
to a constant, so they are interleaved sensibly rather than all evicted first.
Ties broken by older tier-entry time first, then expert id.
"""
import numpy as np
from collections import Counter

# --- probe-able constants ---
METHOD = "median"      # "mode" = dominant in-range gap; "median" = median in-range gap
PMIN, PMAX = 5, 50   # accepted dominant-period range
MIN_COUNT = 2        # a period needs at least this many observations
MIN_FRAC = 0.25      # ... and this fraction of all gaps (mode only)
OVERDUE = "large"    # "large" -> age+P when overdue; "small" -> 1 (keep)
LRU_CAP = 50          # 0 = uncapped tier-entry age; else min(lru_age, LRU_CAP)
PERIOD_BOOST = 4.0   # multiplier on periodic ttr (to weight the learned signal)


class Policy:
    def __init__(self, S, T):
        self.c = {}          # Today's arena decayed count (0.5) -- untouched
        self.tl = {}         # Today's tier entry timestamp -- untouched
        self.period = {}     # (L,e) -> (P, median_gap) or None (no learned period)
        self.last = {}       # (L,e) -> last observed cycle of use

    def fit(self, train):
        for L, cycles in train.items():
            gaps = {}
            last = {}
            for t, (sel, dec, stats) in enumerate(cycles):
                for e in sel:
                    if e in last:
                        gaps.setdefault(e, []).append(t - last[e])
                    last[e] = t
            perL = {}
            for e, gs in gaps.items():
                ing = [g for g in gs if PMIN <= g <= PMAX]
                if not ing:
                    perL[e] = None
                    continue
                med = float(np.median(ing))
                if METHOD == "median":
                    if len(ing) >= MIN_COUNT:
                        perL[e] = (int(round(med)), med)
                    else:
                        perL[e] = None
                else:  # mode
                    cnt = Counter(ing)
                    mode, n = cnt.most_common(1)[0]
                    if n >= MIN_COUNT and n / len(gs) >= MIN_FRAC:
                        perL[e] = (int(mode), med)
                    else:
                        perL[e] = None
            self.period[L] = perL

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (arena_victims stays byte-identical)
        c = self.c.setdefault(L, np.zeros(513)); c *= 0.5; c[sel] += 1
        la = self.last.setdefault(L, {})
        for e in sel:
            la[e] = t

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]; return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t; return True

    def tier_victims(self, L, t, cands, k):
        per = self.period.get(L)
        la = self.last.get(L, {})
        if not per:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]

        def key(e):
            lru = t - self.tl.get((L, e), t)
            lru_s = min(lru, LRU_CAP) if LRU_CAP else lru
            info = per.get(e)
            lu = la.get(e)
            if info is None or lu is None:
                return (-float(lru_s), lru, e)          # LRU fallback, no period
            P, _med = info
            d = t - lu
            if d < P:
                ttr = (P - d) * PERIOD_BOOST
            else:
                ttr = (d + P) if OVERDUE == "large" else 1.0
            return (-float(ttr), lru, e)

        return sorted(cands, key=key)[:k]
