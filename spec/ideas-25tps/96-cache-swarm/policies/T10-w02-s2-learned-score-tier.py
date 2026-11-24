"""T10-w02-s2 — engine's compiled-in 15-feature LearnedExpertScore as TIER victim key.

Arena and admission are byte-for-byte Today (decayed count 0.5; keep all evictees;
tier LRU insertion time is still maintained for tie-breaks).  The ONLY change is
that tier_victims drops the k candidates with the LOWEST learned score
("least likely to be routed in the block's next cycle"), i.e. the same score the
engine already computes at O(1) per slot via SlotRecycler::setScore and scans in
one allocation-free pass via SlotRecycler::lowestLearned.

The online feature state is a faithful reproduction of
runtime/model/ExpertLearnedScore.hpp:update() / features() / score() (spec 94).
The mean/scale/coef/intercept literals below are copied verbatim from
ExpertLearnedScore.hpp:54-66 (builtin weights, linear_weights.json of spec 94).
No file access, no model loads: numpy only.
"""
import numpy as np

# ExpertLearnedScore.hpp:54-57 (mean), 58-61 (scale), 62-65 (coef), 66 (intercept)
MEAN = (19.217155191602526, 2.1272493606382286, 0.16952662685120384,
        0.34059133770708777, 0.8342460166072797, 2.9778913508798506,
        22.259137876498084, 0.17151969915298915, 0.1490176782764559,
        0.01490176796881337, 0.03908199486873089, 0.0295794835254976,
        0.09521078968916886, 0.0, 0.0)
SCALE = (26.821905617239224, 1.4267477400047428, 0.18824240961471467,
         0.5792960871906608, 1.156298503944439, 3.536846822236649,
         14.01977066601465, 0.3769624543014034, 0.5212198986887566,
         0.06253107590873562, 0.19379007339584814, 0.10271887025845088,
         0.2744368942215287, 1.0, 1.0)
COEF = (-0.2847802129821349, -0.42632232863855535, 0.2886107104747585,
        0.3399897474624063, -0.1685435380135496, 0.3251186714612739,
        -0.005412571997102967, 0.25358550343580005, 0.020750233259656983,
        0.028580594498683127, -0.13572143548115748, 0.12889545812540987,
        -0.006959421720762327, 0.0, 0.0)
INTERCEPT = -2.2412898318671473

# ExpertLearnedScore.hpp:212-213 — rate rows 0.5, 0.8, 0.95, then 0.5, 0.85
RATES_CNT = (0.5, 0.8, 0.95)
RATES_WDEC = (0.5, 0.85)
KNEVER = -(1 << 40)  # ExpertLearnedScore.hpp:210


class Policy:
    def __init__(self, S, T):
        # Today's state, kept exactly (Mixed/Today semantics)
        self.c = {}    # arena decayed count, decay 0.5
        self.tl = {}   # tier insertion/last-touch time, for tie-breaks
        # Online LearnedExpertScore state, per (layer, expert) arrays of 512
        self.st = {}

    def _state(self, L):
        s = self.st.get(L)
        if s is None:
            s = {
                "last": np.full(512, float(KNEVER)),      # last routing cycle
                "total": np.zeros(512),                   # # cycles routed
                "cnt": np.zeros((3, 512)),                # decayed counts
                "upd": np.zeros(512, dtype=np.int64),     # lazy-decay base cycle
                "now": np.full(512, KNEVER, dtype=np.int64),  # rows/wsum cycle
                "rows": np.zeros(512),                    # this cycle: rows
                "wsum": np.zeros(512),                    # this cycle: weight sum
                "row0": np.zeros(512),                    # this cycle: row 0 pick
                "wdec": np.zeros((2, 512)),               # decayed weight sums
            }
            self.st[L] = s
        return s

    @staticmethod
    def _advance(s, idx, t):
        """ExpertLearnedScore.hpp:226-232, lazy decay of cnt/wdec to cycle t."""
        delta = np.maximum(t - s["upd"][idx], 0)
        s["cnt"][:, idx] *= np.power(np.asarray(RATES_CNT)[:, None], delta[None, :])
        s["wdec"][:, idx] *= np.power(np.asarray(RATES_WDEC)[:, None], delta[None, :])
        s["upd"][idx] = t

    def observe(self, L, t, sel, dec, stats):
        # EXACT Today arena accounting (arena_victims stays identical to baseline)
        c = self.c.setdefault(L, np.zeros(513))
        c *= 0.5
        c[sel] += 1

        s = self._state(L)
        used = np.asarray(sel, dtype=np.int64)

        # Picks first (ExpertLearnedScore.hpp:151-164). stats is np[3,512] over
        # live verify rows: [rows picking e, routing-weight sum, row-0 flag].
        # If stats is None / a prefill tuple, no picks: rows/wsum/row0/wdec stay
        # at their decayed carry-over and the three "now" features read 0.
        if isinstance(stats, np.ndarray) and stats.ndim == 3:
            p = np.nonzero((stats[0] > 0) | (stats[1] != 0))[0]
            if p.size:
                self._advance(s, p, t)
                s["now"][p] = t
                s["rows"][p] = stats[0, p]
                s["wsum"][p] = stats[1, p]
                s["row0"][p] = stats[2, p]
                s["wdec"][0, p] += stats[1, p]
                s["wdec"][1, p] += stats[1, p]

        # Used experts (ExpertLearnedScore.hpp:165-172): sel are the routed tiles.
        if used.size:
            self._advance(s, used, t)
            s["last"][used] = t
            s["total"][used] += 1.0
            s["cnt"][:, used] += 1.0

    def arena_victims(self, L, t, cands, k):
        c = self.c[L]
        return sorted(cands, key=lambda e: c[e])[:k]

    def tier_keep(self, L, t, e):
        self.tl[(L, e)] = t
        return True

    def _score(self, L, t, s, arr):
        """ExpertLearnedScore.hpp:178-207, vectorised over candidate experts."""
        age = np.minimum(t - s["last"][arr], 1000.0)          # x0
        x1 = np.log1p(age)                                    # x1
        x2 = s["total"][arr] / float(t + 1)                   # x2
        delta = np.maximum(t - s["upd"][arr], 0)              # lazy decay age
        x3 = s["cnt"][0, arr] * np.power(0.5, delta)
        x4 = s["cnt"][1, arr] * np.power(0.8, delta)
        x5 = s["cnt"][2, arr] * np.power(0.95, delta)
        x6 = float(L)                                         # layer index
        x7 = (age == 0.0).astype(np.float64)                  # used_now
        now = s["now"][arr] == t
        x8 = np.where(now, s["rows"][arr], 0.0)
        x9 = np.where(now, s["wsum"][arr], 0.0)
        x10 = np.where(now, s["row0"][arr], 0.0)
        x11 = s["wdec"][0, arr] * np.power(0.5, delta)
        x12 = s["wdec"][1, arr] * np.power(0.85, delta)
        zeros = np.zeros(arr.shape[0])
        xs = (age, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10,
              x11, x12, zeros, zeros)
        out = np.full(arr.shape[0], INTERCEPT)
        for i in range(15):
            out += COEF[i] * (xs[i] - MEAN[i]) / SCALE[i]
        return out

    def tier_victims(self, L, t, cands, k):
        s = self.st.get(L)
        if s is None:
            return sorted(cands, key=lambda e: self.tl.get((L, e), -1))[:k]
        arr = np.asarray(cands, dtype=np.int64)
        score = self._score(L, t, s, arr)
        # Lowest learned score first; LRU insertion time breaks ties (mirrors
        # SlotRecycler.cpp:153's (score, lastLoad) strict tie-break).
        order = sorted(range(len(cands)),
                       key=lambda i: (score[i], self.tl.get((L, cands[i]), -1)))
        return [cands[i] for i in order[:k]]
