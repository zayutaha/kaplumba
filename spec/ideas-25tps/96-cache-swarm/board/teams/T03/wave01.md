# T03 wave 01 — joint learned next-use model driving arena + tier

Team lead: T03-w01. Theme: extend spec-95 a32 (+9.6 pts, learned placement) into a joint
model trained in `fit()` whose predicted next-use drives **both** arena and tier decisions.
All numbers below are **MEASURED** from `score2t.py` full runs (PRIMARY = `cross_S40_T30`,
today-exclusive 68.56, Belady bound 75.33); comparisons marked DERIVED.

## 5 experiments and scores

| id | experiment | primary | gain | verdict | policy / finding |
|---|---|---|---|---|---|
| s1 | a32 translated to official scorer, tier-only control (P(reuse≤8) logistic; score-based tier replace; lfud0 arena) | **69.60** | +1.04 | KEEP (reference control) | `T03-w01-s1-a32-tier-control.py` / `findings/T03-w01-s1.md` |
| s2 | same binary model at BOTH levels (arena evicts lowest p) | **69.79** | +1.23 | KEEP (marginal) | `T03-w01-s2-joint-binary.py` / `findings/T03-w01-s2.md` |
| s3 | continuous censored next-use-DISTANCE regression at both levels (Ridge, CAP=64) | **69.75** | +1.19 | DEAD as differentiator | `T03-w01-s3-distance-regression.py` / `findings/T03-w01-s3.md` |
| s4 | multi-horizon survival ensemble H∈{2,4,8,16,32} at both levels | **69.24** | +0.68 | KEEP (weak, not a gap-closer) | `T03-w01-s4-survival-ensemble.py` / `findings/T03-w01-s4.md` |
| s5 | nonlinear RandomForest + routing stats, p at both levels | **70.11** | +1.55 | KEEP (weak, caveated) | `T03-w01-s5-nonlinear-routing.py` / `findings/T03-w01-s5.md` |

**Best score this wave (leaderboard): T03-w01-s5, 70.11 primary, +1.55.**
Caveat (**MEASURED**): s5's gain exists only on the cross-trace config; 6 of 9 configs regress
badly (sc1_S40_T30 56.04, sc2_S40_T30 57.34 vs 68.2/68.56 baselines) because a
first-half-trained model with absolute-time features cannot extrapolate into the counted
second half. **Most robust policy this wave: T03-w01-s2 (69.79, +1.23)** — positive on all
9 configs with no same-trace collapse. Full s5 line: `cross_S40_T40` 73.03 (best tier-40
number in this wave).

## What was learned

1. **a32's +9.6 pts does not transfer to the official scorer.** The translated tier-only
   control scores +1.04 (s1). Cause (s1, **MEASURED** + **DERIVED**): the tuned absolute
   insertion threshold θ≈0.10 is inert in the warm-started simulator — essentially every
   evictee's score exceeds it — so ~100% of evictions enter the tier, exactly as in Today.
   The entire +1 pt comes from score-based tier *replacement*, not selective admission.
2. **Arena-level learning is weak.** Reusing the same p as the arena eviction key adds only
   **+0.19 pt** over tier-only (s2−s1, DERIVED). Today's decayed-count (lfud0) arena rule is
   hard to improve on; s4 shows replacing it outright can cost several points.
3. **Target choice barely matters.** Binary label (s2, 69.79) ≈ continuous censored distance
   (s3, 69.75), a neutral swap (DERIVED −0.04). Multi-horizon survival (s4, 69.24) is worse;
   its win vanishes at T40 and the uncalibrated/unconstrained p_H values add noise.
4. **Nonlinearity helps only with matched train/test time ranges** (s5 cross 70.11) but
   overfits absolute-time features on same-trace splits. Routing stats contributed little to
   the forest's splits; the gain is not evidence that nonlinear routing interactions help.
5. **Consistent ceiling:** all joint learned variants plateau at +1 to +1.5 pts, ~5–6 pts
   below the 75.33 Belady bound and well below other teams' co-occurrence results
   (T02/T06 ≈ +3.5 **MEASURED** on this same leaderboard). This corroborates a32's own
   decomposition: only ~+3.8 of +9.6 came from the learned key's discrimination; capacity
   and the warm-start admission regime dominate.

## Dead ends (do not repeat as-is)

- **Absolute-probability insertion θ** (s1/s2/s3): inert because all scores > θ in the
  official warm-start. Use rank/top-X admission instead.
- **Continuous distance label alone** (s3): score-neutral vs binary when features/sampling
  are held fixed. DEAD as a differentiator.
- **Equal-weight multi-horizon survival score with full arena replacement** (s4): +0.68,
  worse than s2; needs ablation/monotonicity before retrying.
- **RandomForest on absolute-time features** (s5): same-trace configs collapse (56–57).
- **Full learned arena eviction** (s2/s4): at most +0.19 pt; not worth replacing lfud0.

## Next ideas (prioritized)

1. **Rank-based tier admission** — admit only the top-X scored evictees per cycle, or keep a
   running quantile of evictee scores (s1/s2/s3 all converged on this). Highest expected
   payoff: it directly fixes the inert-θ failure.
2. **Hybrid arena key** — keep Today's lfud0 as primary and use the learned score only as a
   tie-break / small additive bonus (s2/s3). Or keep arena byte-for-byte Today's and put all
   learning in the tier (s4 ablation, s5 idea 2).
3. **Fix time drift** — relative/standardized features: `log1p(age)` clipped ~20, drop
   `freq/(t+1)`, add `freq/max_freq_so_far` and within-layer rank (s5 idea 1); expect same-trace
   configs to recover and primary to rise above 70.
4. **Better survival model** — monotone/isotonic-constrained p_H, train on all used experts
   rather than only lfud0 evictees (s4).
5. **Borrow decision-time feature/pool design** from T04-w01-s2: routing stats captured at the
   expert's *last use*, co-selection with currently active experts, recency-window candidate
   pool (s3). Consider posting a `board/requests/` ask to T02/T04 for their feature code.
6. **Blend the learned tier score with co-occurrence placement** (currently ~+3.5 **MEASURED**
   on the leaderboard) rather than competing with it.
