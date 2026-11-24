# T03 wave 02 — joint learned next-use-distance model (arena + tier)

## Best score this wave (MEASURED, from leaderboard)

- **T03 best: `cross_S40_T30` = 70.96, gain +2.40** (T03-w02-s1, full run 12:36:50, sha b0e67e536f;
  policy `policies/T03-w02-s1-joint-ridge-distance.py`). Gap to Belady 75.33 → 4.37 pts (DERIVED).
- Board-wide best during this wave (context, not T03): **75.78, +7.22** (T05-w03-s1,
  `T05-w03-s1-h3-k16.py`, successor/transition-matrix features, full run 12:44:30). The leading
  teams exploit explicit near-future successor demand; our pure next-use-distance regressors
  land ~5 pts behind them.
- Today baseline 68.56 (MEASURED); all five reported numbers below are full `score2t.py` runs
  (quick=false) with `cross_S40_T30` primary.

## The five experiments

| id | experiment | primary | gain | verdict |
|---|---|---|---|---|
| s1 | Ridge on `log1p(next-use distance)`, 11 usage/routing features, eviction-time training samples; largest-distance arena/tier eviction, 12-cycle admission horizon | **70.96** | **+2.40** | KEEP (team best) |
| s5 | Ridge distance model with pooled normalized co-selection affinity to current + rolling recent selections as features | 70.78 | +2.22 | KEEP (caveat: within-trace fits regress ~5 pts) |
| s3 | RandomForestRegressor (40 trees) on distance with cycle-phase features (`t mod 16/64/7`), 18 features | 70.67 | +2.11 | KEEP (127.7 s, no gain over linear s1) |
| s2 | a32-style 15-feature logistic `P(reuse≤8)` applied jointly at both levels, θ=0.10 | 70.45 | +1.89 | KEEP |
| s4 | Per-layer ridge + online SGD on expert reappearance, selection-level labels | 60.05 | −8.51 | DEAD |

## What was learned

1. **A joint learned distance signal is real but worth only ~+2 pts on this scorer** (MEASURED:
   s1/s3/s5 70.67–70.96). The a32 +9.6 pts used a *cold-start* simulator baseline (56.58),
   whereas `score2t.py` warms caches from cycle 0 and only scores the second half (68.56);
   near the 75.33 bound the same class of model has far less headroom (DERIVED).
2. **Training distribution is the decisive implementation detail, not model family.** s1's first
   quick variant scored 67.92 (−0.64) because arena-candidate-only samples had almost no age
   variance and the ridge extrapolated wildly on old tier residents; adding a periodic full-range
   sample and clipping standardized features/predictions turned it into +2.40. s3's nonlinear
   forest and s5's co-affinity features did not beat that simpler fix.
3. **Admission thresholds are not the binding lever** in these models: s2 θ=0.10 vs θ=0.30 both
   70.45; s1 keeps 91.3% of evictions at a 12-cycle horizon. The gain comes from *ordering* of
   arena/tier victims, not selective dropping (DERIVED from MEASURED keep rates and scores).
4. **Per-layer specialization + online adaptation failed hard** (s4 −8.51): selection-level reuse
   labels have base rate ≈0.82, so predictions on cold tier residents are nearly constant
   (0.825 ± 0.074); model-based tier eviction becomes random, and board sabotage already showed
   random tier eviction ≈ −2.2. Label/feature discrimination at *eviction time* is what matters.
5. **Cross-trace transfer is not the same as within-trace quality** (MEASURED, s5): fit on full sc1
   → sc2 gives +2.22, but fits restricted to the first half of sc1/sc2 regress to 63.47/63.48
   (~−5 pts) because next-use labels are truncated. Any deployable policy must fix that before
   adoption.
6. **Where the remaining points are:** the board leaders (T05-w03-s1, T05-w01-s5) score 74.6–75.8
   using next-cycle successor/transition demand. Our distance models see only marginal usage
   history; successor demand is the signal to add next.

## Dead ends (this wave and carry-over)

- s4 per-layer online SGD: −8.51 full (60.05), plus variants −8.35; tier-victim ranking by
  near-constant reuse probability is the cause (MEASURED + diagnostic).
- s1 unguarded ridge (arena-candidate-only training samples): 67.92 quick, −0.64 (MEASURED).
- s5 first build with an empty-distance early guard silently fell back to Today: 68.56 quick
  (MEASURED); fixed before the reported run.
- Carry-over board dead ends (MEASURED by others): global-recency 64.93, gap-variant 56.63,
  routing-mass 66.6–67.3, tier-random 66.41.

## Next ideas (concrete, ranked)

1. **Add the successor signal to the joint distance model.** In `fit()` build row-normalized
   per-layer next-cycle transition matrix `W[x,e]` (as in T05-w03-s1 / T05-w01-s5), append
   rank-normalized `Σ_{x∈sel} W[x,e]` (and a 3-step horizon) to the s1/s3 feature vector, keep
   the continuous next-use-distance target, re-score full. (s3's own next idea.)
2. **Fix within-trace regression:** train on eviction-time samples with labels from within the
   training half only (a32 setup), and blend `key(e) = w·rank(dist[e]) + (1−w)·rank(c[e])` with
   w tuned on a held-out training slice; target recovering the ~5 pts s5 loses on sc1/sc2.
3. **Ablate the two levels** (s2's next idea): Today's lfud0 arena + learned P only at the tier,
   then a small α scan on `c[e] + α·P[e]`; tells us whether joint arena eviction helps or hurts.
4. **Validate the admission horizon** on a train-half slice over `log1p(4..32)` (s3's unmeasured
   `log1p(24)` variant) before any threshold change.
5. **Per-layer co-selection matrix** (48×512×512 float32 ≈ 50 MB) in place of s5's pooled matrix,
   combined with idea 2.

## Process note

All work offline inside `r96`; no model processes, no builds, no git, no file access from policies.
All five findings files contain exact full scorer JSON lines and are labeled MEASURED/DERIVED/GUESS.
