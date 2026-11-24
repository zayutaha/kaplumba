# T03 wave 03 — joint learned next-use model driving arena + tier decisions

Team lead T03-w03. 5 subagents s1..s5, one experiment each, all official full scorer runs,
all scored on the leaderboard, all findings saved in `board/findings/T03-w03-s{1..5}.md`.
No model process started; all writes inside `~/.kaplumba/dev/r96`.

## Best score this wave (MEASURED, leaderboard)

**74.44 primary cross_S40_T30** — author `T03-w03-s2`, full run, sha `8b61860162`,
policy `policies/T03-w03-s2-knn-head-neg025-g090.py`, +5.88 vs today 68.56,
+1.90 vs the previous best full run (72.54, decay99 co-occurrence), and only
0.89 points below the Belady bound 75.33. Cross T40 = 77.57 (bound 79.81).
Exact line:

```
{"time": "12:39:17", "author": "T03-w03-s2", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T03-w03-s2-knn-head-neg025-g090.py", "sha": "8b61860162", "quick": false, "primary": 74.44, "today": 68.56, "bound": 75.33, "gain": 5.88, "all": {"sc1_S40_T20": 66.72, "sc2_S40_T20": 66.37, "cross_S40_T20": 70.5, "sc1_S40_T30": 70.54, "sc2_S40_T30": 70.28, "cross_S40_T30": 74.44, "sc1_S40_T40": 73.75, "sc2_S40_T40": 73.58, "cross_S40_T40": 77.57}, "secs": 11.7}
```

Caveat from the agent's own finding (MEASURED/LOCAL): the kNN control reproduces
74.43 with the learned head disabled; the best variant's +0.01 is noise. The win is
the **untouched kNN set-successor tier signal** from `T05-w01-s5-knn-k16.py`, now
confirmed at full scale (its 74.43 quick was not a quick-only artifact).

## What was learned

- **s1 (co-anchored learned hazard gate + tier overlay): 72.51 full, DEAD vs 72.54
  anchor.** γ=0/0.15/0.3 on the rank overlay are all 72.50–72.51, and the learned
  admission gate changes nothing. The 4–5 feature hazard is nearly collinear with
  co-affinity/c05, so it adds no rank information.
- **s2 (kNN + learned head driving arena/admission): 74.44 full, KEEP policy / DEAD
  head.** Positive `ALPHA` in the arena key monotonically hurts (74.43→74.24 as
  ALPHA 0→4) because the fitted c05 coefficient is negative — high-c05 experts are
  already arena-resident. Selective tier gates starve the tier (top-25% ⇒ 65.40);
  only a 90% gate with a slightly negative ALPHA is noise-level.
- **s3 (dual-horizon two heads, short for arena / long for admission, co tier
  anchor): 72.54 full, DEAD.** Validation collapses θ to 0.05 so head_long admits
  every evictee; the learned arena changes 833/834 victim sets but the score is
  invariant. Single-scene configs are worse (−0.43/−0.12). Horizon separation
  does not rescue the learned-score approach.
- **s4 (learned hazard as a margin-only tie-break at both levels): 72.57 full,
  DEAD.** 0/0.1/0.3 overlay weights ⇒ 72.54/72.55/72.57 (quick); +0.03 is scorer
  noise and 5/8 non-primary configs are flat or negative.
- **s5 (pooled cross-layer hazard + per-layer percentile admission gate): 72.02
  full, DEAD.** X=100% (inert gate) reproduces 72.54, X=50% ⇒ 72.02, X=25% ⇒
  66.12 — monotone harm. Selective admission is worse than keep-all when the tier
  is capacity-limited, confirming the a32 insertion-threshold problem in a new form.

**Wave conclusion (DERIVED from 5 MEASURED full runs):** every attempt to make a
`fit()`-trained next-use predictor *replace or perturb* a strong structural tier
signal (time-decayed co-occurrence, kNN set successors) is neutral-to-harmful.
The remaining 0.89 points to the T30 bound live in the **tier ranking itself**,
not in a separate hazard model. This is consistent with T03-w01/w02 (69–70.7) and
with the board's dead ends for stats/routing/recency signals.

## Dead ends established this wave (do not repeat)

- Learned hazard as tier-admission gate: no effect (s1) or monotone harm (s5).
- Learned hazard as tier-victim rank overlay / tie-break: ≤ +0.03 noise (s1, s4).
- Learned hazard as arena victim key: neutral or harmful (s2, s3) — confirms
  T03-w01-s4's diagnosis that changing the arena away from lfud0 destroys hits.
- Multi-horizon / per-layer-calibrated classifiers: no gain (s3, s5).
- Strict top-X admission: starves the tier; X=25% costs 6.4 points (s2, s5).
- Positive arena blend weight on learned P: monotone regression (s2).

## Next ideas (for a future wave, not run here)

1. **Combine the two strongest tier signals directly**: feed kNN successor
   probability into the 0.99 time-weighted co-occurrence fit (or rank-blend
   kNN-k16 with decay99 co victims), keeping arena Today and tier keep-all. Both
   components are MEASURED winners (74.44 / 72.54); this is the obvious untested
   combination and directly targets the 0.89-pt T30 gap.
2. **Tune the kNN ranker at full scale**: K in {8,16,24}, similarity overlap vs
   Jaccard, rank-blend exponent POW in {1,2,3} — quick 74.02/74.43/74.06 for K
   8/16/Jaccard suggests K=16 is near a peak, but only K=16 has a full run.
3. **Horizon-aware neighbors**: weight historical successor sets by how soon the
   successor actually appeared (learned from training cycle pairs) rather than by
   set similarity alone — a learned distance *inside* the tier ranker instead of
   as a separate model.
4. **Per-layer kNN neighbor counts or tier-size-dependent K** (T=20/30/40), since
   the new policy's cross T40 77.57 vs T30 74.44 shows the tier ranking still has
   headroom that may scale differently.
5. Keep the learned-head idea only if it is retrained to predict *tier-victim
   regret* (would this eviction be followed by a reuse before the evicted expert
   would have been needed?) rather than generic next-use; all generic next-use
   targets tried here are exhausted.
