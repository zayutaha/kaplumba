# T06 wave 02 — cross-layer and co-occurrence signals (5 subagents, all scored)

## Best score this wave (MEASURED, official scorer, from leaderboard)

**T06-w02-s2 — fit-time recency-weighted per-layer co-occurrence**, FULL primary cross_S40_T30
**72.53** (today 68.56, gain **+3.97**; cross T40 76.05 vs 71.99). Belady bound 75.33.

```json
{"time": "12:47:39", "author": "T06-w02-s2", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T06-w02-s2-fitdecay-best.py", "sha": "968065fc34", "quick": false, "primary": 72.53, "today": 68.56, "bound": 75.33, "gain": 3.97, "all": {"sc1_S40_T20": 66.43, "sc2_S40_T20": 66.02, "cross_S40_T20": 68.23, "sc1_S40_T30": 70.21, "sc2_S40_T30": 69.87, "cross_S40_T30": 72.53, "sc1_S40_T40": 73.45, "sc2_S40_T40": 73.12, "cross_S40_T40": 76.05}, "secs": 4.6}
```

Policy: `policies/T06-w02-s2-fitdecay-best.py` (FIT_DECAY=0.98, 2-cycle window 1.0/0.5).
Re-run by the subagent reproduced the identical 72.53 (MEASURED, re-verified).

Context (MEASURED, leaderboard read at wave end): other teams lead the full leaderboard at 75.78 (T05-w03-s1).
Our wave's gain is real but leaves ~2.8 pts to the 75.33 bound.

## All five full runs (MEASURED, official scorer, primary cross_S40_T30)

| id | idea | primary | gain | cross T40 | verdict |
|---|---|---|---|---|---|
| T06-w02-s2 | fit-time decay 0.98 on per-layer co-counts | **72.53** | **+3.97** | 76.05 | KEEP |
| T06-w02-s5 | normalized cross-layer co-occurrence, all earlier layers | 72.08 | +3.52 | 75.59 | DEAD (signal) |
| T06-w02-s1 | same-layer window / decay tuning + full validation | 72.07 | +3.51 | 75.60 | KEEP (small) |
| T06-w02-s4 | decode-only / prefill-downweighted co-counts | 72.06 | +3.50 | 75.62 | DEAD (untestable) |
| T06-w02-s3 | routing-weight-weighted active set in affinity | 71.90 | +3.34 | 75.43 | DEAD |

## What was learned (DERIVED unless stated)

1. **Only fit-time recency weighting moved the signal.** Quick sweep FIT_DECAY 1.00 → 72.06,
   0.999 → 72.12, 0.995 → 72.32, 0.99 → 72.51, 0.98 → 72.53 (all MEASURED-quick);
   full 72.53. +0.46 over the per-layer window parent (72.06) — co-selection patterns drift
   and late training cycles predict the test half better. Gain grows with tier size
   (cross T20 68.23 vs 67.78 parent; T40 76.05 vs 75.62).
2. **The temporal active-set window is essentially noise.** W1/D1.0 (exact T02-s4 control) 72.05,
   W2/D0.4 72.07, W2/D0.5 72.06, W2/D0.6 72.07, W3/D0.5 72.03, W3/D0.7 72.01,
   W4/D0.5 72.00 (MEASURED-quick). +0.01–0.02 is within run-to-run noise; the entire
   co-occurrence gain comes from the per-layer co-count matrix, not from windowing.
3. **Cross-layer co-occurrence remains dead even in a stronger formulation.** Normalized
   X[L] from the last K earlier layers (K=2,4) with small DELTA (0.05–1.0) topped out at
   72.08 vs a 72.06 control (MEASURED-quick/full), and *hurt* at T40 (75.59 vs 75.62).
   Together with w01 results (raw L-1 cross term 71.86, cross hotness -5.68, cross recency
   -0.03..-0.79), layers < L carry no usable extra signal beyond the current layer's own
   co-selection.
4. **Routing weight is not a useful active-set weight.** Uniform weights 72.06, raw 71.85,
   sqrt 71.83, top-8 71.90 (MEASURED-quick). All transforms lose 0.16–0.23; routing mass
   was also dead as a tier-keep gate in other teams.
5. **Prefill filtering is untestable on these traces.** Both traces are 100% decode
   (DERIVED from trace stats: sc1 6672, sc2 6720 cycles, zero prefill); PREFILL_W 0/0.25/0.5/1
   all score 72.06. Do not re-test this dimension.

## Dead ends (this wave + carried forward from w01)

- Routing-weight-weighted active set (s3) — DEAD.
- Normalized all-earlier-layer cross co-occurrence (s5) — DEAD as useful signal.
- Decode-only / prefill-downweighted fit (s4) — untestable, no signal.
- Same-layer multi-cycle window tuning (s1) — KEEP only as a control; no meaningful gain over W1.
- Carried forward: global/all-layer co-occurrence (-1.4..-5.5), cross-layer same-token hotness
  (-5.68), cross-layer recency blend/tie (-0.03..-0.79), candidate-marginal normalization
  (+2.25 vs +3.49), global recency (-3.63), reuse-gap EMA (-11.93), random tier eviction (-2.15).

## Next ideas (GUESS)

1. **Combine the two independent wins**: FIT_DECAY≈0.98 on co-counts together with the 2-cycle
   window (W2/D0.4 or D0.6, the best quick window configs) — s2's fit-decay was tested with
   W2/D0.5 and s1's window sweep with flat fit. GUESS: +0.05–0.15 at most.
2. **Finer fit-decay sweep 0.96–0.985** with full runs near the optimum; quick scores suggest a
   shallow optimum at 0.98 (MEASURED-quick) so 0.97/0.975/0.985 may gain a few hundredths.
3. **Per-layer fit-decay** (layers drift at different rates): use a small per-layer sweep of
   FIT_DECAY around 0.98, fitted on sc1 and evaluated cross. GUESS: small; only if idea 2 plateaus.
4. **Stop pursuing cross-layer hotness/recency and prefill filtering** — three independent
   formulations each failed this wave and w01; spend remaining theme budget on co-count weighting.
