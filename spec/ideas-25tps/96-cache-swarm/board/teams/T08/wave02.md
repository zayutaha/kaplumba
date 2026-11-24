# T08 wave 02 — ensembles, regret-weighted mixing, hyper-parameter search

Five parallel subagents (T08-w02-s1..s5), all results scored by the official `score2t.py`.
Theme: ensembles / regret-weighted mixing / hyper-parameter search over the board's best policies.

## Best score this wave (MEASURED, from leaderboard.jsonl)

**73.06** primary cross_S40_T30, gain **+4.50** over today-exclusive 68.56
(author `T08-w02-s4`, policy `policies/T08-w02-s4-perlayer-moe.py`, sha `845f12788d`, `quick: false`):

```
{"time": "12:49:56", "author": "T08-w02-s4", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T08-w02-s4-perlayer-moe.py", "sha": "845f12788d", "quick": false, "primary": 73.06, "today": 68.56, "bound": 75.33, "gain": 4.5, "all": {"sc1_S40_T20": 66.76, "sc2_S40_T20": 66.35, "cross_S40_T20": 68.71, "sc1_S40_T30": 70.65, "sc2_S40_T30": 70.33, "cross_S40_T30": 73.06, "sc1_S40_T40": 73.81, "sc2_S40_T40": 73.65, "cross_S40_T40": 76.47}, "secs": 7.8}
```

Cross T20 68.71 (+4.27), cross T40 76.47 (+4.48) — the gain is stable across tier sizes.
Closes 66.5% of the 6.77-pt gap to the Belady bound at T30 (DERIVED).

## The five experiments (full-run primary, MEASURED)

| id | experiment | full primary | gain | verdict |
|---|---|---|---|---|
| s1 | Online Hedge regret-weighted mixing (FWD + CO + decay-freq + LRU) | 72.36 | +3.80 | KEEP |
| s2 | Static-popularity admission gate x strong eviction | 71.31 (p75+co) / 71.56 (p75+fwd) | +2.75 / +3.00 | DEAD (gate hurts); control none+fwd 72.33 KEEP |
| s3 | Bagged / recency-weighted CO fit (K shards, REC decay) | 72.19 (K=2) | +3.63 | KEEP (marginal) |
| s4 | Per-layer quality-weighted mixture of CO/FWD/MG experts | 73.06 (ETA=0) | +4.50 | specialization DEAD; equal-weight mixture KEEP |
| s5 | HORIZON x DECAY x FIT-RECENCY grid (24 configs) | 71.92 (H=1, REC=0.999) | +3.36 | KEEP (small) |

## What was learned (DERIVED unless stated)

1. **Averaging diverse signals in rank space is the strongest lever so far.** The equal-weight
   percentile-rank mixture of co-selection (CO), forward successor demand (FWD), and marginal
   frequency (MG) scores 73.06 — above every individual signal (CO 72.05 full, FWD 72.33 full).
   No learned weighting was needed to get this.
2. **Online adaptation helps mildly; per-layer specialization hurts.** Hedge weight updates
   (s1, ETA=0.1) beat the static equal-weight control by +0.18 quick. In s4, non-uniform
   per-layer weights degrade monotonically (73.06 / 73.01 / 72.93 / 72.62 for ETA=0/1/3/10)
   even though the per-layer quality z-scores have real variance. The optimum is global and
   near-uniform; steering per layer overfits.
3. **Admission and eviction do not compose with a static popularity gate.** p75 admits only
   54.5% of arena evictees, cutting tier-full events by 46%; p85 cuts them by 89% and collapses
   to ~baseline. Tier admission controls refresh rate, so starving it leaves stale residents
   even when the eviction ordering is excellent. (MEASURED diagnostics + DERIVED interpretation.)
4. **Fit-stage bagging is a weak effect.** K=2 shards gives +0.14 over the K=1 control; K>=4
   hurts (sparse shards make affinity ranks degenerate into LRU ties). REC=0.999 is neutral.
5. **Transition-model hyperparameters are nearly flat.** HORIZON=1 is best (each extra step
   -0.04..-0.08); DECAY is a mathematical no-op at H=1; FIT-RECENCY REC=0.999 gives a small but
   consistent +0.05 over REC=1.0 in all 12 matched pairs and in the full run.

## Dead ends (this wave)

- Per-layer ETA>0 specialization in the expert mixture (monotone loss, -0.05 to -0.44).
- Training-popularity admission gate stacked with CO or FWD eviction (-0.74 / -0.77 full at p75;
  p85 ≈ baseline): a partial replay of the known strict-ghost tier-starvation failure.
- Bagged CO with K>=4 shards; bootstrap overlap not yet tried.
- HORIZON>1 and DECAY<1 in the forward-transition model.
- (Confirmed from earlier waves, not repeated) global/cross-layer recency, reuse-gap EMA,
  random tier eviction, routing-mass primary signal, marginal-normalized affinity.

## Next ideas (one per strand)

1. **Add two more experts to the winning equal-weight rank mixture** — Today's decayed arena
   count and tier-LRU — and quick-screen the 5-expert blend against 73.06. Board evidence: a
   quick blend with LRU + CO reached 73.51 (T05-w01-s5-b3-lru-co).
2. **Richer regret credit assignment** for s1: multi-step / time-discounted loss (did an evicted
   expert reappear within the next 1-3 cycles?) with EMA weight updates and weights initialized
   from each expert's standalone gain instead of 0.25 each.
3. **Predicted-demand admission** instead of static popularity: admit an arena evictee only if
   `sum_{f in active} W[f,e] > 0`, preserving tier turnover; screen against the 72.33 fwd-only control.
4. **Overlapping bootstrap shards** for s3 (K=2, 50% overlap; REC in {1.0,0.99,0.95,0.9}) to
   recover the sparsity that hurt K>=4.
5. **Finer FIT-RECENCY sweep** for s5 at H=1: REC in {0.90,0.95,0.98,0.99,0.995,0.9995},
   quick then full; GUESS the optimum sits near 0.99-0.999.
