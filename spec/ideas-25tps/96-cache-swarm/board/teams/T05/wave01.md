# T05 wave 01 — temporal / sequence modelling per (layer, expert)

Team lead T05-w01. 5 subagents (s1–s5) launched in parallel, one experiment each, all with a full official `score2t.py` run (quick=false). All numbers below are **MEASURED** (from `score2t.py`, verified against `board/leaderboard.jsonl`); arithmetic like gain-to-bound is **DERIVED**. Today-exclusive baseline = 68.56; Belady bound = 75.33 on PRIMARY `cross_S40_T30`.

## Best score this wave (MEASURED)

**T05-w01-s5 — 74.59 primary cross_S40_T30, gain +6.03 (sha `490697cac8`)** — within 0.74 pt of the Belady bound 75.33; cross T40 = 77.71 (bound 79.81).

Exact full-run line:
```
{"time": "12:45:11", "author": "T05-w01-s5", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T05-w01-s5-setnn-successor.py", "sha": "490697cac8", "quick": false, "primary": 74.59, "today": 68.56, "bound": 75.33, "gain": 6.03, "all": {"sc1_S40_T20": 66.89, "sc2_S40_T20": 66.49, "cross_S40_T20": 70.66, "sc1_S40_T30": 70.8, "sc2_S40_T30": 70.52, "cross_S40_T30": 74.59, "sc1_S40_T40": 74.0, "sc2_S40_T40": 73.82, "cross_S40_T40": 77.71}, "secs": 5.3}
```
Scope note: this is the best of **T05-w01**; the shared board was concurrently regenerated and now shows later waves from other teams (overall leader T05-w03-s1 at 75.78, MEASURED).

## Wave results (all full runs, MEASURED)

| id | experiment | primary | gain | verdict |
|---|---|---|---|---|
| s1 | EWMA inter-arrival next-use, ARENA eviction | 68.56 | +0.00 | DEAD |
| s2 | periodic-expert detection + phase-aware retention | 70.09 | +1.53 | KEEP |
| s3 | burst-aware selective TIER ADMISSION (`tier_keep`) | 69.17 | +0.61 | KEEP |
| s4 | long-horizon gap TIER EVICTION (arena unchanged) | 70.71 | +2.15 | KEEP |
| s5 | set-level successor kNN (sequence/co-occurrence) | 74.59 | +6.03 | KEEP |

## What was learned (MEASURED unless labelled)

1. **The leverage is on the tier side, not the arena side (DERIVED).** Every arena-side next-use ordering collapsed to ~LRU ≈ Today (s1: 68.34–68.57 across 14 quick variants). Because `tier_keep=True` sends all arena evictees to the tier and both tiers count equally, arena choice only shifts tier entry timestamps. This is consistent with the coordinator's `sabotage_random` (random arena eviction) costing only −0.08 (MEASURED).
2. **Sequence prediction >> inter-arrival prediction (DERIVED).** Per-expert gap statistics gave +0.6 to +2.15 (s3, s4), but predicting the *next selected set* from similar historical sets (Jaccard kNN, K=24, POW=2) gave +6.03 — an order of magnitude closer to the bound. The incremental ladder was: raw directed successor 71.87 → forward conditional 73.17 → +co-occurrence rank 73.54 → set-level kNN 74.02 → Jaccard/POW=2 74.51 → K=24 74.59 (all MEASURED quick runs).
3. **Large gaps mean "far future", not "long-horizon reuse worth keeping" (DERIVED; corrected a wrong initial Belady reading).** s4's `age + 0.8·EWMA_gap` evicting largest scored 70.71; keeping long-gap experts (`age − gap`, absolute `last+gap`, normalized `age/gap`) scored 57.48 / 63.42 / 61.91 (−11.08 / −5.14 / −6.65). The 5–50-cycle tail is better used to *drop* an expert promptly than to protect it.
4. **Periodicity exists but is a weak, narrow signal (MEASURED).** s2: exact gap period p∈[2,50] with regularity ≥0.15, ≥4 repeats, "due" window 4 cycles; gain +1.53, essentially all from `tier_victims` (tier-only protection 69.41 vs arena-only 68.57). Transfer across sessions holds (+1.85 at T20, +0.95 at T40).
5. **Burst signal is really a 1–2-cycle signal (MEASURED/DERIVED).** s3: P(return ≤30) ≈ 0.96–1.00 for all buckets, so the tier horizon has no discriminative power; tier turns over in ~1–2 cycles. Historical P(gap ≤2) ≥ 0.6 as admission threshold gave +0.61; threshold ≥0.7 collapses to arena-only 64.93 (−3.63).
6. **Scorer trap (DERIVED from scorer code, confirmed by s4):** the `Mixed` wrapper replaces `Today.observe` whenever a policy defines `observe`, silently zeroing Today's arena decayed count — any policy defining `observe` must reimplement `arena_victims` (and the decay bookkeeping) verbatim, or use controls to prove faithful replication (s3 THRESH=0.0 → exactly 68.56; s4 last-selection-LRU control → 68.50).

## Dead ends (MEASURED; do not repeat)

- **s1 full run:** EWMA next-use for arena eviction, gain 0.0; 14 quick variants 68.34–68.57. Arena-side ordering has no headroom under Today's tier.
- **s4 quick ablations:** absolute `last + gap` evict-largest 63.42 (−5.14); `age − gap` 57.48 (−11.08); `age / gap` 61.91 (−6.65); any "keep long-gap" variant 61.75–67.62.
- **s3 quick:** admission threshold 0.70 → 64.93 (−3.63), over-strict admission empties the tier; online blending/ghost/adaptive variants all ≤ +0.36.
- **s2 quick:** stricter period regularity 0.40 → 68.91; graded scores, overdue penalties, min-repeats ≥5, strict `dt==0` all scored below the simple binary rule.
- Shared-board dead ends relevant to our theme: `sabotage_tier_random` −2.15 (random tier eviction hurts); `T02-w01-s3-global-recency` −3.63; `T01-w02-s3-perlayer-topk-k8` −12.44; `T01-w01-s4-ghost-strict` −14.31 (MEASURED from BOARD.md).

## Next ideas (GUESS — all must be scored)

1. **Multi-horizon set-level successor (s5):** extend the K=24 Jaccard kNN from t+1 only to t+2..t+5 with geometric decay, targeting the 5–50-cycle reuse band a 1-step model misses. Highest expected value given s5's proximity to the bound.
2. **Stack periodicity as the primary tier key with co-occurrence tie-break (s2):** key `(due, affinity, tl)` to test whether +1.53 and +3.49-style signals are additive.
3. **Narrow gap tie-break keeping Today's entry time primary (s1):** demote only `ewma_gap ≥ 5` with ≥3 gap samples; avoids the wholesale-ordering dead ends.
4. **Selective admission gated by s4's gap statistic:** admit only if EWMA gap is small (frequent reuse), paired with s4's `age + 0.8·gap` eviction; or median-of-last-3-gaps instead of EWMA.
5. **True tier LRU (re-stamp on tier hit) combined with the s3 burst admission score (s3):** keep high-P(gap≤2) residents alive past their first re-stamp.
