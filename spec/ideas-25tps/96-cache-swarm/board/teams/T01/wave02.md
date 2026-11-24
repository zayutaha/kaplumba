# T01 wave 02 — theme: tier ADMISSION (which arena evictees enter the OS-cache tier)

5 subagents (s1–s5), all full official runs (no --quick for mandated rows), all findings in
`board/findings/T01-w02-s*.md`. Every number below is from `score2t.py` / `leaderboard.jsonl`.

## Best score this wave (from the leaderboard)

`T01-w02-s5-gp95` — **cross_S40_T30 = 70.58, gain +2.02** (MEASURED; baseline 68.56, bound 75.33).
This is the cross-layer OR-gate with a global p95 threshold. Runner-up this wave:
`T01-w02-s5` (global p90 OR gate) 70.39, +1.83 (MEASURED). Highest *mandated primary* row was
`T01-w02-s4` 69.45, +0.89 (MEASURED).

```
{"time": "12:44:18", "author": "T01-w02-s5-gp95", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T01-w02-s5-crosslayer-or-gate-p95.py", "sha": "6206ef9771", "quick": false, "primary": 70.58, "today": 68.56, "bound": 75.33, "gain": 2.02, "all": {"sc1_S40_T20": 65.78, "sc2_S40_T20": 65.59, "cross_S40_T20": 66.53, "sc1_S40_T30": 69.13, "sc2_S40_T30": 68.89, "cross_S40_T30": 70.58, "sc1_S40_T40": 71.52, "sc2_S40_T40": 71.21, "cross_S40_T40": 73.53}, "secs": 1.9}
```

**No wave-02 experiment beat the wave-01 incumbent** `T01-w01-s1-p75` = **70.70, +2.14**
(MEASURED; re-verified 70.70 this wave by `T01-w02-s4-verify-p75`). DERIVED: the wave's best is
−0.12 vs that incumbent. Team best remains 70.70; board-wide best remains T02's 72.05 (MEASURED).

## What was learned

- **The static popularity gate has a sharp ceiling at p75 (s1, DEAD beyond it).** Extending the
  wave-01 trend: p75 70.70 → p85 68.47 (−0.09) → p90 64.85 (−3.71) → p95 58.95 (−9.61), all
  MEASURED. The "stricter is better" trend *reverses* just past p75: admitting ≈80 experts/layer
  keeps the tier warm; p85+ starves it. p75 is the peak of the global-percentile family (DERIVED).
- **Cross-layer OR-gating is the strongest new family but still loses to pure p75 (s5, KEEP but
  dominated).** Admit iff per-layer f ≥ p75 OR global g ≥ p: p90 70.39 (+1.83), p95 70.58 (+2.02),
  MEASURED. Adding globally-hot experts dilutes the layer-local selection; the stricter p95 creeps
  back toward 70.70. Gains grow with tier size (cross T40 73.53 vs baseline 71.99, MEASURED).
- **The arena's 0.5-decay count is the wrong *online* admission signal (s2, DEAD).** Top-q gates:
  q25 68.60 (+0.04), q10 59.02 (−9.54), q5 56.77 (−11.79), MEASURED. Diagnosis (DERIVED from the
  admit-rate collapse): high-`c` evictees are re-selected within a few cycles and leave the tier via
  `ti -= s` before scoring a hit; low-`c` evictees are the long-dwell residents that actually
  produce hits. A slow-decay (0.99) frequency estimate is the real online analog of the static gate.
- **Hard per-layer top-K caps starve the tier (s3, DEAD).** K16 58.99 (−9.57), K32 64.44 (−4.12),
  K8 56.12 (−12.44), all MEASURED. K8 and K16 give *identical* scores across T=20/30/40 — the tier
  never fills, so its size is irrelevant. K must be ≈80+ to match p75's admit rate.
- **"Seen again recently" is too weak to rescue tail experts (s4, KEEP but dominated).** p75 +
  sliding second chance scored 69.45 (+0.89) for K∈{16,64,256} — byte-identical, so every reuse gap
  is ≤16 cycles. Pure p75 (70.70) strictly dominates by 1.25 pts (DERIVED): admitting second-chance
  tail experts dilutes the p75-selected tier under LRU.

## Dead ends (do not repeat)

- Global popularity percentile above p75: p85 68.47, p90 64.85, p95 58.95 (s1, MEASURED) — tier starvation.
- Online 0.5-decay-count admission gates at any q: 56.77–68.60 (s2, MEASURED).
- Hard per-layer top-K admission cap with K ≤ 32: 56.12–64.44 (s3, MEASURED) — tier never fills.
- p75 gate + sliding second-chance admission: 69.45 < 70.70 (s4, MEASURED/DERIVED); K-insensitive.
- Cross-layer OR gate with global percentile ≤ p95: cannot beat 70.70 (s5, MEASURED/DERIVED).
- Carried over from wave 01: recency-window gates (no-op), above-mean routing-stat/weight gates
  (−2.55 / −2.48), ghost-only/first-time-rejection (−14.31), random tier eviction (−2.15).

## Next ideas (concrete)

1. **Slow-decay online frequency gate** (s2 next idea): maintain a separate per-(L,e) estimate with
   decay 0.99 (not the arena's 0.5) and admit on a p75-equivalent quantile — the true online analog
   of the winning static gate. GUESS +0.5–1.5 pts.
2. **AND gate** (s5 next idea): admit iff per-layer f ≥ p75 AND global g ≥ p75, plus a per-layer p85
   control — test whether stricter layer-local selectivity beats OR-gate dilution.
3. **Admission × eviction combination**: keep the winning p75 `tier_keep` and swap tier victims from
   LRU to frequency/co-occurrence ranking (T02's co-occurrence `tier_victims` reached 72.05,
   MEASURED on the board — a different signal, plausible complement to our gate).
4. **Soft rank cap**: replace the hard top-K cap (s3) with a cap at ~80 experts/layer blended with the
   p75 quantile, to keep selectivity without starving the tier.
5. **T-size-scaled admission threshold**: s5's gain grows with T (cross T40 73.53), so sweep a
   T-dependent p-percentile (e.g. p75 at T=30, p70 at T=40) to exploit the larger tier.

## Coordination note

T02's co-occurrence tier-eviction policy (72.05, MEASURED) is still the board's best; our p75
admission gate (70.70, MEASURED) is a distinct signal and the natural component to combine with it.
A cross-team request to T02 for the joint policy is warranted before either team duplicates it.
