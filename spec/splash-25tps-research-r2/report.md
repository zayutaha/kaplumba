# splash-25tps-research-r2 — report

Research only. No model runs, no engine processes, no code edits. All numbers are back-of-envelope from the facts in `spec.md`.

## Calibration
- Spec step model: cycle = 123 ms (GPU+CPU 57 ms + SSD wait 66 ms), tau 2.68 → raw 2.68 / 0.123 = 21.8 tg/s.
- Measured sampled: 17.7 tg/s → calibration factor 17.7 / 21.8 = 0.81. Applied to all estimates below ("measured" column).
- Target 25 tg/s sampled = 40 ms per token, i.e. cycle ≤ 107 ms at tau 2.68.
- Key observation: demand reads are 109 MB in a 66 ms wait = 1.65 GB/s effective, against a 4.4 GB/s disk ceiling. The stall is not bandwidth-bound; it is latency or request-shape bound. That is the lever this report targets.

## Approach 1 — coalesced, bandwidth-efficient expert reads
Idea: keep the same bytes and the same schedule, but issue each layer's expert reads as large, aligned, contiguous ranges (expert-major layout per layer, one or few requests per layer per verify), so the SSD runs near its ceiling instead of at 1.65 GB/s.
- Estimate: demand 109 MB at 4.4 GB/s = 25 ms wait (was 66). Cycle 57 + 25 = 82 ms raw → 2.68 / 0.082 = 32.7 raw → **~26.5 measured**.
- Realistic band if only half the gap closes (wait ~45 ms): cycle 102 ms → 26.3 raw → **~21 measured**.
- Why it is not dead: not reader count (thread count is unchanged), not submit-earlier (timing unchanged), not a cache (memory unchanged), not lookahead. It changes request shape only.
- Memory effect: none (same bytes resident; any read buffer must be fixed-size per layer).
- Exactness: byte-identical weights, so bit-identical output. Verify with greedy token-identity test.
- Effort: medium (file layout change + read path). Format change means a re-pack of the expert file (on-disk format change — flag in plan).
- Biggest risk: the 66 ms may be dominated by per-request latency or page-cache faulting that coalescing does not fix, or the packed file is already contiguous (then the gap is elsewhere). Unverified: I did not find the expert read path in `crates/` by grep in this pass; the next step must read it.
- Cheap kill test (no model, no engine): standalone read microbenchmark on the packed expert file using the exact per-layer offsets and sizes, comparing current request shape vs one-request-per-layer. If the coalesced shape does not reach ≥3.5 GB/s effective, kill.

## Approach 2 — resident-only drafting (drafter never touches the SSD)
Idea: the drafter runs its forward pass using only experts already in memory (substitute a resident expert or skip when the routed expert is not resident). Drafting then costs GPU time but zero SSD reads. Only the verify pass issues real demand reads, once per cycle, for the union of experts it needs.
- Byte effect: speculative reads (149 MB) drop to demand reads (109 MB) only. If wait scales with bytes: 66 × 109/149 = 48 ms.
- Estimate: cycle 57 + 48 = 105 ms raw → 25.5 raw → **~20.7 measured**. If resident-only drafting costs tau 10% (2.68 → 2.41): 2.41/0.105 × 0.81 = **~18.6 measured**.
- Why it is not dead: not lookahead depth (it does not read ahead at all), not a predictor for reads, not a drafter fine-tune (same weights), not a cache size change.
- Memory effect: none.
- Exactness: verify-gated. Greedy-identical because only the verify pass decides output; drafter substitutions cannot change accepted tokens.
- Effort: medium (drafter forward needs a "resident-only" routing mode; verify path unchanged).
- Biggest risk: tau collapse if the resident set does not cover drafter routing (tau is the multiplier, so a 30% tau loss erases the gain). Needs a measurement of drafter-vs-verify expert agreement on existing logs.
- Cheap kill test (offline, no model run): from existing routing logs (if present in evidence/), compute the fraction of drafter-routed experts that are resident. Below ~80% → kill.

## Approach 3 — two-branch tree verify at position 1
Idea: draft two candidates for position 1 (top-1 and top-2) and verify both in one batched pass; accept whichever matches the target.
- Estimate: tau +5–8% → ~2.85. Verify union grows ~30% in bytes → wait 66 × 1.3 = 86 ms. Cycle 57 + 86 = 143 ms → 2.85 / 0.143 = 19.9 raw → **~16 measured**.
- Verdict: weakest. It raises bytes and cycle faster than it raises tau. It cannot reach 25 without a big stall reduction, so it only works stacked on Approach 1.
- Not in the dead list, but it fails the arithmetic. Included as the control.

## Ranking
| # | Approach | Targets | Estimated tg/s (measured) | Effort | Verdict |
|---|---|---|---|---|---|
| 1 | Coalesced expert reads | SSD wait 66 → ~25 ms | ~26.5 (band 21–26) | medium | Best single bet |
| 2 | Resident-only drafting | SSD bytes 149 → 109 MB | ~20.7 (18.6 if tau −10%) | medium | Good, not enough alone |
| 3 | Two-branch tree verify | tau | ~16 | medium | Reject |

Stacking 1 + 2 with a 10% tau loss: cycle 57 + ~25 = 82 ms, tau 2.41 → 2.41/0.082 × 0.81 ≈ **~23.8 measured**. This is the only path in this report that reaches 25 with margin, and it still needs Approach 1 to land at ≥ 4 GB/s effective.

## Recommendation
Implement Approach 1 first.
1. Read the expert read path (`crates/engine/src`, grep for the expert file reader) and record the current request shape per layer per verify.
2. Run the standalone read microbenchmark described above (disk only, no model, no engine lock). Kill if < 3.5 GB/s effective.
3. If it passes, write a spec for the expert-major re-pack and per-layer coalesced reads, with an A/B on ABAB medians and a greedy token-identity test.
4. Only then evaluate Approach 2 stacked on top, using the routing-agreement check from its kill test.

## Caveats
- All estimates use the spec's step model; the 0.81 calibration is a single point (17.7 vs 21.8). The spread on this box is 3.7–6.4 tok/s (AGENTS.md §10.2 #5), so any single run is not a result.
- The "perfect-foresight ceiling ~20" in `spec.md` is inconsistent with the 123 ms step model as I read it (zero SSD wait gives ~31 raw). I did not reconcile this; it should be checked before the spec is written.
- I did not read the prior reports (`splash-ssd-stall-rootcause/report.md` is not present in that folder; `splash-new-approach-r1` spec only). Dead-list checks are against the spec's list, not the ledger file.
