# Spec 87 — agy idea loop toward 20 tok/s (exact, ≤ 10.7 GB)

## Goal
Find and measure decode speedups for splash-chat until steady decode reaches 20 tok/s in multi-turn sampled
chat (tg4), with output unchanged and memory ≤ 10.70 GB. agy proposes; the coordinator verifies each idea
before any build; agy implements and measures one verified idea per round.

## Non-goals / restrictions
- Exact output: greedy bitwise-identical; sampled distribution-exact. No quantization change, no KV quantization.
- Steady footprint ≤ 10.70 GB, swap growth 0, `assert_config.sh` PASS.
- No new or external hardware of any kind (AGENTS.md §8). No retraining of the drafter unless the user says so
  (spec 80 T4 is paused by the user).
- Ideas already measured as ≈ 0 or loss must not be re-proposed without a new mechanism: see
  `spec/ideas-25tps/85-ssd-saturation/research/t1r-report.md` §2b and §4, and spec 85 T2a/T2b/T2c, spec 86.
- New behaviour behind a default-off `SPLASH_*` flag.

## Requirements
- R1 Each round: agy returns ≥ 8 ideas, each with mechanism, expected tok/s gain, the cheapest test, and
  which measured result it contradicts or relies on.
- R2 The coordinator verifies the top ideas (by reading the code and the prior evidence) and keeps only those
  with a plausible mechanism not already killed.
- R3 agy implements exactly one verified idea per round behind a flag, runs ABAB ≥ 5 tg4 (run69.py), identity
  (test_integration.py), and a sabotage run.
- R4 KEEP only if the median gain exceeds the observed spread. Otherwise KILL and record it.
- R5 Stop when a KEEP chain reaches median ≥ 20 tok/s consistently, or when the idea pool is exhausted (then report).

## Acceptance criteria
- Measured ABAB median ≥ 20 tok/s at the standing config, identity PASS, footprint ≤ 10.70 GB, swap 0.
- Every round's verdict is recorded in its own `implementation_notes.md`.

## Open questions
- Is 20 tok/s reachable exactly at 10.7 GB at all? Current measured best is ~11.3 (spec 85). Unknown; the loop tests it.
