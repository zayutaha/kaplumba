# Spec 75 — four cheap falsification tests from the Fable review (2026-11-22)

## Goal
Decide, with cheap offline or single-run tests, whether any of the four exact ideas left after the Fable review (spec
73 `FABLE-PROMPT.md` and its two answers) is worth building. Target metric: decode tg/s, sampled multi-turn, at the
10.7 GB config (live baseline 11.38, spec 74 T0). Fable's corrected ceiling for all four stacked is ~14–16 tok/s live.
The user asked for the four tests, run by agy workers.

## Restrictions
- Exactness (spec 73 R1), memory ≤10.7 GB, no new hardware, no drafter retraining.
- Workers never commit, never edit engine source, and never build the shipped engine.
- Model runs only via `bench_common/gpujob.py` with `--expert-memory 4950M` and `assert_config.sh`. Only T4 may load
  the model.
- Ledger for every tok/s claim: `tok/s = τ·1000/(MB/4.25 + idle)`, with τ = 2.43, baseline 745 MB/cycle and idle
  25.3 ms (= 12.1 model; live/model ratio 0.94). State the inputs.

## Requirements (one test each; each must include a sabotage that shows the test can fail)
- R1 (T1, adaptive verify length). Per draft row k: its marginal physical MB (experts not needed by rows < k, priced
  by the calibrated cache model) against its acceptance probability. Report:
  - fixed R = 2…8;
  - an oracle per-cycle R (knows acceptance);
  - ≥1 realisable per-cycle R rule using only information available before the verify (draft probabilities if
    obtainable, the previous cycle's acceptance, …).
  Pass: realisable ≥ +5% model tok/s. Kill: < +2%.
- R2 (T2, mid-pass cold-row abort). Per draft row, correlate novel physical misses in blocks 0–5 against blocks 6–47.
  Kill if Pearson r < 0.25. If r ≥ 0.40, simulate abort-at-block-5 and report the MB/cycle saved net of lost accepted
  tokens.
- R3 (T3, row invariance). Are the verify-path kernels (attention, dense GEMM/GEMV, router, MoE, norms, LM head)
  bitwise row-invariant: is row i's result identical whether it runs in a batch of 1, 3, 4 or 8 rows? This gates
  "two-wave pipeline" and "seam pre-roll of row 0". Verdict per kernel: INVARIANT / NOT / UNKNOWN, with path:line.
  Run an existing kernel test harness if there is one.
- R4 (T4, first-touch arena bypass). Simulate 2Q admission on the calibrated simulator: first-touch misses go to a
  ~16–32-slot scratch ring, and a second touch promotes into the arena. Report physical MB/cycle vs LRU/LRFU.
  Cross-check with one live run: sample `mincore` over experts.bin and arena residency from the slot trace, and
  report |arena ∩ page cache| in GB. Pass: ≥ 40 MB/cycle saved. Kill: < 15.

## Acceptance
Four reports `evidence/tN.md`, each with:
- the verdict PASS / KILL / UNCLEAR;
- numbers labelled MEASURED / DERIVED;
- the sabotage result;
- reproduction commands.
The coordinator re-runs one number per report.

## Open questions
None.
