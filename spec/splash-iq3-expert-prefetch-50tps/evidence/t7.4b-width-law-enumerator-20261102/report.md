# T7.4b — finite sampled-width stopping-law enumerator

Date: 2026-11-02. Tool: `tools/iq3_verify_stopping_analysis.rb`; tests: `test/iq3_verify_stopping_analysis_test.rb`. No model or GPU was loaded.

## Enumerator

The Ruby tool ports the one-lane `draft_verify_rows` selection objective and the initial DFlash acceptance prior / VerifyBudget seed cost curve. It enumerates a seven-position Markov proposal chain with 16 candidate ranks. At each position the top candidate has confidence `c`, and each remaining candidate receives `(1-c)/15`, so the distribution's exact maximum probability equals the confidence passed to the selector. Candidate rank 0 is state A; other ranks form B. Later proposal distributions and confidences condition on the previous selected rank, matching the relevant dependency in `draft_select_dflash`.

The exactness controls set the target distribution equal to the proposal distribution (`p=q`), making every proposed token pass `p/q`. A fixed width returns the proposed prefix plus the target bonus; a prefix policy selects a fixed width from already-committed state X0; the future-conditioned control chooses whether to include X1 based on X1 itself. The model separately calculates the simple p=q A/B filter whose A output probability is 3/4.

## Results

- Target `P(X1=A)`: 0.3158095487.
- Fixed widths 2 and 6: `P(output[1]=A)` equals 0.3158095487.
- Width chosen from committed X0: 0.3158095487.
- Future-conditioned width: 0.5318834264.
- Source-faithful initial DFlash `draft_verify_rows` selection: row-count masses `{2: 0.7313847650, 5: 0.0505673658, 6: 0.2180478692}` and `P(output[1]=A)=0.4995935276`.
- Naive p=q A/B filter: `P(A)=0.75`.

The source-faithful auto selector result independently reproduces T7.4a. It is a constructed valid distribution, not a live model observation. It establishes that the current post-proposal objective is not generally an exact sampled policy. Fixed/prefix controls demonstrate a safe policy class, not a measured throughput improvement.

## Tests and fail-first checks

Command: `ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_verify_stopping_analysis_test.rb` — 7 runs, 15 assertions, all pass. Both tool and test pass `ruby -c`; `git diff --check` passes.

Each sabotage was applied alone, its focused test was run, and the code was restored before the next case:

| Broken invariant | Observed failure |
|---|---|
| Seed-cost curve replaced with a constant | Expected `[0.6, 0.69, 0.77, 0.85, 0.8875, 0.925, 0.9625, 1.0]`; received all `1.0`. |
| Fixed-width second output forced to zero | Expected target marginal 0.3158095487; received 0.0. |
| Prefix policy changed to inspect X1 | Expected target marginal 0.3158095487; received 0.0997356711. |
| Auto row selector forced to constant 2 | Expected row masses at 2/5/6; received `{2: 1.0}`. |
| Future-conditioned continuation removed | Expected 0.5318834264; received 0.3158095487. |
| A/B filter's accepted-A mass omitted | Expected 0.75; received 0.5. |
| Impossible confidence 0.01 admitted | Expected `IQ3VerifyStoppingAnalysis::Error`; no error was raised. |

These checks demonstrate that the focused tests detect the named mathematical errors. They do not test the native Metal kernel or establish the live model's empirical token distribution.

## Decision

Do not use `SPLASH_VERIFY_ROWS=auto` as an exact sampled-decoding policy. The next task should make sampled auto mode use a width fixed before the new proposal draws (or a separately derived stopping law), retain greedy auto behavior, and verify the actual runtime call path. This is a correctness requirement, not evidence of a speedup. T7.4c should measure the safe static policy against the best supported control before claiming any throughput benefit.
