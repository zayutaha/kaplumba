# T7.4a — DFlash verify-width sampled-law audit

Date: 2026-11-02. Source tree: `/private/tmp/splash-s2-integrated`, clean at `c096d3554518b9a104cc6b664f966c67af7f4c3e`.

## Source dataflow

In `runtime/metal/kernels/decode/sampling.metal:1318-1387`, `draft_select_dflash` walks candidate positions. At each position it scores candidates using the edge row selected by `predecessor_index` (`:1341-1347`), writes `confidence[position]` from that candidate distribution (`:1348-1356`), samples the proposal using `uniforms[SPLASH_UNIFORM_PROPOSALS + position]` (`:1358-1379`), then sets the predecessor index to that sampled candidate (`:1386-1387`). Consequently confidence at position `j+1` can depend on the realized draft token at position `j`.

`draft_verify_rows` consumes the confidence vector for every position and chooses the total row count by globally maximizing expected retained tokens divided by the configured cost (`sampling.metal:1391-1447`). Runtime auto mode supplies the learned acceptance parameters and row-cost table, then dispatches this selector (`runtime/model/Runtime.cpp:2141-2163`). On a fresh unconstrained one-lane instance with `SPLASH_VERIFY_PRIOR=dflash`, the initial slope/intercepts are `{0.7; 0.6,0.5,0.4,0.3,0.2,0.1,0}` (`VerifyBudget.cpp:80-95`), and the one-lane cost seed is `{0.60,0.69,0.85,1.0}` at row knots `{1,2,4,8}` (`VerifyBudget.cpp:13-20,99-109`). Before learned observations, all cycles except each 32nd use this model (`VerifyBudget.cpp:156-158`).

For a sampled lane, accepted draft proposals pass with probability `min(1,p/q)` and stop at the first rejection (`sampling.metal:1497-1509`); retained outputs are capped by selected verify rows (`sampling.metal:1689-1704`). If target and draft distributions match (`p=q`), every proposal is accepted. A fixed row count then emits the correct draft prefix and target bonus. A count selected from the realized proposal path need not.

## Source-faithful finite counterexample

This is a mathematical counterexample for the selector's initial DFlash prior and one-lane seed cost, not a live model measurement. A 16-candidate categorical draft distribution can realize any confidence in `[1/16,1]`: give its top candidate probability `c` and each remaining candidate `(1-c)/15`. Let candidate rank 0 be state A and ranks 1–15 be state B. The target uses the same conditional distribution as the draft at every position, so `p=q` and all proposed tokens are accepted.

The position-0 and position-1 confidences are fixed at `0.11741774487820511` and `0.31580954873382344`. For positions 2–6, confidence follows the preceding selected rank: rank 0 uses `[0.8505608397095354,0.811747960716109,0.9381947090532063,0.7039154105405007,0.897170956033643]`; ranks 1–15 use `[0.14135681607772285,0.5214204984841093,0.1328036056232999,0.16115349272175872,0.7272048954772754]`. The top-ranked candidate is A after predecessor A and B after predecessor B; the residual 15 candidates share the remaining mass. This follows the Metal selector's dependence on the preceding selected candidate.

Exact enumeration of this 2-state Markov chain and the `draft_verify_rows` objective gives:

| Verify rows | Probability |
|---:|---:|
| 2 | 0.7313847650 |
| 5 | 0.0505673658 |
| 6 | 0.2180478692 |

The selector verifies proposal position 1 in 26.86152350% of paths. Because row count 2 stops after proposal 0 and draws the target bonus for output 2, but rows 5/6 emit proposal 1, this decision is correlated with that proposal. Target `P(output[1]=A)` is 0.3158095487; the selected-width process yields 0.4995935276 (bias +0.1837839788), despite `p=q`. Fixed-width speculative sampling does not have this shift.

The calculation was first run as an ephemeral Ruby enumeration while auditing the source. T7.4b will replace it with a checked-in enumerator and regression tests, including fail-first sabotage. Therefore this report does not yet claim test coverage or a live sampled-output regression.

## Decision gate

Auto mode currently has no demonstrated exact joint stopping law for sampled generation, and the constructed valid selector input gives an explicit bias. Do not rely on confidence-driven auto row selection for the sampled exactness claim until a full proof or a pre-draw safe policy is implemented and validated. Greedy auto measurements are unaffected by this sampling-law counterexample. No runtime source was changed in this audit.
