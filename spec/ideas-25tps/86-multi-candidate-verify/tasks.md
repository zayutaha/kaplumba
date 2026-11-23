# Spec 86 — Tasks (DRAFT, nothing started)

Status key: [ ] todo, [x] done (add commit hash), [K] killed by a gate. Update this file after every task (AGENTS §3.3).

## T0 — go/no-go (offline, no engine, no model load)

- [ ] **T0.1** Rebuild the offline calculator under `spec/ideas-25tps/86-multi-candidate-verify/tools/`
  (the spec 70 T7 script lived in `~/.kaplumba/dev/wt-70-t7`, now gone). Read the record format from
  `spec/ideas-25tps/68-draft-proofreader/tools/` first.
  Test: parses `~/.kaplumba/data/draft-proofreader/` and fails loudly on a record-count mismatch (sabotage: change
  the expected count, see it fail).
- [ ] **T0.2** Implement three counting rules over the same cycles, W = 2, 3, 4 rows, k = 1, 2, 4, 8:
  (a) shipped chain rule; (b) stop-on-non-chain with k candidates (RRSw, without replacement); (c) continuation
  into a child row (upper bound, needs extra rows, reported only to show the cost).
  Output: τ and rows per cycle per cell, labelled MEASURED (chain, W=2) / ESTIMATE (rest).
  Test: rule (a) must reproduce τ(k=1,W=2) = 1.7131 (spec 70 T7 figure); if it does not, stop and report.
  Sabotage: make (b) continue after a non-chain accept; the Δτ(b)-(a) must become positive. Record the failure.
- [ ] **T0.3** Exactness self-test of the RRSw rule (|V| = 6, random p, q, 1e6 draws, 3σ). Sabotage: skip the residual
  renormalisation; expect FAIL with the max|z| line. Record the message in `implementation_notes.md`.
- [ ] **T0.4** Byte check from existing numbers only: τ per MB at S_REF vs the candidate arms, using spec 76
  `evidence/report.md` (no new run). Output one table, DERIVED.
- [ ] **T0.5** Go/no-go decision written into `implementation_notes.md`. GO only if (b) − (a) ≥ +5.25% at flat rows
  (≤ 4 rows) AND T0.2 shows the gain comes from a rule reachable with the chain row set. Expected outcome (DERIVED,
  plan.md §1): **KILL**, Δτ = 0 for (b). If KILL, close the spec and do not start E1.

## E — engine (only after T0 GO; each task needs its own go-ahead)

- [ ] **E1** Parse `SPLASH_VERIFY_CANDIDATES` in `runtime/model/VerifyBudget.cpp` (near :129). Default off.
  Test: unset/0/invalid/k values; sabotage: invert the default, expect the unit test to fail.
- [ ] **E2** Add `accept_sampled_lane_candidates` in `runtime/metal/kernels/decode/sampling.metal` (near :1649) behind
  the flag. Test: with flag off, output buffers byte-identical to the baseline; sabotage: drop the stop after a
  non-chain accept, expect the greedy/sampled comparison to fail.
- [ ] **E3** Wire buffers through `decode_accept_dflash` (:1839/:1860) and `Runtime.cpp` (encodeBatchAcceptance :2897).
  Assert rows per lane ≤ 4 with the flag on (sabotage: raise the cap, expect the assert).
- [ ] **E4** Greedy identity: token-identical output vs baseline on the fixed prompt set, flag off and on.
  Sabotage: change one candidate's comparison; expect a token diff.
- [ ] **E5** Sampled distribution test on the engine path (same brute-force idea as T0.3, on real logits from a
  tiny fixture). Sabotage: as T0.3.
- [ ] **E6** A/B at 10.7 GB via `gpujob.py` only, ABAB ≥3 pairs, medians and spread, bytes/cycle column.
  Pass: median tg/s gain ≥ +5% with non-overlapping spread AND bytes flat (±1% of 746.7 MB).
- [ ] **E7** Memory: `/usr/bin/time -l` footprint at 8k; must be ≤ 10.70 GB and not above baseline.

## Done criteria

Spec closes only when T0.5 is written and either E1–E7 pass (acceptance A1–A5 in spec.md) or the gate is KILL
with numbers recorded. Open questions Q1–Q7 in spec.md must be closed or waived.
