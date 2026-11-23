# Spec 86 — Plan (DRAFT)

Labels: **MEASURED** (taken from a run, with source), **DERIVED** (arithmetic on MEASURED inputs, stated), **GUESS**
(no number behind it). Paths repo-relative to `/Users/zayaantaha/coding/kaplumba/` unless absolute.

## 1. Key derivation: why the stop-on-non-chain rule gives no τ lift

Notation: a cycle has rows 0..W-1; row r is the target distribution for position r; drafts d1..d_{W-1} are the chain.
τ = tokens committed per cycle. Shipped rule: accept d_{r} while `u*q < p`; the first rejected row emits a
correction sample; the last row emits a bonus (`output_tokens`, `finish_acceptance`, sampling.metal:1631, 1649-1672).

- Shipped: committed = 1 + (number of accepted drafts in the prefix). Each cycle emits exactly one non-draft token.
- Stop-on-non-chain (I21 as named in `t1r-report.md` §4 rank 1): at the first rejected position, test the candidates
  without replacement; if one is accepted, emit it and end the cycle. The emitted token occupies the slot the
  correction would have taken.
- Therefore committed count = 1 + (accepted chain prefix) **in both cases**. **Δτ = 0 by construction (DERIVED).**
  Candidate acceptance changes *which* token is emitted (still exact by the RRSw rule), not *how many*.

The T7 offline bound (spec 70, `implementation_notes.md:30-41`) reports τ(k=4,W=2)=1.7842 vs τ(k=1,W=2)=1.7131
(+4.2%), and W≥3 ESTIMATE up to +7.5%. That lift is only reachable if a candidate accept **continues** into the
candidate's own child row. That needs a row the chain never verified. The exact-review kill
(`work/w2/w2-I21-exac.md`, git HEAD) says the same: "stop on non-chain accept is the only exact fix ... collapses the gain".

Cost of the continuation row, using MEASURED spec 76 numbers (`spec/ideas-25tps/76-forced-rows-sweep/evidence/report.md`):

| arm | rows | τ | MB/cycle | τ per MB |
|---|---|---|---|---|
| S_K2 | 2 | 1.789 | 646.4 | 0.00277 |
| S_REF (shipped adaptive) | ~2.55 | 2.269 | 746.7 | **0.00304** |
| S_K3 | 3 | 2.384 | 847.3 | 0.00281 |
| S_K8 | 8 | 3.193 | 1772.9 | 0.00180 |

Marginal row = ~196 MB/cycle (MEASURED fit 222 + 196·K). Break-even τ gain for +1 row at today's τ/MB:
196 × 0.00304 = **0.60 τ** (DERIVED). The best one-row continuation is +0.071 τ (T7 W=2, ESTIMATE-level). Using
tok/s ∝ τ/bytes (idle held fixed, a simplification): (2.269+0.071)/(746.7+196) ÷ 0.00304 = **0.82, i.e. about −18%**
(DERIVED, upper bound for the branch). So a one-extra-row continuation loses tok/s. Tree-shaped rows are the killed
family (spec 73 D15: union 2.09x, +0.5–0.6 GB/cycle; `work/w0/w0-F8d-a.md:19`).

Conclusion carried into the spec: **with rows ≤ 4 and flat bytes, I21 has zero τ gain, so zero tok/s gain (DERIVED).**
`t1r-report.md` §4 (+0.2 to +0.6 tok/s) does not survive this counting. T0 confirms or refutes this on data.

## 2. Ceiling check (what 18 tok/s would need)

- From `t1r-report.md` §3: perfect SSD at today's bytes and τ gives 15.7 tok/s (DERIVED). Reaching 18 needs
  ~12% fewer bytes **and** a τ gain (`t1r-report.md` §0). A zero τ gain cannot supply the τ part.
- A perfect drafter, K=8, flat bytes: 17.9 tok/s on the current duty cycle (DERIVED, `t1r-report.md` §3,
  `spec/ideas-25tps/76-forced-rows-sweep/evidence/report.md:20`). Not reachable with 4 rows (spec 76 check A).

## 3. Data flow (engine, as found in `~/.kaplumba/dev/wt-85-ssd`, branch agent/85-ssd @ 9315894)

```text
draft:   draft_select_dflash (sampling.metal:1359) -> 7 positions x 16 candidates
         (tokens, q_probs, confidence)               [SPLASH_DRAFT_CANDIDATES 16, ExecutionGeometry.h:46]
rows:    VerifyBudget picks rows per lane (VerifyBudget.hpp:77 kSampledMaxRows=4;
         Runtime.cpp:2718-2760 row choice; draft_verify_rows sampling.metal:1537)
verify:  target forward over 8-row tile (rows 1..R used)   [Runtime.cpp encodeTargetVerifyBatchPolicy]
accept:  decode_accept_dflash (sampling.metal:1839) -> accept_sampled_lane (1649)
         chain token only: uniform*q < p ; correction/bonus from row
commit:  Runtime.cpp:2982-3056 (AcceptedCount, laneResult.accepted), labels 3071-3090
```

## 4. File and module touchpoints (engine only if T0 = GO)

| file (line refs in wt-85-ssd) | current behaviour | intended change (only if GO) |
|---|---|---|
| `runtime/metal/abi/ExecutionGeometry.h:5-6,46` | Positions 7, query rows 8, candidates 16 | none (read only) |
| `runtime/metal/abi/Sampling.h:13-20,86-91` | uniform layout; `TargetVocabularyRow` carries only the chain token's `draft_probability` | add per-candidate target probability slots behind the flag |
| `runtime/metal/kernels/decode/sampling.metal:1612,1631,1649-1672` | `sparse_lookup`, `finish_acceptance`, single-candidate accept | new `accept_sampled_lane_candidates` behind flag: after a chain rejection, RRSw over the 16 candidates; stop after a non-chain accept |
| `runtime/metal/kernels/decode/sampling.metal:1839,1860` | `decode_accept_dflash` call site | pass flag and candidate buffers |
| `runtime/model/VerifyBudget.hpp:58,77,118-127,133,150` | row chooser, cap 4, env flags | read `SPLASH_VERIFY_CANDIDATES`; no row-count change |
| `runtime/model/VerifyBudget.cpp:85,108,125-134,154,241` | env parsing (`SPLASH_VERIFY_*`) | parse the new flag, default off |
| `runtime/model/Runtime.cpp:575,2718-2760,2897,2946-2956,3046-3056,3071-3090,3150-3162` | row choice, acceptance encode, commit, labels | wire candidate buffers, keep chain labels unchanged |
| new `spec/ideas-25tps/86-multi-candidate-verify/tools/` | none | offline calculator (T0) |

Candidate outputs already exist (16 per position, `kDraftCandidates`, sampling.metal:169, 282-286), so the byte cost
of candidates is ~0 (DERIVED; `work/w2/w2-I21-hist.md`). The cost is in row count, which this spec does not change.

## 5. Interfaces and formats

- Flag: `SPLASH_VERIFY_CANDIDATES=<k>` (default unset = off). Parsed in `VerifyBudget` next to
  `SPLASH_VERIFY_SAMPLED_MAX_ROWS` (VerifyBudget.cpp:129).
- Offline dataset: `~/.kaplumba/data/draft-proofreader/{draft_reference.bin, chunk-00000.bin, index.json}` (present,
  checked 2026-11-23). Record format: spec 68 tools (`spec/ideas-25tps/68-draft-proofreader/tools/`, to be checked
  in T0.1). Do not edit anything under `~/.kaplumba/data/`.
- Trace: add `candidate_accepts` to the decode trace (`DecodeTrace.hpp`) so the on-engine τ split is measurable.

## 6. Sequencing and dependencies

1. T0.x offline gate (no engine, no model). **Go/no-go.**
2. Only if GO: E1 flag parse (unit test), E2 kernel (sabotage), E3 wiring, E4 greedy identity, E5 sampled
   distribution test, E6 A/B at 10.7 GB, E7 memory proof.
3. Each task commits separately with `spec/86-multi-candidate-verify: Tn <text>` (AGENTS §4.2).

## 7. Risks and fallbacks

- R-a (dominant): zero τ gain (DERIVED). Fallback: close as KILL at T0, record numbers in `implementation_notes.md`.
- R-b: the offline dataset is not representative (≈15 GB-era drafter, `FACTS.md:104-106` per spec 73; spec 76 α1 0.755
  vs spec 70 1.95 τ). Fallback: re-measure on a live trace, one model process, via `gpujob.py`.
- R-c: greedy analogue (Q4) may give no lift at all (argmax candidate can only tie the chain).
- R-d: the flag wiring touches `Runtime.cpp` (4882 lines); a sampled-lane label change would corrupt the row chooser.
  Keep chain labels unchanged (sabotage test E3).
- R-e: memory. No new buffers are planned; re-check footprint at 8k (`memory_proof.rs`) before any A/B.

## 8. Requirement → task mapping

| requirement | tasks |
|---|---|
| R1 go/no-go | T0.1, T0.2, T0.3, T0.4, T0.5 |
| R2 flag default-off | E1, E3 |
| R3 exact RRSw with stop | E2, E5 |
| R4 rows ≤ 4, flat bytes | E3 (assert rows), E6 (bytes column) |
| R5 sabotage | every T0 and E task has a sabotage step |
| R6 A/B at 10.7 GB | E6, E7 |
