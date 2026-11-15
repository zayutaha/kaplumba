# implementation notes — 33 resident-row-gate

Offline only: no model runs, no builds, no engine edits. Code read from `~/.kaplumba/dev/wt-stack` (read-only).
Scripts live outside the repo in `~/.kaplumba/scratch/r33/` (`replay.js` and `curve.js` are superseded; `replay2.js` is the one used).

## R1 code check (rows today, and exactness)

How rows are chosen today (wt-stack, `runtime/model/Runtime.cpp`, `encodeDraftBatchGraph` path):
- Draft proposals, acceptance confidences and the row count are all GPU work in ONE command graph. Draft selection at
  `Runtime.cpp:2570` (`draftModel.addSelection`), then the row model at `Runtime.cpp:2578-2620`:
  - `VerifyBudget::shouldUseAdaptiveRows` (`VerifyBudget.hpp`, decl) picks adaptive rows unless target-only greedy,
    sampled-without-flag, or an exploration cycle (`explores()`, every `kExploreCycles=32` cycles, `VerifyBudget.hpp`/`.cpp:207-211`).
  - Adaptive rows: `verify = {acceptance.slope, intercepts, costs(lanes, constrained), false}` (`Runtime.cpp:2590-2592`);
    the budget's `costs[R]` is a host-side linear fit (`VerifyBudget.cpp:169-205`).
  - `ops::DraftSelector::addVerifyRows` (`runtime/ops/DraftSelector.cpp:154-191`) only encodes a kernel
    `draft_verify_rows` that writes a uint32 row count per lane into the `VerifyRows` buffer from the GPU-side confidences.
    The host never sees the count before the verify forward is encoded.
- The row count is consumed on the GPU and by the expert store: `ExpertStore.cpp:898-902` ("from the rows
  `verifyRows` names when the step routes its verify rows alone"); unverified rows' expert reads are skipped (already
  noted in `ideas-25tps/26-haiku-idea-sweep/out/h1-traces.md`, "moe.metal:167-200").
- Current behaviour: rows are chosen from confidences only (`VerifyBudget` acceptance model, logit(p)=slope*logit(conf)+intercept).
  Residency is not an input today.

Exactness (the spec's claim): HOLDS, under one condition.
- Greedy: a row count changes only how far the target's own argmax chain is checked. Rows are causal, so each row's
  argmax is the same whatever the count. Tokens emitted are unchanged. Exact.
- Sampled: a prefix of the draft block is exact under rejection sampling (`VerifyBudget.hpp` header, last paragraph;
  `Runtime.cpp:2590` comment). Exact provided the stop rule does not read this cycle's target outputs or random draws
  (`VerifyBudget::sequentialRows` doc, `VerifyBudget.hpp`, same rule).
- Condition for the residency gate: its input must be history (cache state from earlier cycles) and draft-side data
  (proposal tokens). A gate that reads row K's actual routed experts is still a function of proposals only, so it is
  also exact, but those routes are computed inside the verify forward (see R2), so that gate cannot run before encode.

Verdict R1: exact by construction (greedy and sampled), confirmed against the code above. Residency-based row choice
does not change the output distribution. The blocker is timing, not exactness (R2).

Citation fixes (agy r42 turn2 §4 and spec.md):
- The spec cites `Runtime.cpp ~2587-2620`. Correct range is `Runtime.cpp:2578-2620`.
- agy cites `runtime/model/VerifyBudget.cpp:126-140` for `sequentialRows` and `runtime/model/ExpertStore.cpp:1265`
  for a slot-table lookup. Both are roughly right in the wt-stack tree (`VerifyBudget.cpp:126-140` is `sequentialRows`), but
  agy's "2.5 ms per resident row" is not supported: `spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md:93` is an op-timer
  table row (`MoE kernels ... 17.35 ms`), with no per-row cost in it. The 2.5 ms figure remains unsourced.
- Measured instead (`spec/ideas-25tps/30-verify-rows-sweep/implementation_notes.md:18`): `all` rows = cycle 237 ms vs
  112 ms, tau 2.38 vs 1.93, tg/s 9.02 vs 14.63. That is an 'all rows' measurement, not a resident-only one.
- Correction to R1: `ExpertStore.cpp:1265` is a staged-slot validation check (`block.slot[expert] != slot` ...), not a
  residency lookup used for row choice. Not relied on.

## R2 pre-encode signal and recall

Question: can row K's residency be known BEFORE its verify is encoded?

Findings (code):
- Row K's routed experts are the target's router output for row K. That exists only after the target forward reaches
  each layer for row K. The rows' tokens are the draft's proposals, which are GPU output of the same command
  (`Runtime.cpp:2570`, draft selection; proposals are produced on GPU).
- The host learns the cycle's input tokens only at the earliest host step (block 0 route): `spec/splash-token-prefetch-table/
  implementation_notes.md:6`.
- The provisional lookahead (`runtime/model/ExpertLookahead.hpp:3-15`, `:33-36`) runs on the GPU inside the cycle. It
  predicts the next layers' routes for the verify rows, but it does not exist before encode.
- So the only pre-encode signal is the token table (`SPLASH_EXPERT_TOKEN_TABLE`), which maps input tokens to experts.
  Its recall, as measured in earlier specs (not re-measured here, no model runs):
  - replay: L0 recall .40, L1/L2 .28 at steady state (`spec/splash-token-prefetch-table/implementation_notes.md:33`).
  - online 1024-token run: L0 precision .88, share of L0 misses predicted .36; L1 .70/.20; L2 .76/.22 (same file, line 33).
  - Coverage is layers 0-2 only (`implementation_notes.md:35`, "layers 4-12 ... recall ~.2-.3").
- A gate needing ALL of layers 0..L of a row resident needs ~10 routed experts per layer predicted. At per-expert
  recall .40 (L0) or .28 (L1, L2), a full-row prediction is far below the recall needed. Expected full-row prediction
  rate is an estimate from multiplying recalls (independence assumed): L0 .40 ^10 ~ 1e-4; this is a bound, not a measurement.

Cost of making the signal available (split command): the cycle is one command today (draft + verify), so getting the
draft's tokens to the host before encode means a host round trip. Measured per cycle in `spec/ideas-25tps/29-cycle-reconcile/
evidence/stats-run-d.txt` (run D, 616 cycles): pickup 1.844 ms, signal 1.663 ms, gap (engine finalize to next submit)
2.425 ms. Sum ~5.9 ms per cycle (estimate: it assumes one extra round trip; not measured as a split).

Verdict R2: NO usable pre-encode signal for rows past the anchor. Token-table recall is .28-.40 on layers 0-2 and it
covers nothing deeper. The only exact signal is the cycle's own routing, which exists only after row K has been encoded.
Both a host split (~5.9 ms/cycle estimate) and a GPU-side gate (no residency visible on GPU) are blocked. R3 measures
the ceiling of the rule with perfect (oracle) residency, which is the most any predictor could give.

Recall vs actual routing (R2 requirement): not computed as a predictor. Oracle residency is measured in R3 instead.
