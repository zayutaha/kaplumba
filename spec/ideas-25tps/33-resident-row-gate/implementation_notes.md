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
