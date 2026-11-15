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

## R3 trace replay (offline, one paired trace)

Trace: `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/` (only trace in the repo with BOTH per-row routes
(`moe-routes.jsonl.gz`) and slot residency events (`slot-events.jsonl.gz`); `t5a2-route-capture` has routes but no slot events).
Greedy, 1 lane, short workload, `decode.jsonl`: 53 decode cycles; 8 of them verified all 8 rows.

Layout facts found while replaying (these were the first wrong assumptions; recorded so nobody repeats them):
- Decode `moe-routes` `selected` is rows x 11, not rows x 10: 10 routed experts then the shared expert 512
  (`selected` length 88 = 8 x 11). Prefill is 5 x 11 = 55. Row r = `selected[11r .. 11r+9]`.
- Slot-events route id = moe-routes `number` + 1 (checked by block match on 2544/2544 decode routes).
- `verified` in decode.jsonl = rows verified including the anchor; `accepted` <= verified-1 holds in those cycles.
- The `cycles-run-d.tsv` `verify_rows` column does not match `accepted` semantics: `accepted > verify_rows-1` in
  178 of 616 decode cycles (`cycles-run-d.tsv` column 17 vs 16). Not used for acceptance.

Residency reconstruction: resident = `slot_published` minus `slot_claim` evictions (`evicted_block`, `evicted_expert`),
in event order. Cycle-start state = snapshot at the first decode `route_begin` of the cycle.
Self-checks (script `~/.kaplumba/scratch/r33/replay2.js`): route hits 42663 of 42663 resident at event time; route misses
14867 of 14867 not resident; mapping 2544/2544; every decode route's hit set is a subset of the verified rows' experts (2544/2544).

Replay rule: candidate row = the first unverified row V (0-based). Admit at depth L iff all 10 routed experts of row V
in blocks 0..L are resident at cycle start (no extra reads, by definition). Cycles: 51 with route data, 43 with V < 8 (eligible).

Results (`replay2.json`, L = 0..47):
| L (blocks 0..L) | admitted cycles | fraction of eligible |
|---|---:|---:|
| 0 | 5 | 0.116 |
| 1, 2, 4, 8, 12, 16, 24, 32, 47 | 0 | 0.000 |

- Extra demand misses in admitted cycles: 0 (L=0).
- Full-row residency at cycle start, over all 48 blocks: row0 .313, row1 .271, row2 .237, row3 .217, row4 .163, row5 .140, row6 .137, row7 .110.
- Candidate-row residency per block: block0 .11, block1 .04 (the L=0 admissions die at block 1).
- Oracle hit rate: 41153 of 42663 decode route hits (96.5%) were resident at cycle start. Hit rate is high per expert;
  the gate needs 10 experts x (L+1) blocks at once, which is what fails.
- Tau: decode.jsonl mean retained tokens per cycle 2.434 (53 cycles); mean accepted 1.698.
- Tau ceiling: an admitted row adds at most one accepted token per cycle, and only in cycles where all verified proposals
  were accepted. Of the 5 admitted L=0 cycles, 3 had accepted = verified-1. Ceiling (assumes the extra row is always
  accepted and costs nothing): +3 / 53 = +0.057 tokens per cycle = +2.3% of 2.434 (this trace).
- For reference, agy's kill threshold is +0.15 tokens per cycle (spec.md; agy projected +0.25, 1.90 -> 2.15). Ceiling is below it.

Caveat: one trace, one request, greedy, 53 cycles. Admission counts are small (5 cycles at L=0). The result is a
ceiling, so more data cannot make the decision go the other way unless a different workload has far higher full-row
residency. Only one trace in the repo has slot events (`find spec -name "slot-events*"` returns just this file), so no sampled or longer trace was checked.

## R4 projection and go/kill

Baseline (decode cycles, sampled, 58-token prompt, 1200 tokens; `spec/ideas-25tps/29-cycle-reconcile/evidence/stats-run-d.txt`):
- tau = 1.945 tokens per cycle (`tok` mean), cycle wall = 126.6 ms (`wall` mean). Baseline tg/s = 1.945 / 0.1266 = 15.36 (computed).

Ceiling (zero-cost admission, every admitted row accepted; from R3):
- tau +0.057 tokens per cycle (3 / 53). New tau = 2.002. Same cycle time: 2.002 / 0.1266 = 15.81 tg/s = +2.9% (computed).
- On the trace's own tau (2.434), the same ceiling is +2.3%.

Cost that the ceiling leaves out:
- The gate needs the draft tokens before encode, i.e. a host round trip per cycle. Measured components (run D, `stats-run-d.txt`
  and `reconcile.md` section 1): pickup 1.844 + signal 1.663 + finalize-to-submit gap 2.425 = ~5.9 ms per cycle.
  If a split costs that much, the cycle is 126.6 -> ~132.5 ms (estimate, not measured as a split):
  2.002 / 0.1325 = 15.11 tg/s = -1.7% (computed, labelled estimate).
- Per-row GPU cost of an admitted row: not measured here, and not needed. The ceiling is already below the threshold at zero cost.
  agy's 2.5 ms per row is not sourced (see R1 corrections).

Gate: go only if >= +5% (spec.md R4). Ceiling +2.9% (zero cost), and about -1.7% with the split (estimate). Both below +5%.
Also below agy's own kill threshold of +0.15 tokens per cycle (ceiling +0.057).

Decision: KILL.
- Why it fails, in one line each:
  1. Exact by construction (R1), so exactness is not the blocker.
  2. No pre-encode signal past the anchor (R2): the only one (token table) covers layers 0-2 at recall .28-.40.
  3. Measured residency: a row is fully resident in layer 0 only in 5 of 43 eligible cycles, and in layers 0..1 or deeper in 0 of 43 (R3).
  4. Even with oracle residency, tau rises +0.057 (+2.9% tg/s), under the +5% gate (R4).
- agy's estimate (45% of cycles resident, tau 1.90 -> 2.15, +22.5% tg/s) is contradicted by the trace: 11.6% at L=0 and 0% at L>=1.
  agy's "45%" was labelled a GUESS in the agy notes (`~/.kaplumba/scratch/research/agy/r42/turn2-full.md:143`).

What could reopen it (not done, not in scope): a predictor of full-row routes for depth >= 1 with recall far above the token
table's (none exists in the repo), or a cheaper admission that does not need the host round trip. Neither is on the table.

Dead ends recorded:
- Replay on the `t5a2-route-capture` trace: not possible (no slot events).
- `cycles-run-d.tsv` for acceptance: column mismatch (see R3). Use decode.jsonl.

Commands (offline, no model):
- `node ~/.kaplumba/scratch/r33/replay2.js /Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128`
  writes `~/.kaplumba/scratch/r33/replay2.json`.
- `replay.js` and `curve.js` in the same folder are earlier versions with the wrong route layout (stride 10, id = number) and are not valid results.
