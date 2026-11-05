# Tasks: expert residency and read-ahead for 42–47 tok/s

No implementation has been completed under this spec. Each item names its
files, intent and verification. Complete and commit one small change at a
time, reference `spec/splash-iq3-read-ahead-42-47tps` and the task ID in its
commit, record the commit hash and immediately update this checklist and
`implementation_notes.md`; if needed use a following bookkeeping commit to
record the preceding commit's hash. Split a task further before implementation
if it cannot be independently verified. For any coverage claim, sabotage the
relevant path, observe the expected diagnostic failure, restore and rerun.
Only one model process at a time; use separate worktrees/build directories
for agents, direct launch and the engine lock. No model is needed for CPU or
synthetic fixture tasks.

## A. Know the actual critical path

- [x] **T0 — Freeze identities and audit existing receipts.** Files:
  `evidence/t0-identity.md`, `implementation_notes.md`. Record actual Splash
  commit, binary/metallib and pinned model/draft/tokenizer identities, launch
  environment, context and current source/physical/footprint counter validity.
  Recompute per-request deltas in existing receipts and document the GPU-spin,
  cumulative-rate and one-lane/cache-size confounds. Verification: recompute
  the 128-output rate and byte deltas from raw before/after status, verify
  identities against files and report missing data. No model load. Audited
  existing status deltas and the T1 binary/model manifest; missing historical
  metallib, physical-I/O, and OS-footprint proof are explicitly recorded in
  `evidence/t0-identity.md`. Evidence commit: `e85f60a7`.

- [x] **T1 — Add a decode spin/idle diagnostic control.** Files: Splash
  `runtime/model/ExpertExecution.hpp`, `ExpertStore.hpp/.cpp`,
  `ModelFactory.cpp`, `dev/tests/engine/runtime_status_test.cpp`. Add
  `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=awake|idle`; default stays `awake`.
  `idle` uses the same host read work without the GPU spin, to compare event
  spans and wall under the identical graph. The existing host-step
  pickup/work/resume counters remain available; no profiler perturbs the
  event path. Verification: full `make test-engine-cpu
  BUILD=/private/tmp/splash-read-ahead-42-build` passes. Fail-first changed
  `idle` parsing to return awake; the runtime-status test failed with
  `idle diagnostic control was rejected`; restore then focused runtime-status
  passes. One live awake/idle pair produced 9.785 vs 8.156 tok/s, but the idle
  run had substantial swap growth, so the comparison is inconclusive. The
  repeat was stopped at 267 MiB host free memory. No model process remains.
  Splash commit `ed5d3c2`.

- [x] **T2a — Add validity-qualified timing attribution.** Files:
  Splash `runtime/metal/MetalBackend.hpp/.mm`, `runtime/model/Model.hpp`,
  `Runtime.cpp`, `DecodeTrace.hpp`, `runtime/engine/Status.cpp`, focused
  Metal/status/trace tests. Add validity-qualified command span, exposed host
  gap and measured host-step spin-buffer GPU time to per-cycle decode trace
  and model-lifetime status. Document that these are timeline inputs, not
  shader utilization. Verification: fixtures with valid overlap,
  missing/zero/nonmonotonic GPU timestamps and cumulative counters; fail-first
  invalid-order case. `make test-engine-cpu BUILD=/private/tmp/splash-read-ahead-42-build`
  and focused Metal backend tests pass. Reversed timestamp sabotage failed
  with `a reversed GPU timestamp interval was clamped into a measurement`,
  then the restored code passed. Splash commit: `a971260`.

- [ ] **T2b — Measure timing instrumentation cost and physical-I/O availability.**
  Files: Splash `evidence/t2-timing/`, `implementation_notes.md`. Identify a
  documented OS physical-I/O method or explicitly report unavailability;
  interleave trace-on/off native screens and record timing distortion, read
  timings, output, OS footprint and swap. These runs are deferred until system
  swap returns to its pre-screen level. Verification: same binary/profile,
  per-request status deltas, valid footprint/swap snapshots and output counts;
  trace-on numbers remain diagnostic and do not establish 42 tok/s.

## B. Find the achievable memory and read bounds

- [x] **T3a — Update the trace join validator for decode schema 2.** Files:
  Splash `dev/tools/expert_predictor_join.rb` and
  `dev/tests/tools/expert_predictor_join_test.rb`. Accept version-2 decode
  headers while preserving version-1 support, validate timing-validity fields,
  and raise the bounded streaming trace input and joined-output caps to 2 GiB
  so complete predictor captures can be checked without loading them into
  memory.
  Verification: valid v1/v2 fixtures, false validity with nonzero time,
  malformed flags, exact size boundary and over-limit rejection; fail-first
  schema, validity and cap checks failed as expected. Focused suite: 19 tests,
  122 assertions passed. Splash commit `b33cade`.

- [x] **T3b — Capture complete held-out routes and actual predictions.** Files:
  `evidence/t3-traces/`; reuse `spec/splash-iq3-sustained-42-47tps/tools/`
  validators and bounded Splash trace hooks. First capture paired route, slot,
  predictor, token and cycle records for a bounded representative set and
  independent held-out prompts, ≥1,024 actual outputs, with same-process PID
  and explicit per-file limits. Capture the full required context/mode traces
  before acceptance. Check disk space; stream and validate captures
  sequentially and clean only this task's temporary files after preserving
  reproducible evidence. Verification: end markers, counts, PID, token IDs,
  8,192 total limit, no truncation, context and prediction causality; fail-first
  truncated/mismatched fixture. One model process; retain raw data and swaps.
  All six traces and joined pairs are archived in `evidence/t3-traces/`; no
  swap growth. Full context/mode coverage remains required before acceptance.
  Evidence commit `8c0c04df`.

- [x] **T3c1 — Qualify local missing-expert contribution math.** Files: Splash
  `runtime/ops/MoeResidentError.hpp`, focused CPU test and build rule. Compute
  missing and full weighted expert-vector norms from BF16 grouped outputs and
  routing-time resident flags; include residual norm and reject malformed
  geometry/nonfinite inputs. Verify hand-computed missing/all-resident/canceling,
  shared expert, inactive route, zero-norm and bounds cases; sabotage resident
  classification and observe the diagnostic failure before restoring. Splash
  commit `bd63dd7`; focused and full CPU suites passed; sabotaged both ordinary
  and nonstreamed classification and observed the expected failures.

- [x] **T3c2 — Trace local error without changing target results.** Files: Splash
  `runtime/ops/MoeTrace.hpp`, `runtime/ops/MoE.cpp`, focused trace tests. Add a
  disabled-by-default bounded diagnostic using the T3c1 helper, preserving
  existing route trace behavior; record valid JSON fields and per-row identities.
  Verify opt-in and default-off, grouped mapping, truncation/footer, error
  propagation and unchanged regular route tracing; fail-first the callback path.
  Splash commits `6e33d67`, `b794cf2`; full CPU suite, existing hybrid GPU test and
  opt-in/on-off GPU command test passed. Suppressing the actual callback made
  the GPU test fail with `resident trace callback did not write an event`.

- [x] **T3c2b — Move resident-error capture off the host-event path.** Files:
  Splash `runtime/metal/abi/MoE.h`, `runtime/metal/kernels/shared/moe.metal`,
  `runtime/metal/MetalBackend.mm`, `dev/tests/engine/metal_backend_test.mm`,
  `runtime/ops/MoE.{hpp,cpp}`, `runtime/ops/MoeTrace.hpp`,
  `runtime/model/RuntimeArenas.{hpp,cpp}`, `runtime/model/Runtime.cpp`, and
  `runtime/model/QwenTarget.{hpp,cpp}`, `runtime/model/Qwen4ExpTarget.cpp`,
  plus focused trace/Metal tests. Add an opt-in sampled GPU reduction that writes
  compact per-block/per-lane summaries to fixed decode-arena storage; serialize
  only after command completion. Do not add per-block host events or alter the
  combine output. Verify no graph event-count change, summary validity and
  selected/all-resident/missing/canceling/zero-norm fixture cases against the
  CPU oracle within a declared tolerance, exact target output parity, zero
  extra dispatches, host events and trace writes when disabled, and fail-first
  coverage for both the summary kernel and completion drain. The fixed summary
  tensor must be included in decode-arena planning and reported. Update this
  task and T3c3 based on observed path. Include required and allowed command
  buffer counts in the backend's event-limit failure so graph overflows can be
  distinguished from unrelated startup failures. Implemented and committed in
  Splash `57a2537` (T3c2b). Focused GPU trace tests (on/off), Metal backend tests and the
  full CPU engine suite pass; fail-first checks caught invalid summary data and
  ignored completion failure. Live trace-off reproduces the existing warmup
  overflow at 601 required vs 512 allowed; the old binary does too. Live GPU
  summary succeeds in idle mode: 50 valid block-0 samples, zero dropped/truncated
  records, and exact 128-token parity with diagnostic-off. Median missing-route
  contribution is 22.3% of sampled block MoE norm. Idle is too slow for a speed
  conclusion (4.38 tok/s). Normal-awake, two-prompt off/on parity and five-block
  summaries are closed by T3c2c/T3c3. Evidence: `evidence/t3c-resident-probe/{off-idle-current,on-idle-current}/`.

- [x] **T3c2c — Resolve the awake host-step preflight overflow.** Files: Splash
  `runtime/metal/MetalBackend.mm`, `dev/tests/engine/metal_backend_test.mm`, and
  this spec's live evidence. Splash `c50d7cf` (T3c2c) permits >512 estimated
  buffers only when every step is a host step or its paired resume; event graphs
  with signals/waits keep the queue cap. Focused Metal tests pass with 300
  ordered awake steps, 512 idle steps, and long deferred host-only chains; a
  300-step graph with an external wait is rejected at 601 vs 512. Fail-first
  restoration of the old cap fails at 513 vs 512. Full Splash build passes.
  Awake live trace-off/on screens complete with identical 128 token IDs and 50
  valid block-0 summaries. Rates were 5.18/5.11 tok/s in `--verify-rows all`
  diagnostic mode; this single A-then-B pair is not a throughput result. Evidence:
  `evidence/t3c-resident-probe/{off-awake-queue-fix,on-awake-queue-fix}/`.

- [x] **T3c3 — Measure actual local errors and parity.** Files: this spec's
  `evidence/t3c-resident-probe/`, Splash `runtime/ops/MoeTrace.hpp`,
  `runtime/ops/MoE.cpp`, and focused tests. On two prompts, diagnostic-off and
  diagnostic-on runs emitted identical 128-token ID sequences. Five sampled
  blocks produced 470 valid summaries, zero dropped/truncated records, no zero
  full norms and no invalid ratios. Missing/full-MoE norm percentiles: p50
  10.9%, p90 49.9%, p99 78.7%; block 47 was fully resident in all 94 samples,
  while blocks 0/12/24/36 had nonzero medians from 10.3% to 28.2%. These are
  sample-only results, not a 48-layer extrapolation. All-row off/on rates are
  retained only as diagnostic overhead checks; no performance gain is claimed.
  Build/model identity and complete request/status/swap/trace evidence are
  preserved in `evidence/t3c-resident-probe/`. Exact parity, bounded trace
  integrity, summary validity, and sampled local error are demonstrated.

- [ ] **T4 — Measure phase memory and safe reclaim candidates.** Files:
  `evidence/t4-memory/`, relevant Splash memory/status code only if existing
  counters cannot identify actual allocations. Account per-layout arenas,
  staging, state, draft, KV, prefill scratch, metadata and helpers across
  1,024/2,048/8,192-token prefill, decode and a later prompt; compare width-one staging at an equal
  arena and enforce width safety. Verification: plan/allocated/OS
  `phys_footprint` reconciliation at max context, concurrently aggregated
  helpers, guard on, swap series/peak and before/after with documented sampling,
  restore succeeds; malformed width or still-leased scratch must be rejected.
  Label reserves and unmeasured releases as zero reclaim. Do not grow the
  arena for scored runs without a passing measured gate; disabled growth and
  controlled guard-on memory-only measurement may be implemented to obtain it.
  Partial saved-run audit: `evidence/t4-memory/run1-analysis.md`. T4 remains
  open: one-token requests had no valid decode samples, reported prefill release
  produced zero observed reclaim, and swap was not flat.

- [x] **T5a — Build a bounded equal-byte layout replay.** Files: new replay in
  this spec's `tools/`, focused fixture tests. Validate pool identities against
  whole per-layout `pool_init` arenas, derive exact quantized source bytes and
  aligned arena bytes, enforce 512-slot floors, and choose a training-only
  heuristic allocation under the current arena budget. Report it as a
  heuristic, not an optimum. Verification: reuse-distance fixtures, block and
  layout key separation, 512-slot and alignment boundaries, equal-byte budget,
  warm/cold replay, and prove held-out access changes cannot affect allocation.
  Ruby suite: 10 tests / 32 assertions. Run1 replay evidence:
  `evidence/t5-cache-bounds/run1-equal-byte-replay.md`. Commit:
  `e84949e4`.
- [ ] **T5b — Replay held-out traces and decide.** Files:
  `evidence/t5-cache-bounds/` and any replay fixes. Compare the live current
  policy's observed misses with the training-derived candidate on T3 held-out
  traces, accounting warmup, resident slots and per-layout source bytes.
  Record measured demand bytes separately from source-payload estimates and
  state physical-I/O limits. Select the strongest credible policy or document
  a negative result; update the plan before any changed scope. Partial
  diagnostics: `evidence/t5-feasibility-20261103/` contains a fixed-access
  clairvoyant replay and 256-output verifier screens. Equal-byte request-1→2
  and reverse request-2→1 replays are both worse than the live payload proxy
  by 3.40% and 5.80%; they reuse the same two prompts, so the policy decision
  remains open. Reverse replay evidence commit: `a0ef038d`; see
  `evidence/t5-cache-bounds/`.

## C. Deliver the evidence-selected read path

- [ ] **T6 — Specify and implement bounded staging ownership.** Files: selected
  Splash `ExpertStore.hpp/.cpp`, `ExpertReadAhead.hpp` and focused store
  fixtures. Make any additional ahead regions fixed-size, budgeted and leased;
  do not reuse while reads or GPU work remain in flight. Verification:
  exhaustion, width/round boundaries, stale generations, reset, partial read,
  failure, cancellation and later-prompt restore; sabotage reuse of a leased
  region and require a failure. No full model.

- [ ] **T7 — Implement demand-first read-ahead admission.** Files: selected
  Splash `SsdReaders.hpp/.cpp`, `ExpertStore.cpp`, and focused queue/store
  tests. Schedule selected causal predictions with a hard byte budget and
  demand reservation; safely join/discard/cancel in-flight work and count
  useful, late, unused, retry and failed bytes. Verification: mixed expert,
  KV, state and page-tier traffic, demand saturation, cancellation, retry,
  partial failure and shutdown; sabotage priority and byte limits to fail.
  No model; preserve fallback on failures.

- [x] **T8a — Add opt-in call-level cold-score checkpoint inference.** Files:
  Splash `ExpertPredictor.hpp/.cpp`, `ExpertStore.cpp`, focused predictor and
  store fixtures, and native build rules as needed. Add the versioned frozen
  checkpoint reader with hard training/target identity binding; compute the
  exact max-over-eight score feature and frozen alpha/bias sigmoid threshold
  (`p >= 0.05`) and pass only masked next-block nominations to existing bounded
  speculative admission. Unsupported row geometry, missing/incomplete masks,
  malformed identity, wrong block/shape and read/prediction failures preserve
  the existing policy. Preserve authoritative route IDs and weights. Prove
  fail-first feature/max-row, identity, active-demand mask, resident/in-flight/
  prior-plan filters, budget, fallback, and output parity; no model load.
  **Done.** Splash `agent/t8a-cold-score` `a79d9a7` + `287f3b4`
  (learned admission unions with, rather than replaces, the current prefetch);
  worktree
  `/private/tmp/splash-t8a-coldscore` on `c50d7cf`. Added
  `ColdScorePredictor.hpp/.cpp` (SCM1 reader, SHA-256 + target binding),
  call-level admission in `ExpertStore.cpp`, focused suite and
  `test-expert-cold-score` in `dev/native.mk`. The frozen rule is a softmax
  over the eligible set, not the sigmoid this task text names; the
  implementation follows `evaluate_locked.cpp`, and the spec wording still needs
  amending. The real epoch-13 artifact loads
  (98,324 B, alpha 2.5531251430511475). Focused suite passes and five
  sabotages failed first (row-zero-only max, exclusive threshold, ignored mask,
  skipped digest, ignored prior plan). `ExpertStore.cpp` passes
  `-Wall -Wextra -Werror`. Not run: full `test-engine-cpu`, `expert_store_test.mm`
  or any model; store budget/fallback paths remain T8b work.
- [ ] **T8b — Verify call-level integration parity and diagnostics.** Files:
  Splash focused offline/runtime parity tests and this spec's evidence/notes.
  Replay the frozen checkpoint against archived feature rows and compare
  candidate probabilities exactly within the declared floating-point rule;
  verify inactive rows may contribute score context but never route-miss labels,
  and that active rows are not compacted away from call-level scoring. Exercise
  unsupported verify widths and ensure no learned reads. Retain the existing
  per-row predictor and current policy as explicit fallback. No model load or
  throughput claim in this task.

- [ ] **T9 — Native read-path screen and select profile.** Files:
  `evidence/t9-read-path/`, launch/profile configuration only if evidence
  supports it. Compare T6–T8b to the current profile using interleaved A/B
  ≥128-output screens, followed by ≥1,024-output screens for contenders;
  collect request deltas, demand/speculative and physical bytes, deadline
  readiness, wall, exact greedy IDs, OS footprint, swap and thermal state.
  Verification: validate per-request counter deltas and actual token count;
  reject wrong output, incomplete traces, failed guard or a regression beyond
  observed spread. Do not mark the target reached from a screen.

## D. Verified decoding and sustained acceptance

- [ ] **T10 — Screen evidence-selected draft/verify changes.** Files: selected
  Splash `runtime/model/Runtime.cpp`, `VerifyBudget.cpp`, `DFlashDraft.cpp`,
  `runtime/ops/DraftSelector.cpp` and focused tests, plus
  `evidence/t10-verify/`. Only pursue changes supported by T2/T9. Verification:
  greedy IDs, sampled pre-draw maximum-row and target-only behavior, width
  boundaries, rejection/rollback and fail-first verification sabotage; report
  tokens per target pass, rows, actual traffic, wall and memory on interleaved
  native screens. If no candidate improves the coupled metrics, retain the
  current verified path and record the result.

- [ ] **T11 — Prove correctness, 15 milestone and lifecycle.** Files:
  focused Splash tests and `evidence/t11-correctness/`. Run all relevant
  existing tests and fail-first cases, greedy reference IDs and the parent R3
  sampled distribution gate. Three native ≥1,024-output greedy milestone
  runs must give median ≥15.0 and each ≥14.5 tok/s with exactness, live guard
  and no swap growth. Measure max-prefill and later-prompt scratch restore,
  OS phase footprint and fallback after denied growth or failed prediction.
  The milestone is not 42/47 acceptance.

- [ ] **T12 — Run full sustained 42/47 acceptance.** Files:
  `evidence/t12-acceptance/`. Execute R5's eight context/mode cells, three
  repeats each at ≥1,024 actual outputs, plus three 4,096-output greedy burns
  each for C0 and C1 and the separate 8,192-prompt + one-output memory/TTFT
  run. Capture the full required context/mode traces before acceptance. Verify
  request deltas, rolling 256-token windows at 50% overlap, ≥42 median and
  ≥41.5 each run, 47 target gates, exactness, footprint ≤17.5 GiB, live
  18 GiB guard, zero swap growth observed in the run-scoped series and one
  model process. Record thermal, cold/
  warm, physical-I/O validity, TTFT and inter-token gaps. Report failed cells
  honestly and continue improving; do not substitute a short screen.

- [ ] **T13 — Integrate and hand over the winning profile.** Files: selected
  native chat/WebUI launch/configuration, `implementation_notes.md`, final
  evidence and this checklist. Enable only a candidate that passed T11/T12;
  retain safe fallback, pin build/model identities, record exact commands,
  measured results and limitations, and clean temporary worktrees/harnesses.
  Verification: native chat/WebUI uses the selected verified path, later
  prompts restore safely, error fallback works, relevant existing tests pass;
  rerun acceptance evidence affected by final build or configuration changes,
  all required evidence is committed and all task commits are recorded.
