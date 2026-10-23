# Task ledger — implementation stopped, amendment 2026-10-23

The user requested documentation/research only, then explicitly authorized
small PF1–PF4 feasibility tests on 2026-10-23. Product implementation remains
stopped. T1–T18 below
are historical implementation/experiment records; their checked boxes do not
mean the memory or speed goals passed. The old T19–T20 continuation is
superseded by the future tasks at the end of this file. No future product task
begins unless the user requests implementation again. The implementation goal
remains paused. See the amended spec/plan for current acceptance criteria.

Drafting/research deliverable **D0 is complete**, committed as `e52ca221`.
T1–T2 are implemented; their commit hashes are recorded below.
T3a–T3c are complete (`T3c`: `0278c345`; checklist record: `c46ce8b0`); T4 is
complete (`62b6cc66`); T5 is complete (`3855b729`); T6 (`b25d176b`),
T7 (`92743ff6`), T8 (`53772000`), and T9 (`cfbaea0d`) are complete. T10 is
complete; T11–T18 are recorded below, including their failed product gates.
The user authorized forced loading despite the host free-memory estimate and
has now directed that OS memory reports never gate interactive chat loading;
GPUQ serialization and measurement remain mandatory. This does not turn swap,
pinning failures, or pressure into successful acceptance results.

Execute one task at a time. For each task,
amend the spec/plan before any scope change, run relevant regression and failure
cases, demonstrate mutation sensitivity before making a coverage claim, update
this checklist and the notes immediately, and commit separately with
`spec/4bpw-load-pressure-and-speed: Tn ...`. Record its implementation commit hash
beside the checkbox. A negative experiment can complete its decision task when
the result is preserved and the candidate is removed; it does not pass the
memory/speed acceptance criteria. Each completed task lists its commit hash.

- [x] **T1 — Account for unique hot backing.** Files:
  `crates/engine/src/weights.rs` (census and inline tests),
  `crates/engine/src/model.rs`, `crates/engine/tests/weight_residency.rs`.
  Add an explicit mapped-hot/locked/copied/cold/registered ledger and retire
  stale arena-residency assumptions in model allocation reports.
  Test shared rounded pages, head/layer overlap, aliases, arena-only/partial-lock
  cases, zero/overflow ranges, and actual checkpoint totals. Mutate interval
  deduplication and hot-page inclusion; the normal accounting assertion must
  fail. **Dependency:** none. **Commit:** `b598bf87`.

- [x] **T2 — Calibrate supply and warning predictions.** Files:
  `crates/engine/src/admission.rs`, `crates/engine/src/model.rs`,
  `crates/cli/src/main.rs`, and focused CLI regression tests if required. Use
  the system's parsed `top` unused supply for admission, report vm_stat page
  classes separately without summing overlapping pools, and expose startup
  demand separately from requested-context forecasts. If host counters are
  unavailable, preserve forced warning-and-continue while normal loading fails
  closed. Test Mach versus textual speculative-page semantics, inactive
  anonymous pages, overlapping counters, K/M/G/T units, existing swap,
  missing/malformed counters, overflow, context boundaries and forced partial
  locking. Mutate a supply unit and force-policy propagation; observe the
  corresponding normal assertion fail. **Dependency:** T1.
  **Commit:** `d0c1ff42`.

- [x] **T3a — Make lifecycle instruments mutation-sensitive.** Files:
  `crates/engine/tests/memory_proof.rs`,
  `crates/engine/tests/probe_shared_weights_footprint.rs`,
  `crates/engine/src/model.rs`. Remove the overlapping vm_stat/footprint
  comparison; use direct OS page observations, add opt-in cumulative load-phase
  timings, and prove the actual wired-page assertion fails after a real 64 MiB
  `mlock` mutation. Test parser failures, normal host counters, probe success,
  mutation failure and restored success. **Dependency:** T1–T2. **Commit:**
  `8093722b`.

- [x] **T3b — Harden the lifecycle evidence validator.** Files: this spec's
  `evidence/validate_evidence.rb.txt` and focused evidence fixtures. Require
  each new load-phase marker exactly once and in order, check cumulative times,
  require successful OS observations and idle/load/after sampling, and verify
  source/binary/checkpoint identities alongside lock reconciliation. Test
  missing phase, reordered phase, failed OS status, changed identity, and lock
  count mutations; preserve the pre-T3 trace as historical only.
  **Dependency:** T3a. **Commit:** `59112baf`; forced-load evidence-gate
  correction: `2b319aa5`.

- [x] **T3c — Measure the complete loading lifecycle.** Files: this spec's
  `evidence/` and `implementation_notes.md`; code changes only if T3a/T3b prove
  insufficient. Run the updated frozen binary against the checkpoint with the
  ordinary desktop open and external 100 ms OS sampling. Capture verification,
  admission, pinning, construction, warmup, ready and unload with idle controls.
  Preserve raw traces and source/binary/checkpoint identity. Follow the user's
  explicit authorization to force this single measured load despite the
  `scripts/gpuq status` free-memory warning; still check GPUQ status and use
  `scripts/gpuq try` to protect single-instance execution. Report pressure and
  swap as outcomes, not as preconditions or assumed passes. **Dependency:** T3b.
  **Commit:** `0278c345`.

- [x] **T4 — Guard hot/cold placement through first execution.** Files:
  `crates/engine/src/weights.rs`, `crates/engine/src/model.rs` (inline tests),
  `crates/engine/tests/weight_residency.rs` (checkpoint-backed assertions).
  Protect tensor-sized shared views, sparse CPU embedding reads, full embedding
  residency exclusion, no vision bulk wiring and complete hot locks. Correct
  only a reproduced regression; retain a negative diagnosis if placement is
  already correct. Test EOF/partial pages, nonzero offsets, duplicate/first/last
  IDs, misaligned-copy reporting, full-loader GPU reads, warmup, reset, and
  failure/unload. Mutate full-shard exposure and embedding exclusion and observe
  the real contract assertion fail. **Dependency:** T3c.
  **Commit:** `62b6cc66`.

- [x] **T5 — Decide bounded verification I/O policy.** Files:
  `crates/engine/src/repack_manifest.rs` (implementation and inline tests).
  Compare existing cached/full-hash loading with one bounded read/cache policy;
  retain it only for demonstrated loading/pressure benefit. Keep every digest,
  deterministic probe and file-identity/invalidation check. Test corrupted and
  truncated files, cache hits/misses, identity changes/races, permissions, and
  I/O failure; mutate a payload/check to prove detection. Record cache state,
  bytes read, pressure, load time and any negative result. **Dependency:** T3–T4.
  **Commit:** `3855b729`.

- [x] **T6 — Test linear/attention scratch reuse.** Files:
  `crates/engine/src/model.rs` and its inline scratch tests;
  `crates/engine/tests/attention_prefill_pass_bit_exact.rs` (kernel-level alias
  comparison). First document actual lifetimes; then share the `raw` backing
  with `attn_pass_state` only when the raw allocation is large enough. Preserve
  a distinct state buffer for other shapes, and update the byte census to
  deduplicate aliases. Test pass-chain output bits with raw writes before and
  after attention, canary boundaries, fallback sizing, chunk/query tails,
  diagnostic tap paths and tracked queue ordering. Compare production scratch
  bytes and a loaded-model warmup; retain separate buffers if it loses.
  **Dependency:** T1, T3–T4. **Commit:** `b25d176b`.

- [x] **T7 — Test one pointwise activation alias.** Files:
  `crates/engine/src/model.rs` and focused element/scratch tests. Prove the
  existing `gated_gelu` read/write contract, then test using a dead gate/up
  allocation for its output with unchanged arithmetic. Preserve tap/debug
  behavior and distinct SUH transforms. Test alias overlap, canaries, all
  output widths/tails, repeated prefill/decode, and deliberate wrong-source
  mutation. Measure actual savings and all exactness boundaries; reject unsafe
  or under-noise results. **Dependency:** T6. **Commit:** `92743ff6`.

- [x] **T8 — Decide KV transition/lifecycle reduction.** Files:
  `crates/engine/src/gpu_cache.rs`, `crates/engine/tests/memory_proof.rs`.
  Measure current per-layer replacement/reset lifetimes, protect default
  bounded sliding history, and change only a reproduced migration/overlap cost.
  If no avoidable cost exists, record that decision without introducing an
  allocator/pool. Test the full growth ladder through 20k, 1023/1024/1025,
  chunk-plus-window boundaries, positions/tails, queue drainage, allocation
  rollback, EOS/cancel/output failure and reset. Mutate migration order or
  history source and observe exactness/lifecycle failure. **Dependency:** T3–T4.
  Decision: no avoidable per-layer overlap found; retained behavior and added
  migration/rollback coverage. **Commit:** `53772000`.

- [x] **T9 — Publish the memory fit verdict.** Files:
  this spec's `evidence/`, `implementation_notes.md`, and acceptance status in
  `spec.md`. Re-run frozen baseline and retained memory candidates under the
  ordinary-desktop workload for load/ready, 1k/2k/8k/16k/near-20k inference,
  reset and unload/reload, including desktop page reactivation. Verify complete
  locks, normal pressure, swap-out deltas, peak/transition accounting and
  remaining capacity. Keep forced-warning semantics. Record either measured
  AC1–AC3 evidence or the exact unmet conditions/byte deficit; no silent waiver.
  **Dependency:** T1–T8 decisions. Both forced matrices completed but AC1
  failed: swap-outs rose by 73,924,608 B candidate / 101,318,656 B frozen
  baseline; pressure reached 6%. Candidate first load also left 57,819,136 B
  hot pages evictable. Retained scratch alias saved 111,411,200 B at 20k, not
  enough to pass. Full evidence and instrumentation caveat are in `evidence/t9/`.
  **Commit:** `cfbaea0d`.

- [x] **T10 — Attribute actual default chat execution.** Files:
  `crates/engine/src/chat.rs`,
  `crates/engine/src/decode_profile.rs`, `crates/kernels/src/encoder.rs`,
  focused tests, and evidence/notes. Add a bounded `KAPLUMBA_DECODE_TIMELINE=1`
  report to the shared interactive CLI/server `ChatSession` path; it observes
  already-completed command buffers and does not add GPU
  boundaries/waits or disable the default deferred sparse route. Record effective
  caps, buffer/dispatch counts, CPU encode time, GPU execution, existing wait
  time, generated tokens and submitted forwards separately. Trace actual K4/K8
  PSOs and collect per-kernel attribution in separate diagnostic runs. Test the
  normal route is still reachable, measurement and route mutations are detected,
  profiler perturbation is disclosed, and EOS lookahead forwards do not inflate
  generated-token counts. T9 failed, so performance diagnostics stay
  pressure-limited. A/B/A output was identical; default timeline route remained
  pipelined and reported 31 submitted forwards for 32 emitted tokens.
  Full tests, separate GEMV/kernel diagnostics and mutation failures are in
  `evidence/t10/summary.md`. **Dependency:** T9 verdict. **Commit:**
  `549a4ae7`.

- [x] **T10b — Force server chat loading past OS memory estimates.** Files:
  `crates/server/src/worker.rs`, `crates/engine/src/admission.rs`,
  `crates/engine/src/model.rs`, and focused server/engine tests. The CLI already
  forces interactive chat loading; switch the server worker from
  `load_from_dir` to `load_from_dir_with_force_load(..., true)`. Route plan
  validation through a testable helper that skips insufficient estimates only
  for forced loads. Preserve host diagnostics, partial-lock warnings, and real
  OS/allocation errors. Test the server argument and forced/non-forced estimate
  cases; sabotage the force argument and helper to prove both tests fail.
  **Dependency:** T2. Passes and mutation failures are recorded in
  `evidence/t10b/summary.md`. **Commit:** `a0456a30`.

- [x] **T11 — Qualify chat prefill submission.** Files:
  `crates/engine/src/chat.rs`, `crates/engine/src/model.rs`,
  `crates/engine/src/decode_profile.rs`, focused engine tests, and
  `evidence/t11/`. Compare bounded caps through interactive chat only and
  report actual cap plus prefill dispatch/buffer counts in the opt-in timeline.
  Keep one-shot behavior and scratch fixed. Test first/subsequent turns and
  long history; prove route/cap mutation sensitivity and full-model exact
  logits. Short and 7.2k-history A/B/A showed no gain beyond A/A noise, so
  remove the production override and retain the existing cap-50 behavior plus
  telemetry. **Dependency:** T10. **Implementation commit:** `c31a8f6e`.

- [x] **T12 — Qualify deferred decode submission.** Files:
  `crates/kernels/src/encoder.rs`, `crates/engine/src/model.rs`, focused engine
  lifecycle tests as needed, and `evidence/t12/`. Temporarily compare the
  default 500 dispatches with a bounded 250-dispatch deferred-buffer cap,
  independently of prefill. Preserve the rule that no pending
  buffer submits before its exact embedding row is staged. Test all buffer-roll
  boundaries, full queue, staging failure, EOS/cancel/discard, reset and output
  error; mutate premature submission and require failure. Greedy per-step
  logits matched exactly across 500/250/500; seeded sampled replies matched.
  The cap-250 decode-rate differences were smaller than known run variability
  and it added 120 command buffers on primary turns, so remove the override
  and preserve the 500 default plus lifecycle guards. Evidence and mutation
  failures: `evidence/t12/summary.md`. **Dependency:** T10.
  **Implementation commit:** `160b772e`.

- [x] **T13 — Qualify short-query K4 candidates; reject the SIMD-row path.**
  Reused the existing opt-in K4 SIMD-row implementation and boundary probes;
  synthetic exactness covered all eight checkpoint shapes and query counts
  1, 7, 14–17, 24, 31–33, and 63–65, with raw/final bit checks and guards.
  Deliberate input-lane, row-stride, sign-index, and finalizer mutations failed
  those probes. The full-checkpoint A/B/A test then found 176,844/262,144
  vocabulary logits changed under SIMD rows; baseline A/A had zero differences.
  Removed the unqualified route and its hooks/tests before any more timing, and
  preserved its patch and failure log under `evidence/t13/`. Existing 32x64
  route tail/bit test still passes; its separate full-application qualification
  remains open and no speed gain is claimed. A subsequent accidentally selected
  unrelated ignored T5g34 benchmark was not used as T13 evidence. **Dependency:**
  T10–T11. **Implementation commit:** `4e43141f`.

- [x] **T14 — Qualify existing exact QKV grouping.** Added an ignored full-model
  evidence runner/comparator under `crates/engine/tests/k4_fused_qkv_full_model.rs`.
  Against transform-reuse baseline, the opt-in fused route matched prefill and
  all nine decode rows bit-for-bit across 262,144 logits, and generated IDs;
  trace output confirmed `linear_gemv_ishizuki_k4_fused_qkv_exact` dispatched.
  A same-seed sampled 32-token response matched. Existing `model::qkv_sign_tests`
  passed 5/5; comparator mutation failed on a changed prefill logit and restored
  evidence passed. Three forced release A/B/A pairs measured 13.563 vs 13.697
  median decode tok/s (+0.99%), under the 5% threshold; prefill +0.08%, TTFT
  −0.13%. Preserve the existing opt-in route and do not change defaults.
  These are forced diagnostics (`safe_context=0`), not memory acceptance.
  Evidence: `evidence/t14/summary.md`. **Dependency:** T10, T12.
  **Implementation commit:** `4a32ad89`.

- [x] **T15 — Qualify the existing K4 64x64 Direct-A long-query mechanism.**
  Added a full-model release harness/comparator in
  `crates/engine/tests/k4_direct_a_long_prefill.rs`; no kernel, dispatcher or
  product default changed. Variant 12 was selected and full FP16 logit vectors
  matched variant 7 exactly at 1,024/2,048/8,192/16,000/19,872 prefill tokens.
  Forced A/B/A throughput gains were 11.04/10.41/9.57/8.84/8.50%, with baseline
  A/A drift ≤0.20%; actual per-run times and logits are in
  `evidence/t15/summary.md` and `release-*.json`. Route-ID mutation failed the
  comparator, and the existing kernel tail/exactness probe passed. The
  19,872-token candidate left 57,819,136 B unlocked, so keep the route
  test-only; do not claim the 20k lock or TTFT gate. **Dependency:** T10–T11.
  **Implementation commit:** `b4037f75`.

- [x] **T16 — Profile long-history attention and qualify exact candidates.**
  Added `crates/engine/tests/k4_long_history_attention_profile.rs` and
  diagnostic-only full/sliding labels in `model.rs`. One clean decode after a
  19,872-token prefill attributed 8.572 ms (9.67%) to 10 full-attention layers
  and 6.515 ms (7.35%) to 50 sliding layers. No exact candidate qualified:
  flash decode changes summation order (existing test permits 5e-3 tolerance),
  single-pass loses 8.2x at 1,024 keys, and fewer split-KV workgroups were
  previously slower at long history. No shader/selector change. Evidence:
  `evidence/t16/summary.md` and `profile.log`. **Dependency:** T10, T15.
  **Implementation commit:** `dc162095`; checklist record follows.

- [x] **T17 — Audit the remaining exact K4 decode candidates.** No new
  `linear.metal` mechanism met the measured work budget and exactness gates.
  Down/up/gate projections account for 43.545 ms (49.1%) of the clean T16
  stamped own time. The SIMD-row candidate changed 176,844 full-model logits;
  fused QKV was exact but +0.99%; PV pipeline was +1.0% within A/B/A spread;
  Direct-A is prefill-only and left 57,819,136 B of hot weights unlocked.
  Preserve the production decode route and do not write an unqualified shader.
  Evidence: `evidence/t17/summary.md`. **Dependency:** T10, T12, T14–T16.
  **Implementation commit:** `c56917a3`; checklist record follows.

- [x] **T18a — Freeze integration scope.** Review T10–T17 and select only
  changes that meet exactness, repeatable speed and hot-weight pinning. Current
  result: no decode/prefill speed candidate qualifies for promotion; retain
  production defaults, keep qualified experimental routes opt-in/test-only,
  and retain T16's diagnostic labels. No product selector change. Update this
  spec before any scope change. **Dependency:** T10–T17.
  **Decision:** no route/default promotion; only diagnostic attribution labels
  are retained. **Implementation commit:** `39c18f9f`; checklist record follows.
- [x] **T18b — Run final focused regressions.** Files: engine admission tests,
  CLI tests and the new T16 profile harness. Re-run force-warning/admission
  parser and CLI policy tests; compile the ignored profile harness without
  starting another model, and rerun the archived evidence-validator mutation
  tests. Confirm the serialized T16 full-model profile, exactness evidence,
  profile labels, source hashes and test results remain available. Engine
  admission: 15 passed/1 ignored; CLI: 25 passed; server: 36 passed; profile
  harness compiled; validator fixtures and archived trace validation passed
  with the historical-evidence warning.
  **Dependency:** T18a. **Implementation commit:** `06abc67b`; checklist record follows.
- [x] **T18c — Record final acceptance verdict.** Files: `spec.md`, `plan.md`,
  `tasks.md`, `implementation_notes.md`, final evidence index. Mark each AC
  pass/fail/unmeasured from existing evidence. AC1 remains unmet where valid
  ordinary-desktop trials increased swap/pressure; force-loading is the chosen
  behavior, not proof of memory fit. AC4 has no promoted speed change; retain
  measured-but-unqualified gains as research only. Close all decisions and
  report the remaining constraints without claiming the end-to-end goal was
  met. Final statuses: AC1 fail, AC2 inconsistent, AC3 partial, AC4 fail,
  AC5 pass. **Dependency:** T18b. **Implementation commit:** `bb17203a`;
  checklist record follows.

## Amended future tasks — all implementation pending

- [x] **PF1 — Probe real capacity and scratch savings.** Files: a new ignored
  crates/engine/tests/load_speed_memory_preflight.rs, evidence/preflight/pf1,
  and notes. Use real Metal buffers without model weights; walk both context
  ceilings at full KV geometry, check actual byte lengths and migrated content,
  then measure 1024-row scratch before/after test-only Q/gate and attended/up
  aliases. Deliberately alter the actual allocation/alias route and require a
  diagnosable failure. Restore, rerun, record savings and commit separately.
  Passed actual allocation/migration/reset checks; both real-route mutations
  failed. Measured combined saving 293,728,264 B (not an OS footprint proof).
  Commit: `8c3eabaa`.

- [x] **PF2 — Screen alias exactness on the actual model.** Files: a test-only
  model unit fixture under this spec's probes directory, temporary worktree
  module attachment, evidence/preflight/pf2 and notes. One forced model load,
  baseline/alias/restored baseline, short and 1k prompts, repeated decode and
  seeded chat. Compare all logit bits in process and token output; assert real
  alias identities and lock ledger. Unsafe alias mutation must fail. No product
  change is merged. Record validity limits and commit the probe/evidence.
  Final deliberate MLP gate/up overlap changed 262,119/262,144 logits and
  failed; restored rerun passed. Exactness passed for 6 and 1,024-token inputs.
  Benefit measured as 67,108,864 B scratch per 1,024 rows. Speed evidence is
  inconclusive; actual hot weights remained partially unlocked. Commit:
  Commit: `f16af6ff`.

- [ ] **PF3 — Screen Direct-A prefill and visible TTFT.** Files: a probe fixture
  under this spec, evidence/preflight/pf3 and notes. Switch existing variants in
  one pinned model; run matched short/256/1024 prefill and ordinary chat with
  A/B and A/A controls, full logit comparisons and actual route-ID checks.
  Deliberately break the selected route/kernel and require failure, then restore
  before timing. Keep defaults unchanged; record a proceed/reject/uncertain
  verdict, not product promotion. Commit independently. **Attempt incomplete:**
  after a forced load with 490,127,360 B eligible weight pages evictable, first
  256-token forward remained inside `MetalEncoder::tick` waiting for a command
  buffer after two minutes. Host swap was 3.4 GiB; terminated before any timing
  sample. Historical T15 did measure exact logits and forward speed but lost
  57,819,136 B hot-lock qualification at 19,872 tokens. Keep PF3 unchecked.

- [ ] **PF4 — Screen default-relative ordinary decode.** Files: a new ignored
  chat/decode probe, evidence/preflight/pf4 and notes. Run fresh serialized
  D0/D1/D2/D0 processes using actual flags; repeated chat timings plus exact
  per-step logit/seeded-output comparisons. Test selected-path failure
  sensitivity, retain A/A drift and lock/OS observations, and revise the spec's
  recommendation from measured effect/spread. Clean temporary worktrees and
  targets. These screens do not waive AC1–AC5 or implement product defaults.
  **Not run:** PF3 stalled under observed system pressure. Historical T14's
  +0.99% compares fused+reuse against reuse-only, not shipped D0; treat decode
  promotion as unproven and leave PF4 unchecked.

- [x] **D1 — Deliver the researched amendment.** Files: these four spec
  documents only. Correct the reserve/pressure/context evidence, rank source-
  backed memory candidates and existing measured speed leads, preserve all
  quality constraints, and separate historical experiment closure from product
  success. Validate arithmetic, local references, requirement mapping, document
  consistency and diff whitespace. No product tests or model runs are claimed.
  Document arithmetic/provenance, links, requirement mappings and diff checks
  passed; the unrun copied harness was removed. Documentation commit:
  `0921fe75`. Future implementation remains stopped and unchecked; optional
  shared-projection KV permission remains pending.

- [ ] **T19a — Repair and freeze the baseline instruments.** Files: focused
  memory evidence harness under crates/engine/tests, external SDK sampler if
  needed, evidence/t19a, and notes. Record source/binary/checkpoint identities,
  actual caller routes, context and page size; sample pressure state, raw
  swap-out deltas, compression, lock results and backing/lifetime ledger.
  Test unsupported counters, 1/2/4 pressure flags versus internal enum values,
  4K/16K conversion, overlapping accounting and force-warning behavior. Sabotage
  units, state decoding and a phase marker; each relevant assertion must fail.
  No always-on token telemetry or guessed task_info FFI. Dependency: D1 and
  renewed implementation instruction. Commit/status immediately after pass.

- [ ] **T19b — Measure explicit 20k versus default-32k capacity.** Files:
  memory/context harness, evidence/t19b and notes. Use one fresh process per
  ceiling with the same source, IDs and desktop envelope. Confirm actual full
  capacities 20,000 versus T9's 22,765 at 20k, allocation/transition bytes, full
  locks and phase-specific OS behavior. Preserve the 32k product default. Test
  total-token limits, final growth rung, reset/reload and override propagation;
  mutate a ceiling/capacity assertion and require failure. Record measured
  savings separately from the 226,619,400 B calculation. Dependency: T19a.

- [ ] **T20a — Share Q/gate and attended/up storage.** Files:
  crates/engine/src/model.rs, scratch/attention/linear lifecycle tests and
  evidence/t20a. Reuse the same tracked buffers where intermediate width covers
  Q width. Preserve independent diagnostic taps and unsupported-shape fallback.
  Check unique bytes, size/tail bounds, stage taps, full-model prefill/decode
  logits, seeded output and queued/cancel/reset/error paths. Sabotage an early
  overwrite and a tap-preservation branch, restore and rerun. Expected saving
  is 67,108,864 B at 1024 rows; retain only after runtime confirmation and no
  speed regression. Dependency: T19b. Separate task commit required.

- [ ] **T20b — Bound full-cache slack if P32 still needs it.** Files:
  crates/engine/src/gpu_cache.rs, crates/engine/src/admission.rs, growth tests
  and evidence/t20b. Compare current 1.25x growth with 1024-slot rounding after
  8k, capped by the unchanged requested ceiling. Keep sliding capacities and
  logical traversal untouched: use a full-specific helper instead of changing
  the shared full/sliding helper. Verify rung boundaries ±1, full live-prefix and
  positions, overflow, max cap, rollback/reset, migration/peak bytes and real
  latency. Mutation of copied prefix or capacity target must fail. Expected
  P32 saving at 20k is 187,278,600 B, not additive to P20's saving. May be
  recorded unnecessary if explicit P20 plus T20a meets the requested workload;
  that decision cannot waive AC1. Dependency: T19b, T20a.

- [ ] **T21 — Resolve any remaining load-only pressure cause.** Files:
  load-phase evidence, weights/model diagnostics only if needed, and notes.
  Identify each failing lock range/errno, live owner, cold compiler/helper peak
  and wire-limit state. Confirm whether the pressure precedes KV/scratch growth.
  Do not change locking or invent a temporary allocation without evidence.
  If one avoidable owner is found, amend the plan with a small named-file fix
  and its failure/quality test before implementing it. Any infeasibility verdict
  leaves startup AC1 open. Dependency: T19a; diagnose startup before the
  long-context candidates.

- [ ] **T22a — Qualify Direct-A through real chat.** Files:
  crates/engine/tests/k4_direct_a_long_prefill.rs, focused chat/dispatch probes
  and evidence/t22a. Use one fully pinned model and explicit route switching;
  compare current caller default with variant 12 after identical reset/prep.
  Capture all logits/IDs, greedy and seeded turns, short/tail queries and long
  cold prompts through 19,872 + 128 budget. Mutate the actual shader and
  selector, not just saved JSON. Run unprofiled TTFT/pp/s A/B and A/A with
  pressure/swap evidence and confidence intervals. Dependency: T19a, T20a.

- [ ] **T22b — Promote only the qualified prefill selector.** Files:
  crates/kernels/src/linear.rs and CLI/server selection only where necessary;
  focused route tests and evidence/t22b. Centralize eligible K4 policy and retain
  measured short-query and all unsupported fallbacks. Compile/warm outside timed
  token work. Prove production-route mutation failure; rerun first/subsequent
  CLI/server TTFT, exact outputs and memory. If T22a fails, this stays pending
  and the prefill product goal stays unmet. Dependency: T22a and AC2 evidence.

- [ ] **T23a — Compare shipped decode, reuse, and reuse+fusion.** Files:
  crates/engine/tests/k4_fused_qkv_full_model.rs, scoped diagnostic route control
  in model.rs only if needed, and evidence/t23a. Use D0/D1/D2 as defined in the
  plan; prove actual prepared-row offsets/PSOs and missing-V fallback. Compare
  raw/final bits, every logit row, IDs and seeded sampling, plus ordinary decode
  at short, 8k, 16k and near-20k history. Sabotage transform offsets and the
  production selector and require diagnostic failures. Timing uses paired and
  A/A controls with complete locks. No 5% cutoff. Dependency: T19a, T20a.

- [ ] **T23b — Promote a reliably faster exact decode combination.** Files:
  model.rs route policy, focused tests and evidence/t23b. Select only a D1/D2
  combination proven faster than actual D0 beyond noise with a positive paired
  interval. Remove temporary switches; preserve 3-bpw, shapes/signs and all
  lifecycle fallbacks. Re-run ordinary chat/one-shot, prefill and memory for
  regression. A rejected screen does not complete this product task.
  Dependency: T23a and AC2 evidence.

- [ ] **T24 — Pass integrated acceptance in the recorded desktop envelope.**
  Files: evidence/t24 and the four documents, plus any integration fix only
  after a named small task is specified. Test the retained memory+prefill+
  decode combination at load, 1k/2k/8k/16k/20k, repeated turns, desktop
  reactivation, growth/window/chunk boundaries, reset/unload/reload, EOS/cancel/
  output failure and lock/allocation rollback. Preserve full locks, exact output,
  normal pressure and zero new swap, with both speed gains. This task and the
  product goal remain incomplete if any AC fails; failed-experiment bookkeeping
  is not completion. Dependency: all applicable retained tasks, AC1–AC5.

The optional exact shared-projection KV design has no implementation task until
the user answers its scope question. Predicted savings never count as completed
work. Each future task updates this file and implementation_notes.md immediately
and gets its own commit/hash, following AGENTS.md.
