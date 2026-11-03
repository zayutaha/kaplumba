# Tasks: sustained 42 tok/s floor, 47 tok/s target

## Active objective amendment (2026-11-03)

The user set **42–47 tok/s** as the active completion target. This supersedes
the prior 50 tok/s amendment; neither the existing 11.2817 tok/s screen nor
theoretical 42/47 projections close the goal. Continue the staged acceptance
below, including memory, correctness, and sustained-load gates. The internal
SSD assumption is 4.8 GB/s for planning only; it is not a measured rate.

Parent: [`../splash-iq3-expert-prefetch-50tps/tasks.md`](../splash-iq3-expert-prefetch-50tps/tasks.md).

Rules: one task at a time; write and run every test the agent can think of,
including failure and boundary cases; update this file with status and commit
hash immediately; update `implementation_notes.md` as work proceeds; commit after
each task. A task is not done because the happy path passes.

## Stage 0 — review, device, memory, traces

- [x] **T0.0 — External review and refinement.** Files:
  `reviews/codex-terra.md`, `reviews/agy-gemini-3.8-flash.md`, `spec.md`,
  `plan.md`, `tasks.md`, `implementation_notes.md`. Codex/Terra
  (`gpt-6.1-terra`, read-only) and Gemini 3.8 Flash (`agy`, plan mode) reviewed
  the draft. Both found: the 12.82 GB row is 90/80 (actual 80/70 is 12.944 GB;
  3,500 + 80/70 is 13.862 GB = 46.17 tok/s and is not a 47 route); a 4.85 GB/s
  gate with 3,400 leaves only 0.35% headroom; the engine startup budget is
  17.996 GB, not 18 GiB; C3 must be 7,168 + 1,024 = 8,192; the predictor replay
  is synthetic, not T4; group physical bytes must be charged. The spec now uses
  the 3,500 42 profile, the 3,584 47 profile, phase-aware memory, real-predictor
  replay and 4,096-token burns. Both reviewers' "neither established" verdict is
  accepted: 42 is the floor, 47 the conditional target. Test: both reviews exist;
  every P0 is reflected in the spec/plan; no stale 12.82-as-80/70, 3,500-47,
  0.90-only or 8,192+1,024 claim remains. Commit.

- [x] **T0.1 — Commit the parent evidence this spec relies on.** Files:
  parent `evidence/t73af2-prefetch-admission-20261102/`,
  `evidence/t7.3x2-extent-bandwidth-20261102/`, `scratch/spatial-locality.json`,
  `scratch/victim-cache-results.jsonl`, `scratch/two-tier-*.json`,
  `scratch/lookahead-*-results.jsonl`; copied replay snapshots to
  `evidence/t0.1-parent/`, moved Ruby prototypes and extent harness to `tools/`,
  and added focused tests. Do not commit unrelated `.DS_Store` or untracked
  files. Test: Ruby syntax checks pass; focused suite passes (5 runs, 25
  assertions); replay miss/byte outputs match the recorded snapshots; the C
  harness passes `cc -fsyntax-only`. Fail-first: incrementing the expected
  baseline miss count made the equality test fail with the expected/actual
  mismatch; restored the snapshot and its SHA-256. Only intended paths were
  staged. Bookkeeping, not a speed result.

- [x] **T0.2a — Harden and test the extent benchmark harness.** Files:
  `tools/iq3_extent_bandwidth.c`, new C harness tests. Validate numeric input,
  overflow, extent alignment, file coverage, short reads and buffer hashes;
  use a small deterministic temporary-file fixture so this task runs without
  a physical-drive benchmark. Test bad arguments, file-boundary extents, worker failures
  and hash mismatch; sabotage each check and require a diagnostic failure. No
  model/GPU. Integrated tool/test commit `68f77217`. Focused tests pass: 4 runs,
  58 assertions; ASan/UBSan passed in the agent worktree. Updated the old
  byte-identical-copy assertion to verify the parent receipt remains and the
  hardened harness compiles. Integration follow-up `a05ffb95` gives the new
  tests unique constants; the combined suite passes 149 runs/915 assertions.
  No SSD/model/GPU. Commit.

- [x] **T0.2b — Internal AP0512Z extent benchmark waived by user.** Use
  4.8 GB/s as a planning assumption; do not run a new extent or mixed-GPU
  benchmark and do not describe the assumed rate as newly measured. Historical
  ~4.1 GB/s at ~2.1 MB remains context. Final performance is decided by native
  `/status` acceptance runs. No external SSD or volume.

- [x] **T0.3a — Source/accounting pre-audit.** Files:
  `evidence/t0.3-memory/source-preaudit.md`, `spec.md`, `plan.md`, `tasks.md`.
  Distinguish allocated bytes from `MemoryPlan` reserves, inspect state staging
  and prefill lifetimes, and redo the matched-profile arena-delta projection.
  Finding: the 0.805 GB pipeline/runtime reserves are not buffers; the 0.119 GB
  state staging is in use. Former reclaim targets are withdrawn. Test: cited
  source lines and committed receipts agree with the note; the short arithmetic
  check reproduces the deltas/projections; `git diff --check`. No model or
  project tests. Commit.

- [x] **T0.3b — Exact sizing and physical-savings inventory (negative gate).**
  Files: `tools/iq3_layout_bytes.rb`, `test/iq3_layout_bytes_test.rb`,
  `evidence/t0.3-memory/layout-inputs.json`, `layout-report.json`,
  `layout-report.md`, `spec.md`, `plan.md`. Exact source-geometry sizing
  reproduces the observed current arena and calculates the 60/3,400, 60/3,500
  and 60/3,584 profiles with a provisional block-weighted L2 distribution.
  The projected max-context footprint exceeds the OS cap by 1.226/1.436/1.612
  GB. Inventory found no safe owned allocation that closes the gap: reserves
  are accounting only; state and expert staging are live; prefill release and
  restore is not implemented. Result: no profile is memory-approved; Stage A
  cache work is blocked pending a smaller replayed profile or a verified
  physical-allocation change. Test: `ruby -c` and the focused suite pass (3 runs,
  24 assertions); fail-first increased the 3,400 arena expectation by one byte
  and failed with expected 13,187,235,841 / actual 13,187,235,840; restored and
  passed. No model/GPU. Evidence commit recorded below.

- [x] **T0.3c — Expose exact read-only ExpertStore capacity planning.** Files:
  Splash `runtime/model/ExpertStore.hpp/.cpp`, focused capacity-plan test.
  Factor the constructor's existing sizing rules into a no-allocation planner
  that reports fixed/staging/table bytes, exact per-layout pool membership,
  slots, aligned arena bytes and buffer-cap splits. The constructor must consume
  the same plan so projection and allocation cannot diverge. Test normal,
  isolated, stream-all, too-small budget, split-at-buffer-cap and impossible
  single-buffer cases. Constructed-store statistics parity is split out to
  T0.3d. Fail-first corrupt a planned slot count and confirm the planner test
  fails. No L2 behavior or allocation change; this API does not
  approve any cache profile or reopen the negative memory gate. Merged Splash
  commit `51bb2c1`. Integrated focused tests passed: capacity planner and
  `--isolated-geometry-leases`; the latter emitted only the existing missing
  `host-step.metallib` warning. Agent fail-first at the exact buffer cap failed
  as expected. No model/GPU.

- [x] **T0.3d — Cross-check planned capacity against constructed store.** Files:
  Splash `dev/tests/engine/expert_store_capacity_plan_test.cpp` and, only if
  required to expose existing allocation statistics, `ExpertStore.hpp/.cpp`.
  Using synthetic backend fixtures, compare planned per-layout slots/bytes to
  the constructed store's arena/statistics in normal and isolated modes. If the
  fixture cannot expose a value without a model or Metal payload allocation,
  document that specific limit and test the strongest available constructor
  invariant. Fail-first perturbing a reported arena size must make the parity
  test fail. Splash integrated commit `cdd2018`. Planner-only and synthetic
  Metal parity runs passed; +1-byte sabotage failed on arena-size mismatch.
  No model/GPU; only small fixture arenas were allocated.

- [x] **T0.3e — Sweep exact cache capacity against replay demand.** Files:
  `tools/iq3_profile_sweep.rb`, `test/iq3_profile_sweep_test.rb`,
  `implementation_notes.profile-sweep.md`. Combine source-layout byte sizing
  with two-tier replay across configurable L2 capacities; the tool reports
  exact arena bytes, projected max-context footprint, demand bytes and required
  read rate.
  Label short or synthetic predictor runs as exploratory; only same-process
  real traces can qualify a demand projection. Actual 42-floor viability is
  deferred to T0.6c with complete predictor traces. Test known
  3,400/3,500/3,584 geometry,
  capacity boundaries, malformed inputs and replay labeling. No model/GPU.
  Integrated commit `d3127347`. Exact arenas: 3,400 = 13,187,235,840 B;
  3,500 = 13,396,606,976 B; 3,584 = 13,573,210,112 B. Demand remains an
  explicitly labeled 2.1 MB/expert proxy, not physical I/O. Focused tests:
  layout 5/42, sweep 7/48, trace validation 12/114, two-tier replay 20/117;
  all pass. Three fail-first checks detected sabotaged sizing/label/capacity
  behavior. An exploratory 128-token L2=1,869 run produced 30.0174 GB proxy
  demand/128 outputs and needs 10.194 GB/s for 42; it is not a live predictor
  or physical-I/O result. Raw output is in `evidence/t0.3-memory/`.
  No model/GPU. Commit.

- [x] **T0.3f — Find the largest projected profile under the caps.** Files:
  `tools/iq3_memory_capacity.rb`, `test/iq3_memory_capacity_test.rb`,
  `evidence/t0.3-memory/memory-capacity.json`. Search the exact layout capacity
  under the decode and OS caps without counting accounting reserves as freed
  memory. Keep the +200 MB max-context growth labeled as an unverified estimate
  and count zero proven physical reclaim or prefill release. Result: L2=1,869
  is the largest arithmetic fit, only 1,158,264 B below the OS cap; L2=1,870
  exceeds it by 1,430,408 B. This is a projection, not an approved live profile.
  Test: 8 runs/67 assertions; boundary, reclaim-inventory and invalid-input
  sabotages failed diagnostically and were restored. Integrated commit
  `bd144b98`. No model/GPU. Commit.

- [x] **T0.3g — Optimize exact per-layout cache allocation.** Files:
  `tools/iq3_layout_cache_optimizer.rb`,
  `test/iq3_layout_cache_optimizer_test.rb`,
  `evidence/t0.3-memory/layout-cache-optimizer.json`. Given a total byte budget,
  allocate global L2 slots across the exact expert layouts and replay the paired
  route trace using each layout's real payload bytes; minimize source-demand
  bytes, not miss count. Include the fixed per-block L1 allocation and exact
  arena alignment from `iq3_layout_bytes.rb`. Compare against the current
  block-weighted/uniform-slot allocation. Tests: deterministic optimum on a
  small brute-force fixture, exact byte cap and alignment boundaries, layout
  isolation, malformed traces and zero-cap behavior; sabotage the objective
  and require a different/worse result. No model/GPU. Any short-trace outcome
  remains exploratory and cannot reopen the memory gate. Tool/tests commit
  `6ba5c332` (source `0348d8bc`); evidence commit `c143e203` (source
  `8f41c834`). The exact prefill-seeded replay allocates 2,000 L2 slots under
  the 9,971,449,856 B arena cap and reduces projected decode source payload
  bytes from 28.635 GB to 27.355 GB (1.279 GB, 4.47%) versus the 1,869-slot
  block-weighted allocation. Cold-start decode improves 35.100→34.701 GB.
  Tests: 11 runs/60 assertions; fail-first checks cover objective, exclusivity,
  prefill seeding, L1 bounds and comparator budget. One short paired trace only;
  this is not physical SSD traffic, throughput, or memory approval.

- [x] **T0.4 — Raise the configurable trace maximum.** Files in the Splash
  worktree: `runtime/BoundedTrace.hpp`, `runtime/model/DecodeTrace.hpp`,
  `runtime/model/ExpertStore.cpp`, `runtime/ops/MoeTrace.hpp`, and the decode,
  MoE and ExpertStore trace tests. Use one strict parser with a 4 GiB maximum;
  leave each trace's default unchanged; reserve room for the slot-trace footer.
  Test: 4 GiB accepted; malformed, undersized and over-limit values rejected;
  one million records stream to disk with exact count and a clean end marker;
  the synthetic ExpertStore test records route/predictor/slot trace headers at
  the configured maximum. Fail-first: disabling the over-limit check made the
  MoE test fail with `trace limit accepted a bound above the cap`; restoring it
  made the suite pass. Commands and results are in `implementation_notes.md`.
  The live 1,024-output context capture remains T0.5b2. Cherry-picked into the
  active Splash branch as `0b994a4` (feature worktree commit `5564343`).

- [x] **T0.5a — Validate trace file completeness.** Files:
  `tools/iq3_trace_validate.rb`, `test/iq3_trace_validate_test.rb`,
  `evidence/t0.5a-validator/real-trace-validation.jsonl`,
  `implementation_notes.trace-validator.md`. Validator streams plain/gzip
  JSONL and checks begin/end markers, configured byte cap, exact supported
  counter, dropped count and truncation. Test: syntax checks and 7 runs/70
  assertions; fail-first disabling the count guard caused
  `InvalidTrace expected but nothing was raised`; restored and reran. CLI also
  validated the committed paired trace: 53 decode cycles, 53 token events,
  23,760 routes and 1,719,897 slot events. No model/GPU. Main-repo commit
  `d189762a`.

- [x] **T0.5b1 — Add process identity to slot trace.** Files:
  Splash `runtime/model/ExpertStore.cpp` and
  `dev/tests/engine/expert_store_test.mm`. Slot trace begin records now include
  `getpid()`; `--prediction-trace` requires positive equal route/slot PIDs.
  Test: focused `expert-store --prediction-trace` passed; setting slot PID to
  zero failed with the expected mismatch error. Splash commit `fe1db30`.

- [ ] **T0.5b2 — Capture context traces and burns.** Files:
  `evidence/t0.5-traces/`. One model process at a time; 128/1,024/4,096/7,168
  prompt contexts, greedy and sampled, ≥1,024 outputs; plus 8,192-prompt +
  1-token max-prefill; plus C0/C1 4,096-token greedy burns. Paired
  slot/MoE/real-predictor/token/cycle traces with explicit per-file limits;
  native status, footprint, swap, physical I/O, cold/warm. Test: route and slot
  trace begin markers carry the same positive PID; run T0.5a/T0.5c validators;
  token IDs match cycle outputs; no truncation; 7,168 + 1,024 = 8,192; 8,192 +
  1,024 is rejected; all files reconcile; TTFT reported separately. Live capture
  remains pending the memory gate; the separate drive benchmark was waived.
  Commit.

- [x] **T0.5c — Require same-process paired traces.** Files:
  `tools/iq3_trace_validate.rb`, `test/iq3_trace_validate_test.rb`. Add a pair
  validation mode that requires a positive integer `pid` in both begin markers
  and rejects mismatched PIDs, while preserving single-file validation for old
  evidence. Test same-PID success, missing/invalid/mismatched PIDs, malformed
  traces and CLI failure. Fail-first disabling the PID comparison must make the
  mismatch test fail. Focused suite: 12 runs/114 assertions; full suite at this
  point: 66 runs/443 assertions. Commit `992c14c8`.

- [x] **T0.6a — Implement isolated two-tier replay tool.** Files:
  `tools/iq3_two_tier_replay.rb`, `test/iq3_two_tier_replay_test.rb`,
  `implementation_notes.tier-replay.md`. Models per-block L1 LRU plus global
  exclusive L2 LRU; synthetic prediction is labeled synthetic. Cross-check on
  request 1 reproduced 20,438 L1 misses, 13,523 L2 hits, 6,915 SSD misses and
  14,521,500,000 estimated bytes at 60/3,500. Tests: 11 runs, 57 assertions;
  sabotaged protected-victim search failed with expected L2 hit 1, actual 0.
  Actual predictor parsing/join is tracked as T0.6b; captured real-trace replay
  remains a separate T0.6c gate. Main-repo commit `6be47f09`.

- [x] **T0.6b — Parse and join actual predictor events.** Files:
  `tools/iq3_two_tier_replay.rb`, `test/iq3_two_tier_replay_test.rb`,
  `implementation_notes.predictor-replay.md`. `--moe-routes` joins each
  `shadow_prediction` to target demand by exact request/cycle/lane/position,
  block and verify rows; source route, timestamps and expert-set parity are
  validated. Ambiguous mixed batches reject. Tests: replay suite 20 runs,
  117 assertions; fail-first cycle-key sabotage failed as expected. No real
  captured predictor trace was available, so this task adds parser support,
  not a real T4 result. Main-repo commit `c3d545ff`.

- [ ] **T0.6c — Replay captured real predictor records.** Files:
  `tools/iq3_two_tier_replay.rb`, `evidence/t0.6-replay/`. After T0.5b2 captures
  real `shadow_prediction` events, replay 60/3,400, 60/3,500 and 60/3,584 with
  real T4 records, any held-out 80/70 model, synthetic bound as control and
  oracle bound. Report demand, bytes/output, physical bytes, projected wall
  using the 4.8 GB/s planning assumption and per-window demand. Test LRU/ARC sensitivity and full
  trace reconciliation; never label synthetic rows as T4. Commit.

- [x] **T0.7a — Implement layout-aware co-occurrence grouping tool.** Files:
  `tools/iq3_group_cluster.rb`, `test/iq3_group_cluster_test.rb`,
  `implementation_notes.group-cluster.md`,
  `evidence/t0.7-group-tool/128-screen.json`. Parses existing slot traces,
  enforces `[block,pool]` boundaries and uses deterministic greedy pairing.
  Tests: 7 runs, 34 assertions; fail-first removal of pool partitioning failed
  with expected `[[0,4],[0,9]]`, actual `[[0,0]]`; restored and reran. Existing
  128-token screen: 2,448 route sets, 2,036 pairs, 1.0399× estimated uncached
  read amplification. This is not physical SSD demand and does not pass the
  group gate. Main-repo commit `abb9a85c`.

- [x] **T0.7b — Implement grouped-source replay tool.** Files:
  `tools/iq3_group_replay.rb`, `test/iq3_group_replay_test.rb`,
  `implementation_notes.group-replay.md`. Replays an unpadded group miss as
  the full pair payload, tracks partner use and cache reuse, and validates
  trace/group-map boundaries. Tests: 9 runs, 62 assertions; fail-first charging
  only the requested expert failed (expected 200 bytes, actual 100). The
  existing paired-trace screen estimates 39.76 GB at 3,400 slots and 21.64 GB
  at 6,464 slots; both exceed the target budgets and are exploratory only.
  The replay omits per-block L1 reservations, speculation and retries. Main-
  repo commit `6767ce60`.

- [x] **T0.7c — Implement tiered grouped-source replay.** Files:
  `tools/iq3_group_tiered_replay.rb`,
  `test/iq3_group_tiered_replay_test.rb`,
  `implementation_notes.group-tiered-replay.md`. Models per-block L1 plus
  global L2; tier changes are metadata-only and source misses charge the full
  unpadded pair. Tests: 10 runs, 67 assertions; fail-first one-of-two byte
  accounting failed (expected 200, actual 100). The short trace estimates
  22.575 GB and is exploratory, not a device/throughput result. Main-repo
  commit `57dd0fbe`.

- [x] **T0.7d1 — Implement/test full-trace group gate tool.** Files:
  new `tools/iq3_group_physical_gate.rb` and focused test. Define and validate
  a complete evidence schema; reject short-screen traces, missing context/pair
  coverage, truncation and incomplete byte accounting. Count demand,
  speculative reads, retries and layout-sized payloads; enforce the 4.8-GB/s
  planning screens of 14.13/12.81 GB total physical and 11.78/10.68 GB useful
  demand at 1.2× (42/47).
  Accept only L2 profiles 3,400/3,500/3,584 and require all 48 blocks to have
  their 60-slot L1 reservation; omitted blocks or invented capacities reject.
  Synthetic tests include one-used-of-two 2.0× amplification and fail-first
  byte omission. Final focused suite: 17 runs/63 assertions; short-run,
  layout-payload, context-limit, profile and block-coverage sabotage failed as
  expected. Commit `717dcfc7`.

- [ ] **T0.7d2 — Run full-trace group physical-byte gate.** Files:
  `evidence/t0.7-groups/`. Run the validated cluster and replay tools on T0.5b2
  context traces; include per-block L1 reservations, grouped L2 hits, speculative
  bytes, retries and layout-sized payloads. At 4.8 GB/s, planning screens are
  42 total physical ≤14.13 GB and 47 ≤12.81 GB; at 1.2× useful demand must be
  ≤11.78/10.68 GB. Test held-out
  contexts, one-used-of-two 2.0× case, layout boundary and full-byte accounting.
  The short paired-trace screen does not count toward this gate.

### T1.4g — Transition governor after measured prefill release — done

- [x] Files: Splash `runtime/model/ModelFactory.hpp`, `Runtime.cpp`,
  `runtime/engine/RuntimeResources.mm`, and `dev/tests/engine/runtime_resources_test.mm`.
  Pass the actual released shared-prefill byte count from the completed prompt
  callback; only then transition the governor to
  `min(decode cap, configured cap, startup budget + measured released bytes)`
  before attempting arena growth. If release telemetry is absent or transition
  is refused, retain the old cache and continue decoding. Verify the exact
  governor limit in the successful growth fixture and retain the refusal
  fixture. Fail-first by disabling the transition must make the growth test
  fail diagnostically. Run focused growth/refusal tests, memory-governor, and
  runtime-bootstrap. This enables post-prefill growth but does not approve the
  larger profile; T2.2 remains the physical memory gate. Splash commit
  `4bf5688`. Focused growth and refusal fixtures, memory-governor, and
  runtime-bootstrap passed. Fail-first disabling the transition failed with
  `the expert store did not grow after the completed prefill`. The full
  runtime-resources suite was also attempted and stops earlier at its startup
  memory admission fixture (`0 MiB reclaimable`); it did not reach these tests.

## Stage A — intended 42 tok/s floor (runtime cache remains memory-gated)

**Immediate stop condition:** continue working until the interim 15 tok/s gate
passes; it does not replace the 42/47 acceptance work. Same-capacity L2 replay
did not reduce the current trace's demand, and larger cache growth remains
memory-gated.

- [x] **T1.0a — Record the 15 tok/s tuning screen.** Files:
  `evidence/15tps-screen-20261102/`, `implementation_notes.md`. Compare the
  current ARC/DFlash profile with one-setting launch alternatives using native
  `/status` counters, explicit no-reasoning, 128 outputs and the frozen short
  prompt. Also record a ≥1,024-token attempt and any natural EOS before the
  minimum. Result: best 128-token screen 11.7253 tok/s; bounded:6/limit:6 was
  10.4229; the width-8 long attempt stopped at 804 tokens at 11.0976 tok/s.
  Follow-up fixed2/fixed3 verify rows measured 10.3375/10.0352; early-stage
  read submission was 6.24% slower than off controls; bounded:2/limit:2 was
  10.5642 with 4.651 GB unused prefetch. None reached 15.
  Preserve receipts, raw SSE, service counters, the 9,800M startup refusal and
  caveats. This is diagnostic evidence, not a pass.

- [x] **T1.0b — Check physical target verify width 4; rejected at Metal gate.**
  Isolated C++ engine build plus `verify-budget` and `model-configuration`
  passed. Production Metal compilation failed because the Apple MPP descriptor
  in `draft.metal` rejects width 4 (requires a multiple of 8 or 16), while
  `gdn.metal` requires eight simdgroups and indexes its recurrence/output for
  all eight. No Metal tests or model run; isolated code was reverted with no
  commit. Do not retry by changing only the row-count macro; any narrower path
  must redesign and prove the GDN/MPP kernels first.

- [ ] **T1.0c — Pass the interim 15 tok/s gate.** Files:
  `evidence/15tps-acceptance/`, `tasks.md`, `implementation_notes.md`. Use three
  native `/status` runs with ≥1,024 generated greedy tokens each on the frozen
  long-output prompt in `evidence/prompts/15tps-long-output.txt`; request 1,536
  tokens and reject natural EOS before 1,024. Median ≥15.0, each ≥14.5 tok/s,
  exact IDs versus the same INT8 target-only reference, live 18 GiB guard, and
  zero swap growth. TTFT excluded. Capture parity in a separate unscored pass
  with `SPLASH_TOKEN_TRACE`; keep token tracing disabled during scored runs.
  If an optimization misses, keep iterating; do not close the task on a
  128-token screen.

- [ ] **T1.0d — Reduce exposed expert-read scheduling stalls.** Files: isolated
  Splash worktree, `ExpertStore`/`SsdReaders` read scheduling and focused tests.
  Trace the synchronous per-block wait, implement one narrowly scoped
  scheduling change only if a real wait can be shortened, and keep current
  cache capacity and Metal math unchanged. Test demand-over-speculation
  priority, late/cancelled reads, publication and lease safety with fail-first
  cases. Build and run focused CPU tests before a native 128-token screen; only
  a clear gain proceeds to the ≥1,024-token 15 tok/s gate.

- [x] **T1.0e — Reject target-only decoding as a speed profile.** Files:
  `evidence/15tps-screen-20261102/iq3-target-only-longprompt-128-r1.*`, screen
  report and `implementation_notes.md`. On the same build and frozen long
  prompt, target-only greedy measured 9.2849 native tok/s versus 10.7762 for
  DFlash. Text matched the frozen greedy prefix, but token IDs were not
  captured. Test: native `/status` delta is exactly 128 tokens, one model
  process ran, and swap did not grow. The screen rejects this profile; it is
  not acceptance. Commit.

- [x] **T1.0f — Reuse predictor-admission scratch.** Files: Splash
  `runtime/model/ExpertStore.cpp/.hpp`,
  `dev/tests/engine/expert_candidate_selector_test.cpp`. Reuse resident,
  in-flight, expert-byte and selected-candidate buffers; compact active
  prediction rows in place. Integrated Splash commit `bc978d2` (agent commit
  `cd8533d`). Focused CPU test and full separate Splash build passed;
  fail-first reversing the active-row predicate failed with the expected
  active-row mismatch. This removes temporary allocations only; no live
  throughput gain is claimed.

- [x] **T1.0g — Screen GGUF MoE tile overrides; rejected.** Files:
  `evidence/15tps-screen-20261102/iq3-moe-auto-longprompt-128-r2.*`,
  report and `implementation_notes.md`. On known-good binary
  `e123cbca…`, forced `register` failed plan validation because shared
  `q20` weights have 640 inputs. With the override unset, the 128-output
  screen completed at 6.5036 native tok/s, 19,681.33967 ms; text SHA matched
  the target-only screen, but token IDs were not captured. This is slower
  than staged DFlash at 10.7762 tok/s. Stop using the auto/register override
  for this model. One-process rule held and the server was stopped.

- [x] **T1.0i — Make verify exploration cadence tunable.** Files: Splash
  `runtime/model/VerifyBudget.hpp/.cpp` and
  `dev/tests/engine/verify_budget_test.cpp`. Add opt-in
  `SPLASH_VERIFY_EXPLORE_CYCLES` (default 32; 0 disables forced full-row
  exploration); malformed, negative and overflowing values retain the
  default. Focused test passed; cadence sabotage failed with
  `two-lane cycles explore at another cadence`; restored test passed; full
  Splash build passed. Isolated commit `57794159`, integrated commit `824f466`.
  No live speed result yet; this remains a candidate until native A/B.

- [x] **T1.0j — Tune production SSD demand-reader count.** Files: Splash
  `runtime/model/SsdReaders.hpp/.cpp`, `runtime/engine/RuntimeResources.mm`,
  and `dev/tests/engine/ssd_readers_test.cpp`. Add opt-in
  `SPLASH_SSD_READERS=1..64` only for the production default pool; default 32
  and explicitly sized pools remain unchanged. Full build and focused test
  passed; parser sabotage failed with `the configured default reader count
  ignored SPLASH_SSD_READERS`; restored test passed. Isolated commit
  `a4d829fa`, integrated commit `f5f7c54`. No live speed result yet; test the
  16/32/48/64 ladder in sequential native screens.

- [ ] **T1.0h — Evaluate hybrid register gate/up with staged down.** Files:
  isolated Splash `runtime/ops/MoE.cpp`, relevant Metal kernels and focused
  tests. The register path is legal for gate/up K=2,560 in routed IQ3_S and
  shared Q2_0; down K=640 fails the register predicate for both formats. Keep
  down staged for all experts and add an opt-in `SPLASH_MOE_TILE=hybrid` path
  for Table16/register gate/up only. Preserve resident/missing filtering and
  output exactness; default staged and full-register behavior remain unchanged.
  Test legal/illegal K values, empty/full routed/shared sets, split-stream
  residency and fail-first partition sabotage. Build and isolated microbench
  before requesting a single full model screen. Integrated Splash commit
  `a8db468`; execution-plans, moe-trace and moe-hybrid pass in the combined
  root build. The parity test confirms exact expert routes and both paths within
  existing fp64 projection/rounding bounds; 1,124/20,480 BF16 values differ
  from staged by at most 0.00012207031. The isolated decode microbench improves
  random B1-B4 by 1.4/3.3/6.4/6.6%; pooled B1 regresses 0.6%, pooled B2-B4
  improve 4.7/5.3/4.0%. These are kernel timings, not model tok/s. Live model
  screen is pending; keep staged as default unless the native screen confirms
  a gain and token IDs match.

- [x] **T1.1a — Implement pure global slot metadata pool.** Files:
  new Splash `runtime/model/GlobalSlotPool.hpp` and focused
  `dev/tests/engine/global_slot_pool_test.cpp` (plus test-target registration if
  needed). Implement per-layout global slot IDs, per-block maps, L1 reservation
  accounting, generations, leases, protected epoch and global LRU victim
  selection. This task must not allocate expert payloads, change `ExpertStore`
  behavior or activate L2 while T0.3b is negative. Test hit/claim/release,
  stale-generation rejection, leased/protected victim exclusion, LRU ordering,
  reservation boundaries and exhaustion. Fail-first sabotage for LRU,
  generation, lease and protection each produced a diagnostic failure; restored
  suite passed. Review follow-up fixed foreign-pool handles, scope-exit lease
  release and impossible reservation configs; each new guard also failed under
  sabotage. CPU-only; no model/GPU. Integrated Splash commits `25b5c92` and
  `ba1f9f7`. `make test-global-slot-pool
  BUILD=/private/tmp/splash-integrated-shared-prefill-build` and integrated
  ASan/UBSan passed.

- [ ] **T1.1b — Integrate global slots into ExpertStore.** Files:
  Splash `runtime/model/ExpertStore.hpp/.cpp`, `SlotRecycler.hpp`,
  `dev/tests/engine/expert_store_test.mm`, new `expert_l2_test`. Implement the
  global per-layout slot pool, per-block slot maps, global indices, generations
  and leases. An L1 victim becomes an L2 resident without a payload copy; a hit
  claims the resident slot; an SSD miss reads staging and GPU-repacks into the
  projection planes (the existing path). Per-layout buffers stay below the
  14.302 GB single-buffer limit. Test: hit/claim/evict/lease/exhaustion; a copy
  counter stays zero on hits; the miss still repacks; sabotage the map and
  assert a wrong expert or copy. This integration is gated on a revised passing
  T0.3 memory plan; do not allocate the larger cache before that gate. No model.
  Commit.

- [x] **T1.2 — Kernel slot-map interface (source audit: already present).**
  Files audited: Splash `runtime/ops/MoE.cpp`, `dev/tests/engine/*`,
  `runtime/metal/kernels/common/moe_expert_slab.h`. Evidence the kernel addresses
  the global per-layout arena through the per-block slot map rather than a fixed
  per-block payload partition: `ops/MoE.cpp:50-55` requires `weights.slots` and
  `weights.slotTable` (`shape.experts * sizeof(uint32_t)`) and validates the
  routed segment as one table of `slots * output` rows;
  `ops/MoE.cpp:141,157,202,327` bind `weights.slotTable` into the expert passes
  and the grouping; `moe_expert_slab.h` documents routed expert `e`'s planes at
  `tile slots[e] * output_size / QUANT_TILE_ROWS` with the block's slot table as
  `slots`. `ExpertStore` allocates one arena per layout and passes the block's
  `slot[expert]` table, so no per-block payload partition exists to remove.
  The focused synthetic-map test is split out as T1.2a.

- [x] **T1.2a — Synthetic slot-map test.** Files: Splash
  `dev/tests/engine/` (Metal-capable fixture, e.g. next to
  `expert_store_test.mm`) and `runtime/ops/MoE.cpp` if a test seam is needed.
  Build one arena holding two experts' payloads and a two-entry slot map; a
  load through the map must produce bytes identical to the reference layout for
  the same expert set. Then sabotage the map (swap the two slots) and assert the
  staged bytes differ, i.e. the payload really is addressed by the map and not
  by position. No model/GPU beyond the synthetic store buffers. Implemented as
  `dev/tests/engine/moe_slot_map_test.mm` (Splash `MOE_SLOT_MAP`): BF16 keeps
  it to one plane — two 32-value payloads, `planes = {0,0,128}`,
  `slot_bytes = {64,0,64}`, `jobs = 2`, projection 0 only. Asserts the
  `{1,0}` map places job 0 in slot 1 and job 1 in slot 0, `{0,1}` reproduces the
  direct layout, and the swapped map differs. Result: 5/5 ok, `moe_slot_map_test:
  PASS`. Finding while writing it: each job names three source offsets
  (`sources[3*job + projection]`), so a two-job fixture must fill all six or
  job 1 silently re-reads job 0's bytes. Registered in `dev/native.mk`
  (`TEST_MOE_SLOT_MAP`) and in the `test-engine-metal` build and run lists
  (Splash `1199d11`; `make -n -B test-engine-metal` shows the target twice).

- [x] **T1.3a — Add bounded protected-candidate selection.** Files: new Splash
  `runtime/model/ExpertProtectionPolicy.hpp` and
  `dev/tests/engine/expert_protection_policy_test.cpp`. Deduplicate candidate
  keys, reject invalid confidence values, and keep the highest-confidence
  entries up to a caller-supplied L2 protection cap with deterministic ties.
  This CPU-only helper does not alter routing or access payload memory. Test
  zero/full caps, duplicates, confidence ordering, ties, NaN/infinity/range
  errors and stable output. Fail-first key validation, confidence validation,
  ranking, cap enforcement and duplicate handling each produced a diagnostic
  failure. Registered focused test and integrated ASan/UBSan passed. No
  model/GPU. Splash commit `b890c30`.

- [ ] **T1.3b — Integrate L2 replacement and protected epoch.** Files:
  Splash `ExpertCachePolicy.hpp`, `ExpertStore.cpp/.hpp`, tests. Global LRU
  (ARC sensitivity measured in T0.6b), protected bitmap/epoch, protected-fraction
  cap (initial 25%), demand priority. Test: a protected slot survives an
  unrelated miss; an over-cap set is trimmed by confidence; a leased slot is
  never evicted; each sabotage fails. No model. Commit.

- [x] **T1.4a — Release and recreate Qwen4Steps prefill scratch.** Files:
  Splash `Qwen4Steps.hpp/.cpp`, `Qwen4ExpTarget.hpp/.cpp`, `QwenTarget.hpp`,
  `Runtime.cpp`, `dev/tests/engine/qwen4_kernels_test.mm`. Release the target's
  prefill buffer only after the final prompt command has completed; keep it for
  partial prompts. Reallocate lazily before a later prompt and restore the
  zeroed scratch state. `allocatedScratchBytes()` feeds runtime physical-memory
  reporting. Test: release is idempotent; bytes fall to zero; next prefill
  restores the exact size and zero contents; an invalid chunk does not allocate;
  the lane policy keeps scratch for partial prompts. The runtime calls release
  only from the final command's completion handler. Fail-first caught a broken
  lane guard and a no-op release. Isolated Splash commit `4d9fb2c`, integrated
  Splash commit `c561775`. No model loaded.

- [x] **T1.4b — Release and rebuild shared PrefillArena.** Files:
  Splash `RuntimeArenas.hpp/.cpp`, `Runtime.cpp`,
  `model_execution_plan_test.cpp`,
  `implementation_notes.shared-prefill.md`. Release only after the final
  prefill command and when all lanes are complete/terminal; reconstruct the
  arena before a later prompt. Test: focused model-execution-plan test passes;
  fail-first premature/non-final release and skipped factory each fail with a
  diagnosed message; normal and instrumentation builds compile. Instrumented
  tracing retains the arena for `lastCapturedRows`. Integrated Splash commit
  `2a93ae5`.

- [x] **T1.4c — Add phase-aware MemoryPlan validation API.** Files:
  Splash `runtime/engine/MemoryPlan.hpp/.cpp` and focused tests. Add explicit
  prefill/decode phase validation: prefill ≤17.996 GB, decode ≤18.75 GB, OS
  `phys_footprint` ≤17.5 GiB and live 18 GiB guard in both phases. Test exact
  boundaries, phase changes, and rejection above each cap. This task must not
  change runtime call sites, guard behavior, arena size or L2 allocation. Focused
  `engine-memory-plan` test passed. Disabling the phase, OS-footprint or live
  guard check made its corresponding test fail with a diagnostic message;
  restored suite passed. Integrated Splash commit `a5ff59c`. No model/GPU.

- [x] **T1.4e — Keep RoPE inverse frequencies outside the released arena.**
  Files: Splash `runtime/model/Runtime.cpp`. `addRopeTables` and the verify
  buffers read `PrefillTensor::TargetInverseFrequencies`/`Draft` straight out of
  the shared prefill arena, which T1.4b frees after the last prompt, so the first
  decode after a completed prompt dereferenced a null arena (`EXC_BAD_ACCESS` in
  `addRopeTables`, caught by `runtime-resources`). Allocate the two tables once
  per runtime in `Impl`, fill them with the same `rotaryInverseFrequencies`, and
  bind those buffers from the decode paths. Test/fail-first: the unmodified tree
  crashed at `addRopeTables +92`; the fixed tree passes `runtime-resources`, and
  a real served generation after a completed prompt returns correct text. Splash
  commit `28a7754`.

- [x] **T1.4f — Validate phase admission after actual prefill release.** Files:
  Splash `MemoryGovernor.hpp/.cpp`, `Bootstrap.hpp/.mm`, `MemoryPlan.hpp`, and
  focused tests. The governor transition is allowed only when actual shared
  prefill allocation is zero and the release telemetry is valid; prefill/decode
  engine allocation caps are checked separately. `runtime-bootstrap`,
  `memory-governor`, and `engine-memory-plan` passed. Fail-first release,
  prefill-limit and governor-charge sabotages each failed diagnostically; the
  restored suite passed. The 18 GiB guard is unchanged; OS `phys_footprint`
  observations remain invalid and no arena growth is approved. Integrated
  Splash commit `9d79d24` (isolated source commit `2f0b238`). No model/GPU test.

- [x] **T1.4d — Refusal-safe post-prefill growth (profile remains memory-gated).** Files: Splash `RuntimeArenas.hpp`,
  `MemoryGovernor.cpp`, `RuntimeResources.mm`, `Bootstrap.mm`, tests. Depends on
  T1.4a/T1.4b/T1.4c. Release prefill scratch, then attempt growth under the
  phase admission policy; refusal must preserve/restore the load-time cache so
  the model can still serve. A larger profile is not approved until the live
  max-context memory gate passes. T1.4d verifies safe growth/refusal and
  fallback service; T2.2 separately proves whether a larger profile is viable.
  The
  current exact-size projections fail; do not grow L2 until the memory gate is
  reopened. T1.5 resolved the gap as not closeable by release, so the candidate
  is now the largest capacity the solver admits: **L2 = 1,869 slots** (exact
  arena 9,971,449,856 B), projected decode footprint 18.592 GB and max-context
  18.792 GB, i.e. 1.16 MB under the OS cap and 158.1 MB under the decode cap.
  One more slot (1,870) projects 1,430,408 B over the OS cap. This margin is a
  projection, not a measurement: a guarded short functional smoke can exercise
  the refusal-safe growth path, but it does not approve this profile. The
  replay at 1,869 slots
  (`evidence/t0.3-memory/profile-sweep-l2-1869.json`) is a synthetic-predictor
  screen, not a throughput result. Test phase refusal, async lifetime, and that
  a max-context request serves from the old cache when growth is refused.
  Larger-profile footprint and zero-swap acceptance belong to T2.2.
  **Implemented (Splash `9f6fb17`, `86118ad`):** `ExpertStore::grow()` rebuilds
  every arena at a raised budget while the store is released, re-points each
  bound block's projections, slot table and slot count at the new slots, and
  refuses a growth while a command may still hold them; a growth an admission
  refuses leaves the store released at its old capacity, which `restore()`
  takes back. `RuntimeContext::expertDecodeBytes` and
  `expertGrowthAdmission` carry the budget and its admission, and the command
  that completes a prompt grows the arena after
  `releaseSharedPrefillArena`, falling back to the load-time capacity when the
  driver refuses. `RuntimeResources::decodeExpertBudgetBytes()` sets the target:
  load-time capacity + the shared prefill scratch a completed prompt gives back
  + (`kDecodePhaseBudgetBytes` - the startup budget).
  Tests: `streamedGrow` in `expert_store_test` over four shapes (16->32,
  256->512, 512->1024, 256->512 slots) covers growth while live (refused), a
  refused admission (store stays released at the old capacity), a growth to the
  capacity already planned (false), the grown slot count against
  `planCapacity`, the bound block's slots, and output bitwise the resident
  experts'. Fail-first: skipping the re-bind fails "grown store holds 32 slots
  (32 planned) ... bound block 16 FAIL".
  **Runtime fix committed in Splash `3ae6bd4`.** Growth admission is checked
  while the old arena is live; refusal keeps the old cache intact. The loader
  now binds layer-owned MoE weights rather than a temporary return object, and
  the memory audit accepts released prefill scratch while retaining peak checks.
  Focused tests pass: model execution plans, memory audit, synthetic growth,
  synthetic refusal, and the full expert-store suite. Fail-first removing the
  refusal preflight failed with `unable to restore the expert arena: host
  memory reserve protected`; restoring it passed. Requiring nonzero prefill
  scratch in the post-prefill audit failed with `missing_measurement`; restoring
  the corrected audit passed. The full `runtime-resources` suite still fails
  earlier in its injected `HostMemory{0,0}` fixture, which predates this patch.
  A matching schema-v7 served smoke after the fix reached Ready and returned
  "Okay" (two completion tokens; about 3.44 tok/s in this tiny request). It is
  functional evidence only, not a speed or memory acceptance result; swap rose
  about 100 MB during the run. No new SSD benchmark was run; 4.8 GB/s remains a
  planning assumption. Remaining acceptance is live max-context footprint and
  swap with an admitted larger capacity (T2.2), not established by this smoke.
  Follow-up max-context screen: 8,191 prompt + 1 output completed with HTTP 200
  after 520.948 s, but the governor refused growth and the model served from
  the unchanged 4,128-slot load-time cache. Host headroom fell to 36,061,184 B;
  swap rose 421.50 MiB during the request and 864.25 MiB from server start.
  `/status.phase_memory.observations_valid` was false, so prefill release and
  phase peaks remain unverified. The runtime requested 12,389,141,376 B while
  the exact offline 1,869 candidate is 9,971,449,856 B of arena; reconcile
  their accounting scopes before another growth attempt. Raw screen:
  `evidence/t2.2-memory/`. The safe fallback is demonstrated; the candidate
  profile is not approved.

- [x] **T1.5 — Release/reuse measured physical allocations (resolved: gap not closeable).** Files:
  `MemoryGovernor.cpp`, `MemoryPlan.cpp`, `RuntimeResources.mm`, `MemoryAudit.cpp`,
  tests. Implement only T0.3b-identified physical savings sufficient for the
  selected cache profile; never count budget reserves. Test each lifetime and
  fail path; freeing a live buffer fails; reserve bytes alone cannot make an
  over-budget plan pass; max-context live `phys_footprint` stays ≤17.5 GiB with
  zero swap. If the measured gap cannot be closed safely, reduce/replay cache
  capacity or mark 42 blocked. Commit.
  Resolution: the shared-prefill release that T0.3b listed as "no safe
  release/restore lifecycle" is now implemented (T1.4b), and
  `tools/iq3_layout_bytes.rb` models the footprint *with that release applied*.
  It still projects 19.817/20.026/20.203 GB at max context for the
  3,400/3,500/3,584 profiles — 1,226.5/1,435.8/1,612.4 MB over the 18.79 GB OS
  cap and 1,066.9/1,276.3/1,452.9 MB over the 18.75 GB decode-plan cap. The
  1.99 GB release is therefore real but not sufficient: the arena itself grows
  by ~6.4 GB over the current 6.78 GiB. No T0.3b candidate closes the remainder
  (pipeline and overhead reserves are accounting bounds, state staging 118.8 MB,
  expert staging 880.8 MB at the cost of read batching). Per this task's own
  fallback, cache capacity must be reduced/replayed rather than released, so
  42/47 stay memory-gated at these profiles. Numbers are projections; the
  live `phys_footprint` gate still has to be run for any smaller profile.

- [x] **T1.6a — Add a CPU read-admission policy.** Files: new Splash
  `runtime/model/ExpertReadSchedule.hpp` and
  `dev/tests/engine/expert_read_schedule_test.cpp`. Model bounded in-flight
  bytes, request deadlines, demand/speculative priority, cancellation and
  deadline-miss accounting without performing I/O. Compile and run the focused
  test directly with the native compiler; do not edit `dev/native.mk` while the
  slot-pool task owns it. Test demand admission ahead of queued speculation,
  byte-budget boundaries, late requests, completion/cancel accounting and
  overflow. Fail-first checks for priority, exact-fit budget, exclusive
  deadline, cancellation acknowledgement, invalid ID and counter overflow all
  failed diagnostically when sabotaged. Direct focused and ASan/UBSan builds
  passed after integration. Splash commit `62ae076`; no runtime I/O wiring or
  model/GPU.

- [x] **T1.6b — Register the read-scheduler CPU test target.** Files:
  Splash `dev/native.mk`. Add the T1.6a test to the normal CPU test aggregate
  and a focused `test-expert-read-schedule` target. Test the registered target
  in a fresh build directory and the aggregate dependency graph; no runtime or
  behavior changes. Focused target passed in a fresh build directory, and a
  dry run confirmed inclusion in `test-engine-cpu`. Splash commit `a082481`; no
  model/GPU.

- [x] **T1.6c1 — Add byte-aware shared SSD scheduler core.** Files:
  Splash `runtime/model/SsdReaders.hpp/.cpp` and dedicated CPU tests. Extend
  batches with per-task byte sizes, deadlines and demand/speculative priority;
  enforce one in-flight byte budget across the shared reader pool, preserve
  demand priority over queued speculation, and keep bytes charged until active
  reads finish. Existing callers retain their current behavior until wired in
  T1.6c2; c1 alone is not a runtime budget claim. Test concurrent batches,
  exact-fit/over-budget reads, deadline expiry, demand ahead of queued
  speculation, active-read accounting, cancellation, retry and overflow; fail
  first by disabling each guard. Regular, ASan/UBSan and TSan focused tests
  passed. Fail-first checks detected shared-cap, reserve, cancellation/retry,
  deadline/retry, legacy fairness, per-index admission and saturation bugs; an
  ASan vector-reference UAF was fixed. Source commit
  `755f3f8114c8d83bd4348d7cf60c9cb1b70614fb` was cherry-picked into the
  integrated Splash branch as `f8bde01`. CPU-only, no model/GPU.

- [x] **T1.6c1b — Preserve caller-assisted scheduled finish.** Files:
  Splash `runtime/model/SsdReaders.hpp/.cpp` and focused scheduler/KV-history
  tests. Scheduled `finish()` must let its caller help execute eligible work
  through the same priority, deadline and shared byte-budget admission path;
  do not bypass the scheduler. Preserve the existing KV-history behavior where
  the host caller joins the pool readers. Test caller-assisted dispatch, byte
  accounting, cancellation, fairness and the existing 9-read gate. Queue
  dispatch must drain 8,192 small tasks within 150 ms in a regular build
  (3 seconds under TSan); fail-first restoring per-dispatch queue-wide sorting
  must trigger the diagnostic timeout. Sabotage admission/budget checks and
  require a diagnostic failure. No model/GPU.
  Source commit `327c661`, integrated Splash commit `8231edb`; regular suite,
  five repeats, ASan/UBSan and TSan passed. Cancellation sabotage failed with a
  diagnostic. Expiry sabotage busy-looped and was interrupted, so that failure
  mode is not claimed.

- [x] **T1.6c2 — Wire all shared SSD read callers.** Files: Splash
  `runtime/model/SsdReadRequests.hpp`, `ExpertStore.cpp`, `ExpertReadAhead.hpp`, `SparseRowStore.cpp`,
  `KvBlockCache.cpp`, `KvHistoryStream.cpp`, `KvPageTier.hpp`, `Runtime.cpp`,
  `runtime/engine/RuntimeResources.mm`, `dev/native.mk`, and focused tests.
  Submit exact per-task extent sizes and deadlines from every caller so the
  shared cap accounts for expert, KV and state reads. Preserve causal
  later-layer demand while earlier layers compute; label next-cycle predictions
  speculative; count physical bytes and deadline misses. A running `pread`
  cannot be canceled, so demand may wait for already-active work but must
  preempt queued speculation. Configure the one shared `SsdReaders` instance at
  `RuntimeResources.mm` with a finite byte budget and a reserve at least as
  large as the largest single demand task; speculation cannot consume that
  reserve. Include page-tier restores. Test each
  caller's byte mapping, global cap across
  mixed readers, deadline accounting, demand priority, cancellation/lifetime,
  output neutrality and causality; sabotage each mapping/priority check. Depends
  on T1.6c1b. No model/GPU. Commits: helper `ede7fa6`, ExpertStore `bb744b3`,
  KvHistoryStream `f0e99ea`, page/KV callers `d53ed7a`, budget setup in
  `RuntimeResources.mm` (256 MiB, largest-demand reserve). Code review:
  ExpertStore (`1367`, `1810`, `1954`), SparseRowStore (`446`, `546`),
  KvBlockCache (`314`), KvPageTier (`315`) and KvHistoryStream (`162`) all
  submit through `startScheduled` with exact per-task bytes and deadlines;
  readerless pools keep the legacy `run`/`runBatch` caller-only path, which is
  an explicitly supported mode. Focused suites in the integrated tree pass:
  `ssd-readers`, `ssd-read-requests`, `sparse-row-store` (90/170-byte rows),
  `kv-page-tier-host`, `kv-block-cache` (incl. expiry), `kv-history-stream`
  (incl. cancelled-demand metadata) and `expert-store` (Metal). The remaining
  gap is a single cross-caller integration test (several stores over one pool
  asserting one global cap), tracked as T1.6c3.

- [x] **T1.6c3 — Cross-caller shared-cap integration test.** Files: Splash
  `dev/tests/engine/ssd_readers_test.cpp` and one focused fixture. Construct at
  least two real callers (an `ExpertStore`-sized 4 MiB demand and a KV page
  restore) over one `SsdReaders` with a finite budget and a demand reserve;
  assert the global in-flight byte cap spans both, demand from one caller
  preempts queued speculation of the other, deadline misses are attributed to
  the caller that missed, and both finish output-identical with the scheduler
  disabled. Sabotage the reserve and the cross-caller accounting separately.
  No model/GPU. Depends on T1.6c2. Implemented as
  `ssd_readers_test.cpp:twoCallersShareOneCapAndReserve` (Splash `c07cefa`): a 4 MiB
  expert demand and a 416 KiB KV page over one pool with a 4 MiB reserve;
  asserts the second caller's demand uses the leftover room, the first caller's
  speculation stays queued through a 400 ms admission window, the global cap
  spans both batches and `bytesAdmitted` equals all four tasks. Fail-first:
  `reserve = 0` fails with "one caller's speculation consumed another caller's
  reserved bytes"; restoring the reserve passes.

- [x] **T1.7a — Add truthful status schema and validity flags.** Files:
  Splash `Status.cpp`, `ExpertStoreStats.hpp`, protocol/server schema, goldens
  and tests. Add schema v7, current exact single-tier L1/read counters, static
  phase budgets, and future L2/scheduler/physical-I/O/group/phase-peak fields.
  Unavailable fields must remain zero and explicitly invalid; do not fabricate
  live measurements. Splash integrated commit `eb7ddff`. Focused tests passed:
  runtime-status C++ test, native protocol test, and Python protocol suite
  (Python 3.11: 30 tests). Fail-first counter mis-mapping was detected and
  restored. No model/GPU.

- [ ] **T1.7b — Wire live status counters to runtime sources.** Files:
  Splash `ExpertStore.cpp`, `SsdReaders.cpp`, runtime memory/status call sites,
  tests. Populate L2 residency/hits/evictions/protection, physical and causal/
  speculative bytes, scheduler deadlines/in-flight/exposed gap, phase peaks,
  actual prefill release/reclaim, and grouped physical bytes only when those
  sources are implemented. Keep validity false for unavailable sources. Test
  monotonicity, reset, overflow, unavailable-vs-measured-zero and source-to-JSON
  mapping with fail-first sabotage. Depends on T1.1b/T1.3b/T1.4d/T1.6c2. No model.
  Commit.
  **Partial (Splash `status` commit this session):** `l1_slots_per_block` is now
  derived from the store's real pool membership (pool slots / pool blocks)
  instead of hardcoded `null`, with `runtime-status` green against the golden
  document. Deliberately not wired: `physical_read_bytes` stays invalid. The
  reader pool is shared by six callers (T1.6c2), so
  `ScheduledStats::bytesCompleted` includes KV/spill traffic and cannot be
  attributed to experts; reporting it under `expert_cache_status` would be a
  wrong number. `exposed_gap_ns`, causal/group bytes and the phase-memory
  observations remain invalid until their owners record per-caller physical
  bytes and phase peaks.

- [x] **T1.7b1 — Report shared PrefillArena release separately from footprint.**
  Files: Splash `Runtime.cpp`, `Status.cpp`, status types/goldens and focused
  tests. Report `phase_memory.shared_prefill_release_reported_bytes`,
  `shared_prefill_release_reported_valid`, and `shared_prefill_release_reports`
  from the actual `PrefillArena` release result. Keep OS phase-footprint
  observations invalid; allocator bytes do not prove pages returned to the OS.
  Test successful release, no-op release, and invalid phase-footprint status;
  fail-first detected fabricated footprint validity. `model-execution-plans`
  and `runtime-status` pass. No model. Splash integrated commit `6b397bb`.

- [ ] **T1.8 — Live 128-token screen at 60/3,500.** Files:
  `evidence/t1.8-screen/`. Interleaved 9,200 MiB control vs 60/3,500 + real T4
  L2, greedy seed42, native status, exact IDs, footprint/swap, no trace. Test:
  128 IDs, identical text/IDs, one process, no swap growth, footprint ≤17.5 GiB.
  Gate, not acceptance. Commit.

- [x] **T1.9a — Implement native-status rolling-window auditor.** Files:
  `tools/iq3_status_window_audit.rb`, `test/iq3_status_window_audit_test.rb`.
  Accept only complete native `/status` snapshots from one request at exact
  128-token boundaries; compute 256-token windows with 50% overlap and enforce
  run/window stability. Tests: 8 runs/60 assertions; fail-first disabling each
  stability predicate was detected. Commit `d2f1444d`.

- [x] **T1.9b — Capture native `/status` snapshots for window analysis.** Files:
  new `tools/iq3_status_capture.rb` and focused test. Poll only the native
  `/status` endpoint and stream request ID, generated-token count, cumulative
  decode wall and monotonic sample time; never derive timing from SSE. Preserve
  exact observed counts so the T1.9a auditor can reject missed 128-token
  boundaries instead of interpolating them. Test HTTP errors, malformed JSON,
  request changes, counter resets, duplicate counts and clean stop. No model
  run; use a local HTTP fixture. If the endpoint cannot expose the required
  counters during decode, record that exact API gap rather than fabricating
  samples. Syntax and focused suite passed (16 runs/57 assertions). Missed-
  boundary sabotage made the test fail with “expected explicit skip error,
  received timeout”; restoring the guard passed. Commit `17ab294f`. No model/GPU.

- [x] **T1.9c — Add acceptance-matrix receipt auditor.** Files:
  `tools/iq3_acceptance_matrix.rb`, `test/iq3_acceptance_matrix_test.rb`,
  `implementation_notes.acceptance-matrix.md`. Combine native status-capture
  and rolling-window receipts across the eight C cells and three repeats;
  check per-run floor, cell median, window stability, prompt/generation totals,
  and required exactness/memory/swap evidence fields. Never infer missing
  measurements or let synthetic receipts pass. Test malformed/incomplete
  receipts, duplicate/missing cells, wrong context/mode, 42/47 boundary cases,
  and fail-first disabling each gate. Focused suite: 21 runs/101 assertions;
  fail-first covered exactness, footprint, swap, process count, window/run/cell
  gates, device rates, predictor/group byte gates and 47 aggregates. Full
  sustained-spec suite after integration: 128 runs/724 assertions, all pass.
  No model/GPU. Kaplumba commit `c0af616c`.

- [ ] **T1.9 — 1,024-token C0/C1 greedy + sampled.** Files:
  `evidence/t1.9-1024/`. 128/1,024 contexts, ≥1,024 outputs, native status,
  rolling 256-token windows (50% overlap), exactness reference, footprint/swap.
  Test: all windows pass; every run ≥41.5, median ≥42.0; report the rate.
  Commit.

- [ ] **T1.10 — 4k/7,168-prompt context runs.** Files:
  `evidence/t1.10-context/`. 4,096 and 7,168 prompt contexts (7,168 + 1,024 =
  8,192 total); max-context KV/state; 42 floor; report the per-cell ceiling.
  Test: no guard violation, no swap growth, no truncated trace; 8,192 + 1,024
  is rejected. Commit.

- [ ] **T1.11 — 42 floor acceptance.** Files:
  `evidence/t1.11-acceptance/`, `tasks.md`, `implementation_notes.md`. All
  eight C cells plus B0/B1 4,096-token burns; three interleaved repeats; rolling
  windows and gap distributions; exactness, memory, cold/warm, thermal/IO.
  Test: every G cell median ≥42.0, every run ≥41.5, no window below 90% of the
  run median, both burns ≥42.0; report every run including failures. Commit.

## Stage B — 47 tok/s target (conditional)

- [ ] **T2.1 — Real improved predictor/group model (offline).** Files:
  Splash `expert_predictor_train` (C++), `ExpertPredictor.*`,
  `evidence/t2.1-predictor/`. Train a ~5 MB group/transition model on the
  1k/4k/7,168-prompt traces; held-out prompts; report real recall/precision and
  demand at 60/3,584. At the assumed 4.8 GB/s, the 47 screen is about 12.81 GB
  physical per 128 outputs with the full 2% overhead allowance; 80/70 alone is
  not enough (its synthetic row leaves only ~0.97% overhead room).
  Test: held-out split, leakage check, deterministic seed, cross-quant
  rejection. No model run. Commit.

- [ ] **T2.2 — Live max-context memory proof.** Files:
  `evidence/t2.2-memory/`. Test the 1,869-slot growth candidate first; test
  3,584 only if pursuing 47. Measure prefill/decode peaks, `phys_footprint`,
  guard and swap at max context. Pass only at ≤17.5 GiB, zero swap and decode
  plan ≤18.75 GB; budget reserves cannot count as savings. If 1,869 fails, do
  not approve growth; if 3,584 fails, report 47 memory-blocked. Initial screen
  served 8,191 prompt + 1 output from the unchanged 4,128-slot cache; growth
  was denied at 36 MB host headroom, swap grew 421.50 MiB during the request,
  and phase-memory status was invalid. This is a negative screen, not a pass;
  reconcile the runtime budget with the exact 1,869 arena before retrying.
  Commit.

- [ ] **T2.3 — Grouped repack (conditional).** Files:
  `tools/iq3_group_repack.rb`, `test/iq3_group_repack_test.rb`,
  Splash `WeightSource.cpp`/loader, `evidence/t2.3-repack/`. Build the
  byte-exact 4.2 MB 2-expert sidecar with manifest and per-expert hashes only
  if a fresh internal-SSD capacity check proves space for the ~55 GB sidecar,
  build workspace, and original model together. The last recorded free-space
  reading is 40.45 GB, so this task is currently blocked. No external storage
  may be used. If capacity passes, validate the loader and replay partner use
  and total physical bytes at the 4.8 GB/s planning assumption; do not run a
  standalone drive benchmark. Test: every expert payload hash matches; no re-quantization;
  absent/corrupt sidecar falls back; wrong quant/model hash rejected; one-used-
  of-two shows 2.0×; total physical bytes are charged. Commit.

- [ ] **T2.4 — Live 128-token screen at 60/3,584.** Files:
  `evidence/t2.4-screen/`. Same A/B discipline; exactness, memory, native
  status. Gate for T2.5. Commit.

- [ ] **T2.5 — 47 target acceptance.** Files:
  `evidence/t2.5-acceptance/`. All eight C cells, three repeats, native status,
  rolling windows, exactness, memory; report 47 medians and the eight-cell
  median. Use 4.8 GB/s only for planning; native `/status` acceptance decides.
  The T4 projection misses, and synthetic 80/70 leaves ~0.97% overhead room.
  Every run ≥46.0, median ≥47.0. If a cell's compute
  envelope <48.5 or 47 is memory-blocked, report the ceiling and keep 42.
  Commit.

## Stage C — delivery

- [ ] **T3.1 — Chat/WebUI integration.** Files: native chat/WebUI path, launch
  recipe, `handover.md`. Test: the winning profile runs through the real chat
  path with exact IDs, the guard/swap gates, and the documented command.
  Commit.

- [ ] **T3.2 — Final acceptance report.** Files:
  `evidence/final/`, `spec.md`, `plan.md`, `tasks.md`,
  `implementation_notes.md`. Every acceptance criterion demonstrated or
  explicitly reported as unmet with the measured reason; negative results and
  retractions included; raw receipts retained. Commit.

## Status log

| Task | Status | Commit | Note |
|---|---|---|---|
| T0.0 | done | ec2a2536 | reviews + P0 corrections |
| T0.1 | done | 6162f60a | parent evidence + offline replay tools |
| T0.2a | done | 68f77217, a05ffb95 | extent tests 4/58; combined suite 149/915 |
| T0.2b | waived | — | user directed 4.8 GB/s planning assumption; no new extent benchmark |
| T0.3a | done | ffb2f419 | source/accounting pre-audit; former reserves invalidated |
| T0.3b | done | 04c86817 | exact sizing; all profiles fail projected memory gate; no safe savings |
| T0.3c | done | 51bb2c1 | exact per-layout capacity planner; no allocation changes |
| T0.3d | done | cdd2018 | shared/isolated stats and Metal arena parity |
| T0.3e | done | d3127347 | exact layout sizes + proxy-demand profile sweep; focused suite passes |
| T0.3f | done | bd144b98 | max arithmetic fit L2=1,869; 1.16 MB OS slack; projection only |
| T0.3g | done | 6ba5c332, c143e203 | 2,000 L2 slots; 4.47% fewer projected decode payload bytes; exploratory only |
| T0.4 | done | 0b994a4, babcb6d | 2 GiB default file-stream cap; >1M records and truncation fail-first pass |
| T0.5a | done | d189762a | validator; existing paired traces pass; 7 runs/70 assertions |
| T0.5b1 | done | fe1db30 | slot trace PID writer + focused mismatch test |
| T0.5b2 | pending | — | live context traces + 4,096 burns |
| T0.5c | done | 992c14c8 | strict same-process slot/route pair validation; 12/114 |
| T0.6a | done | 6be47f09 | isolated two-tier replay; synthetic mode labeled |
| T0.7a | done | abb9a85c | grouping tool; 128-token screen is exploratory only |
| T0.6b | done | c3d545ff | actual prediction parser/join; no real trace captured |
| T0.6c | pending | — | replay real predictor records from T0.5b2 |
| T0.7b | done | 6767ce60 | grouped source replay; short screen exceeds byte targets |
| T0.7c | done | 57dd0fbe | tiered grouped-source replay; short screen exploratory |
| T0.7d1 | done | 717dcfc7 | exact L2 whitelist + 48-block reservations; 17/63 |
| T0.7d2 | pending | — | full context traces and physical-byte gate |
| T1.1a | done | 25b5c92, ba1f9f7 | CPU slot metadata; review fixes + sanitizer pass |
| T1.1b | pending | — | ExpertStore integration after memory gate |
| T1.2 | pending | — | kernel map |
| T1.3a | done | b890c30 | bounded CPU selector; focused + sanitizer pass |
| T1.3b | pending | — | L2 replacement/protection integration |
| T1.4a | done | c561775 | integrated Qwen4 scratch lifecycle; focused suite and fail-first pass |
| T1.4b | done | 2a93ae5 | shared PrefillArena release/restore; focused test and fail-first pass |
| T1.4c | done | a5ff59c | phase-budget API; phase/OS/guard fail-first pass |
| T1.2 | done | — | source audit: kernel addresses the arena via the per-block slot table; no fixed partition |
| T1.2a | done | MOE_SLOT_MAP | 5/5: map places payloads, identity reproduces layout, swap differs |
| T1.4e | done | 28a7754 | RoPE tables owned by the runtime; served decode runs after prefill release |
| T1.4d | done | 86118ad, 3ae6bd4 | refusal-safe behavior and live old-cache fallback verified; profile gate remains in T2.2 |
| T1.5 | done | 94cbd781 | T1.4b release modelled: profiles still 1.23/1.44/1.61 GB over OS cap; fallback = smaller profile |
| T1.6a | done | 62ae076 | CPU read-admission policy; focused + sanitizer pass |
| T1.6b | done | a082481 | registered focused and aggregate CPU test targets |
| T1.6c1 | done | f8bde01 | scheduler core; regular + ASan/UBSan + TSan; fail-first guards |
| T1.6c1b | done | 8231edb, dfd57fc | caller assist + indexed priority/deadline queues; 8,192-task stress and sanitizers pass |
| T1.6c2 | done | ede7fa6, bb744b3, f0e99ea, d53ed7a | all six callers scheduled; readerless fallbacks; per-caller suites pass |
| T1.6c3 | done | c07cefa | 4 MiB expert + 416 KiB KV page over one pool; reserve fail-first passes |
| T1.7a | done | eb7ddff | schema v7; unavailable runtime values explicitly invalid |
| T1.7b | pending | f020053 | scheduler snapshot integrated; source/physical/L2/memory values still unavailable |
| T1.7b1 | done | 6b397bb | shared PrefillArena release bytes reported separately; focused tests + fail-first pass |
| T1.0a | done | pending | tuning screens + 804-token width-8 baseline; diagnostics only |
| T1.0b | rejected | none | width4 blocked by Apple MPP and fixed-eight GDN; isolated changes reverted |
| T1.0c | pending | — | three ≥1,024-token runs on frozen long-output prompt at ≥15 tok/s |
| T1.0d | done | 535f2bf | remove per-batch read metadata vector; focused test + fail-first pass; no throughput claim |
| T1.0e | done | 0a2fae32 | target-only 9.28 vs DFlash 10.78 tok/s; rejected; diagnostic only |
| T1.0f | done | bc978d2 | reuse candidate-admission scratch; CPU test, sabotage and full build pass; no speed claim |
| T1.0g | rejected | 13e17d57 | forced register rejects Q2_0/640; auto tile 6.50 tok/s vs staged 10.78 |
| T1.0h | pending | a8db468 | focused parity/build pass; standalone decode gains; native model screen pending |
| T1.0i | done | 824f466 | cadence knob; fail-first and full build pass; live screen pending |
| T1.0j | done | f5f7c54 | production SSD worker count 1–64; fail-first/build pass; live screen pending |
| T1.4f | done | 9d79d24 | governor phase transition after verified prefill release; CPU fail-first pass |
| T1.4g | done | 4bf5688 | runtime governor transition uses measured released bytes; physical gate remains T2.2 |
| T1.8 | pending | — | 60/3,500 screen |
| T1.9a | done | d2f1444d | native status rolling windows; 8/60 |
| T1.9b | done | 17ab294f | native status collector; exact 128-token observations; 16/57 |
| T1.9c | done | c0af616c | 24-run receipt matrix; focused 21/101 + full 128/724 pass |
| T1.9 | pending | — | 1,024 |
| T1.10 | pending | — | 4k/7,168 |
| T1.11 | pending | — | 42 acceptance |
| T2.1 | pending | — | real predictor |
| T2.2 | blocked | — | prior max-context request used base cache; growth denied; +421.50 MiB request swap. Nov 3 fresh local checkpoint starts reached 1,994 then 1,076 MiB reclaimable vs 2,048 MiB reserve; `--max-memory 16G` selected 2,774 slots/5,670 MiB but was interrupted at unhealthy Metal command 1174 before any request. No live throughput/footprint result; see current handover. |
| T2.3 | blocked | — | grouped sidecar ~55 GB; last internal free-space reading 40.45 GB |
| T2.4 | pending | — | 3,584 screen |
| T2.5 | pending | — | 47 acceptance |
| T3.1 | pending | — | integration |
| T3.2 | pending | — | final report |
