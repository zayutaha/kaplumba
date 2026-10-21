# Implementation notes: hardware decode feasibility

## T5b — Unroll-depth screen

- Extended the Rust probe to emit depths1/2/4 while preserving each SG's K
  visitation and original per-tile expression. Production sources unchanged.
- Depth1 changed-loop sabotage failed at128/16 row0 (`3edfddc0` vs `3f4adeb8`);
  depth2 failed at256/32 row0 (`bf77d3be` vs `c1880e55`). Restored runs passed
  the same18 raw-word cases. Raw `t5b-mutation-u*.log` and `t5b-u*.log` retained.
- Increased timing batches to128 dispatches for Gate/Down,1024 for narrowKV.
  Depth1 median gains Gate-1.9381%, Down-9.0107%, narrowKV-6.4352%; A/A extreme
  absolute apparent gains1.4733%,1.1953%,15.6290%. Depth2 gains-0.5222%,
  -2.7591%,-8.0264%; A/A1.8354%,1.8209%,16.0887%. No candidate speed claim;
  reject both and retain depth4. No full model loaded for these probes.
- Reproduction adds `KAPLUMBA_K4_SCHEDULE_UNROLL=1` (or2) to the T5a command.
- Before T5b reviewed durable oMLX references `quantized.h:715–790` and
  `qwen35_verify_qmm.py:25–31,138–167`; those use other formats/FP partitions.
  No source port. T5a was derived directly from the shipped kernel; reference
  review happened only before T5b, rather than before the first new probe.

## T5a — Bounded load-schedule experiment

- Implemented opt-in Rust/Metal test `crates/engine/tests/k4_load_schedule.rs`.
  It compiles the shipped exact K4 body and a generated load-order variant with
  identical default math options, geometry, FP expressions and reduction. No
  product shader/route changes. Four rotating buffers of one shape use at most
  231,211,136 B including padding; exactness uses one buffer at a time.
- Serial-load and two-tile-load windows each passed raw FP32 equality for K/N
  128/16,256/32,384/48,512/256,640/64,1024/1024,5376/21504,21504/5376,
  5376/1024, each with sinusoidal and half-boundary/subnormal/signed-zero inputs.
  Buffers have 32-byte offsets. These are synthetic weights and real projection
  dimensions, not real model-weight or per-token-logit qualification.
- Actual compiled-candidate sabotage XORs decoded state with1. The all-path
  mutation failed at128/16 row0. More specifically, unroll-only sabotage left
  the tail-only cases passing and failed at512/256 row0 for both windows:
  baseline `bd559f00`, corrupt candidate `bfca3894`. Both restored runs passed.
  Evidence: `t5a-mutation-*.log` and `t5a-restored-*.log`.
- Interleaved16 A/B pairs and16 A/A controls per shape,32 dispatches per timing,
  GPU command-buffer timestamps. Window1 median gains: Gate0.1458%, Down0.3357%,
  narrowKV-0.1577%; A/A largest absolute apparent gains5.3375%,4.1651%,11.5475%.
  Window2: Gate0.2397%, Down0.0492%, narrowKV4.5633%; respective A/A maxima
  3.5041%,4.7537%,6.4124%. With16 controls, the reported nearest-rank95th value
  is the maximum. None demonstrates benefit exceeding control noise. Narrow
  weights may fit cache; no DRAM-throughput claim is made.
- Reject these two schedules for product integration. Exact raw output does not
  substitute for finalizer/model equivalence; no candidate was integrated.
- Commands: `cargo test -p kaplumba-engine --release --test k4_load_schedule
  --no-run`; `scripts/gpuq status`; `scripts/gpuq try -- env
  KAPLUMBA_K4_SCHEDULE_WINDOW=1` (or2) `cargo test -p kaplumba-engine --release
  --test k4_load_schedule -- --ignored --nocapture`. Set
  `KAPLUMBA_K4_SCHEDULE_SABOTAGE=unroll KAPLUMBA_K4_SCHEDULE_EXACT_ONLY=1`
  for mutation failure; unset sabotage for restored runs. Raw logs under
  `evidence/t5a-*.log`. Pre-existing compiler warnings are retained in logs.
- First compile found unavailable `CommandBufferRef::error` and missing timing
  trait import; fixed harness compilation before running GPU checks.

## 2026-10-21 — Implementation authorization

- User explicitly requested implementation and completion after the diagnostic
  runs. New Rust/Metal probes and product changes are authorized, subject to
  existing bitwise, memory and performance gates. Forced diagnostics are allowed.
- Start T5a with shorter tile live ranges, preserving every FP expression/order.
  Historical intrusive profiles rank FFN high; fresh counters show 48 temporary
  registers. Neither establishes removable milliseconds. The bounded local
  probe tests that causal hypothesis; whole-model integration remains gated.
- Parallel read-only swap investigator found clean mapped trellis pages were
  unswapped in older vmmap samples while graphics regions swapped. Latest
  forced pin failure coincided with most global swap growth; current data cannot
  attribute it to this process or a specific allocation. No memory-policy change
  is justified by the MLX comparison alone.

## 2026-10-21 — Confirmed scope and drafting audit

- User: draft specification only, then verify whether implementation is worth
  doing; do not implement. Explicit answer: at least 5% faster, retaining the
  final 15.8 tok/s target. Verification uses existing tooling/sources; no new
  code or prototypes and no production edits.
- Initial HEAD: `c021b0f04a5b14d76833b6c26dba4facdba52998`. Exact K4 default
  commit: `62e336cf`. Existing release SHA-256 from the preceding build:
  `ed975284ffece868574c6ca6232b8816810df27291c09043a1b9e7892501cb77`;
  execution must recheck this rather than assume it.
- Read root `AGENTS.md`. No nested AGENTS files were found by the repository
  discovery command outside excluded scratch/reference/target trees.
- Existing dirty paths: server api/assets/worker Rust formatting, `scratch/`,
  and three prefill-research evidence/result files. Do not stage them.
- Read `spec/4bpw-decode-15_8/{spec.md,tasks.md,implementation_notes.md}`,
  its F3 raw Gate/Down/KV counters and native-capture source, and
  `spec/decode-boost-30pct/evidence/t93-tooling/README.md`.
- Current source: `linear_repacked.metal:5396` is the exact K4 PSO. Its K/FP
  ordering and MCG materialization are the baseline, not variables to relax.
  `linear.rs:2753` selects it before generic shortcuts; `:2484` trace logs only
  distinct names, not shape/call counts. A route helper result alone cannot
  prove actual model execution.
- Important observer effect: `model.rs:5545–5558` makes decode profiling force
  synchronization and disable deferred sparse input behavior. `GpuProfile`
  (`:1026`) inserts command-buffer stamps. Profile sums/gaps cannot be subtracted
  from normal decode as promised savings. `generate.rs:1314–1330` uses generated
  token count minus one over decode duration; retain actual-forward accounting.
- Existing F3 exact-K4 synthetic captures: instruction limiter 77–89%, occupancy
  34–40%, 48 temporary/24 uniform registers, no reported spilled bytes. Gate
  instruction utilization is only 25.60% versus limiter 89.01%; integer/complex
  utilization 57.11% versus limiter 74.77%. This supports testing competing
  explanations, not declaring pure integer saturation or a free occupancy gain.
- Existing negative evidence: F0 compiled bit/rounding failures; F1 partitions
  no gain; F4 shuffles neutral/slower; F5 64-bit loads slower; F7 private storage
  noisy and memory costly; F8 packed MCG slower; F9 LUT slower. F2 transform
  reuse's prior full-model median improvement was about 0.36%, below 5%.
  F11/F12 forced 7–8 tok/s comparisons do not qualify current-default speed.
- Historical arithmetic, independently recomputed: B=13.363 => 74.833495 ms;
  1.05*B=14.03115 => saving 3.563500 ms; 15.8 => 63.291139 ms, saving
  11.542356 ms. The 16,052,649,984 B useful-weight pass is not physical DRAM
  transaction telemetry. Do not convert GiB/s counters to decimal GB/s by label.

## Primary sources checked during drafting

- [Apple GPU performance workflow](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance):
  separates overlapping execution/shader profiling from isolated detailed
  command counters. This motivates unprofiled performance acceptance.
- [Apple counter statistics](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics):
  detailed counters collect commands without overlap; a captured projection is
  not the application critical path.
- [Apple memory-bandwidth measurement](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth):
  counters expose GPU reads/writes; scope and native exported units must still be
  inspected. The documentation Markdown was also read through its official
  `.md` URL because the browser renderer required JavaScript.
- [Apple profiling tools talk](https://developer.apple.com/videos/play/tech-talks/111374/):
  source cost annotations, SIMD execution history, heat maps and occupancy
  management provide mechanisms to investigate. Availability/usefulness on this
  exact installed toolchain must be verified; do not assume native disassembly.

## Verification starting conditions

- `scripts/gpuq status`: no live GPU holder (stale PID 58814 gone), queue zero,
  0.4 GiB top-unused, 8.0 GiB system-active pages, 1654 MiB global swap. These are
  current verification observations, not new model-speed evidence. A normal
  full-model comparison is not attempted under this reported availability.
- `/usr/bin/gpudebug --help`: version 1.0 and native replay/session commands
  present. `xcrun xctrace version`: 27.1 (27A9275). `xcode-select -p`:
  `/Applications/Xcode.app/Contents/Developer`. `/usr/bin/gpucapture` exists.
- `/tmp/kaplumba-4bpw-158-research` no longer exists. Historical temporary
  binaries/traces cannot be cited as currently runnable. Archived research
  sources are present in the parent spec; rebuilding one unchanged is allowed
  for verification, outside the repository. No new source is authorized.
- No test suite or benchmark has been run for this draft yet. No new coverage
  or speed claim is made. Subsequent checks and their limits must be appended.

## T0 drafting audit

- Four required files written in specification/plan/tasks/notes order. Checked
  cited repository paths, historical arithmetic, and mapping of R1–R10 to tasks.
  Existing-code checks are authorized; new-prototype and production tasks remain
  unimplemented. This documentation check makes no runtime coverage claim.
- Use the `caveman-commit` skill only for concise commit-message composition;
  repository AGENTS.md supplies the authorization/requirement to commit steps.
- T0 documentation commit: `61a26335`.

## T1 — Verification inventory

- Rechecked release/probe/Metal source identities and Xcode/Swift versions;
  `evidence/tool-identities.log` records output. Release SHA remains unchanged.
  `xcrun --find metal-objdump` exits 72; exact error in `evidence/disassembler.log`.
- Current `native_capture.swift` source SHA and rebuilt executable SHA exactly
  match historical F3. Compiled unchanged outside the repository; no new source.
- Current availability remained 0.4–2.1 GiB top-unused while global swap was
  1654 MiB. Do not misstate this as a freshly attempted admission rejection:
  no full-model load was attempted under that warning. Current actual-checkpoint
  dispatch and unprofiled 31/200 baseline remain unavailable.
- T2 split into bounded projection capture (T2a) and full-model timeline (T2b),
  after amending the plan. The former can be verified now; the latter remains
  a real missing requirement and must not inherit the synthetic results.
- T1 inventory/plan amendment commit: `6cb96bd6`.

## T2a — Fresh unchanged-K4 capture verification

- Rebuilt the existing `research/native_capture.swift` unchanged. Commands:

  ```sh
  swiftc -O spec/4bpw-decode-15_8/research/native_capture.swift \
    -o /tmp/kaplumba-hw-feasibility-20261021/native_capture
  scripts/gpuq status
  scripts/gpuq try -- env MTL_CAPTURE_ENABLED=1 \
    /tmp/kaplumba-hw-feasibility-20261021/native_capture "$PWD" gate \
    /tmp/kaplumba-hw-feasibility-20261021/gate.gputrace
  ```

- Gate: K5376/N21504, 1344 groups x256 threads; Down: K21504/N5376, 336x256.
  Each uses 57,802,752 packed bytes, synthetic values, default math, and exactly
  `linear_gemv_ishizuki_k4_colmajor_w2_exact_bench`. Both logs report finite
  outputs and no model load. Boundary checksums match historical F3; this is
  not a fresh full-output bitwise/model-equivalence claim.
- Replay through the probe's canonical flock wrapper, never directly alongside
  a model. It does not start an engine child, so there is no parent/child lock
  deadlock. Example (use the session ID actually returned):

  ```sh
  scripts/gpuq status
  scripts/gpuq try -- /tmp/kaplumba-hw-feasibility-20261021/native_capture \
    --replay -t /tmp/kaplumba-hw-feasibility-20261021/gate.gputrace \
    --timeout 60 -c status \
    -c 'profile run --gpu-state default --exec serial --embed'
  # After that tool call completes, use a separate invocation:
  scripts/gpuq try -- /tmp/kaplumba-hw-feasibility-20261021/native_capture \
    --replay -s SESSION -c 'go /performance/shaders' -c 'info comp0' \
    -c 'go /performance/timeline/counters/instruction_throughput' \
    -c 'info instruction_throughput_limiter' \
    -c 'info instruction_throughput_utilization'
  # Likewise inspect integer_and_complex, occupancy, occupancy_manager,
  # bandwidth, mmu, last_level_cache. Use 'fetch COUNTER --out FILE.json'
  # to retain counter samples/units, then terminate only this session.
  ```

- Important failed check: collecting profile plus querying all children in the
  same initial `--oneshot` invocation printed `Profile data collected` but then
  returned missing-node errors. Its process exit was still zero. Retained
  `evidence/gate-profile.log` records this failure. Reopening showed no loaded
  performance tree until a profile was collected in a persistent session and
  queried in a separate completed tool call. Do not treat exit zero as counter
  success. `gate-profile-session.log`, `gate-tree.log`, and `gate-counters.log`
  record the successful sequence. No claim about the debugger's internal cause.
- Gate persistent session12 and Down session17 collected successfully (7.1s and
  7.3s). A first one-shot collection took8.5s but its follow-on queries failed.
  Replay requested `default`; Gate session metadata listed resolved state
  `medium`. Timings include capture/cache/clock effects and are diagnostic.

| Fresh counter | Gate | Down |
|---|---:|---:|
| Instruction limiter |88.75%|85.04%|
| Instruction utilization |26.30%|26.36%|
| Integer/complex limiter |76.86%|77.82%|
| Integer/complex utilization |58.66%|59.55%|
| Total occupancy |39.75%|33.91%|
| Occupancy-manager target |43.40%|47.25%|
| Tool read bandwidth, GiB/s |167.38|174.35|
| MMU limiter |16.89%|16.69%|
| Last-level-cache limiter |22.37%|20.89%|

- Both actual PSO compiler records:380 instructions,324 ALU,70 INT32,9 INT16,
  51 FP32,40 FP16,21 device loads,48 temporary/24 uniform registers,0 reported
  spilled bytes. This reproduces the historical lead, not a removable-time
  estimate. Counter description identifies external-to-GPU memory, potentially
  device memory; do not relabel it as measured full-model DRAM throughput.
- Parsed all four JSON exports for nonempty samples, finite timestamps/values/
  averages, and explicit units. Integer arrays contain82/80 samples; bandwidth
  arrays32/31. This is evidence sanity checking, not kernel coverage testing.
- Captures were56MiB before profiling and143MiB Gate/118MiB Down after exports
  by `du -sh`. Those are disk usage, not measured process footprint. The source
  buffer sizes are bounded per projection; no model resources were duplicated.
- Sessions12 and17 explicitly terminated; `gpudebug --list-sessions` reports
  no active sessions. Final `gpuq` status: no live holder, queue0,2.0GiB unused,
  1654MiB swap. Global swap did not change across these bounded checks. This is
  not evidence that full-model admission/performance passes.
- No new source, product edit, default change, test mutation, model load, or
  candidate benchmark occurred. Complete normal-decode timeline and >=5%
  candidate qualification remain unavailable. T2a commit pending.
- Cleanup: automatic command review rejected forced deletion of the task-owned
  temporary directory. Moved it recoverably to
  `~/.Trash/kaplumba-hw-feasibility-20261021` instead. No GPU sessions/processes
  remain. Text exports retain content with trailing whitespace trimmed where
  required by `git diff --check`; JSON samples are unchanged.
- T2a evidence commit: `14573fe9`.

## T4 — Worth calculation and current decision

- No new implementation has been produced. Source-level inspection suggests a
  possible live-range/load-scheduling investigation: exact K4 unroll4 loads four
  state windows and their activation values before consumption. Changing that
  schedule could reduce resource lifetime or worsen latency hiding. The fresh
  counters cannot settle this, and earlier load/shuffle rewrites lost. There is
  no measured candidate improvement for this hypothesis.
- Rechecked Amdahl calculation: with local factor1.0645, reaching overall1.05
  requires affected fraction `(1-1/1.05)/(1-1/1.0645)` =0.7858988557. This is not
  an observed QKV fraction. Prior13.409/13.361 arm-median ratio is1.0035925455,
  and those runs were forced diagnostics with unresolved noise. Neither passes.
- T2b/T3 and the valid-model parts of R1/R5–R8 remain open. Do not call absence
  of evidence proof that the M4 cannot improve. It prevents a recommendation to
  implement the new hardware-driven optimization now.
- Current verdict recorded in `spec.md`: insufficient evidence for integration;
  the next discriminating check is a normal-decode timeline under adequate
  memory conditions, then measured critical-path savings.5% and15.8 stay open.
- Documentation and exported counters checked; no new runtime coverage claim,
  quality claim, or whole-model bandwidth/throughput result. T4 commit pending.
- T4 decision/evidence-budget commit: `44d94143`. Final ledger leaves the actual
  model timeline, causal-time attribution, prototype, full-model qualification,
  and final integration recommendation tasks unchecked.
- Final audit: all changes committed for this work are under this spec folder;
  `git diff --exit-code c021b0f0..HEAD -- crates scripts` passes. The release
  executable SHA remains `ed975284...b77`; referenced evidence files exist,
  JSON sanity checks passed, and documentation whitespace checks pass. Existing
  unrelated worktree files are untouched. No active native debug sessions or
  task-owned `/tmp` probe directory remain. No broad test suite was repeated.

## 2026-10-21 — Full-test retry status

- User asked to continue testing the feasibility work. The prior boundary remains
  documentation/existing-tool verification; no product implementation or new
  prototype was authorized by this request because the preceding instruction
  explicitly said not to implement yet.
- Rechecked `scripts/gpuq status` twice: no active GPU holder, queue 0, only
  0.1–0.2 GiB top-unused, 8.0 GiB system active pages, and 1654 MiB global
  swap. This is far below the documented 14 GiB warning threshold. No normal
  model load, full-decode timeline, or speed run was attempted; forcing one under
  these conditions would not satisfy R1/R3/R7/R8 and could only add invalid
  pressure diagnostics.
- Revalidated saved JSON counter exports with `jq`, ran
  `git diff --check c021b0f0..HEAD -- spec/4bpw-hardware-decode-feasibility`,
  and confirmed `git diff --exit-code c021b0f0..HEAD -- crates scripts`.
  Checks pass. These validate artifact integrity and unchanged product sources,
  not model behavior or a candidate's quality/performance.
- T2b/T3/T5/T6/T7 remain open. The implementation-worth verdict is still
  insufficient evidence: no candidate has passed the 5% gate, and no fresh
  full-model baseline exists. Retry full-model work only when normal admission
  conditions are available and the implementation boundary is clear.

## 2026-10-21 — Forced full-model execution diagnostic

- User explicitly requested a forced load after the normal force override was
  rejected by required weight wiring. GPU queue was empty before each attempt.
- Attempt 1 used `KAPLUMBA_FORCE_LOAD=1` with default pinning. Admission reported
  8.13 GB available, 24.61 GB estimated peak, and safe context 0. Wiring failed:
  15,379,218,432 of 16,059,351,040 requested bytes locked; 669,106,176 failed;
  `errno=35` (`Resource temporarily unavailable`). Engine rejected the load.
- Attempt 2 used the same fixed 31-token prompt / 200-token greedy CLI command,
  adding `KAPLUMBA_NO_PIN_TRELLIS=1` to bypass the pin requirement. Admission
  reported 16.67 GB available, estimated peak 24.61 GB, safe context 0, and
  16,059,351,040 bytes intentionally unpinned/evictable. Checkpoint loaded in
  20,141 ms; all 200 generated tokens completed. CLI metrics: TTFT 1,418.530 ms,
  prefill 21.881 tok/s, decode 13.573 tok/s, peak resident pages 619,184,128 B.
  The RSS-like peak-resident metric excludes Metal footprint and is not a memory
  acceptance value.
- Exact command shape: `scripts/gpuq try -- env -u` each non-default K4/profile
  experiment flag, `KAPLUMBA_FORCE_LOAD=1 KAPLUMBA_NO_PIN_TRELLIS=1`, then
  `./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"`
  with the fixed sky prompt, `--max-new-tokens 200 --temperature 0 --metrics`.
  No model binary, default, or source was changed.
- Final `gpuq status`: no live holder, queue 0, 0.7 GiB top-unused, 4064 MiB
  swap. The second run was an execution/smoke diagnostic only: all packed
  weights were unpinned, safe context was zero, and no complete Metal System
  Trace was collected. Its 13.573 tok/s cannot qualify as an ordinary baseline
  or prove an optimization worthwhile. T2b/T3/T5/T6/T7 remain open.

## 2026-10-21 — T2c forced Metal allocation trace

- Captured one fixed31/200 CLI run with the macOS Metal System Trace. Exported
  allocation, wired-level, residency, driver-event, command-submission, and GPU
  execution-point schemas. The complete trace and intermediate XML are
  temporary under `/tmp/kaplumba-hw-timeline-20261021`; retained summarized
  evidence is `evidence/t2c-forced-memory-trace.txt`.
- Model PID1915 had959 Metal command-buffer submission rows and99 driver-event
  rows. `MTLDevice.currentAllocatedSize` reached19,174,703,104 B (17.86 GiB).
  System-wide wired memory peaked17,803,935,744 B (16.58 GiB). The latter is
  not attributable to this process. The residency-set interval schema was
  empty. GPU execution-point rows lacked a process field, so attribution comes
  from command submissions and driver events.
- The forced/unpinned run reports `/usr/bin/time -l` peak footprint
  623,723,672 B (0.58 GiB), max RSS387,203,072 B, and0 process swaps; `vmmap`
  reports a virtual mapped-file region about18.7 GiB but near-zero residency in
  that particular process-region snapshot. These tools account for mapped and
  Metal-backed memory differently. Neither proves the mapped weights were
  physically absent nor provides process-attributed swap.
- `iogpu.wired_limit_mb=23000`; `vm.user_wire_limit` and
  `vm.global_user_wire_limit` both19,585,050,869 B. The forced trace began with
  existing global swap. System-wide swap rose about778 MiB during the
  capture/run, which cannot be assigned to Kaplumba.
- xctrace's recorder reached5,891,872 KiB RSS while saving its roughly1.3 GB
  trace, a major observer effect. The traced12.171 tok/s and global swap change
  are invalid for clean performance or causal swap claims. This completes only
  T2c's forced diagnostic capture; T2b/T3 and normal-memory gates remain open.
- Metal allocation is in the same approximate range as the user's cited18 GB
  MLX observation. This does not reconcile MLX's no-swap result: the Kaplumba
  run was forced, unpinned, already under system swap pressure, and competed
  with other Metal clients. Compare workload, Apple's recommended working-set
  size, wired limits, and OS-wide headroom before proposing any residency-policy
  change.
- Based on the fresh instruction-limiter counter (88.75% Gate / 85.04% Down
  with 26.30% / 26.36% utilization), amended the experiment plan with T5c: test
  two aligned 32-bit reads for the four activation half values in the exact K4
  loop. This is only a source-level load-count hypothesis. Existing arithmetic,
  precision, schedule, route, tail and default remain frozen; exact outputs,
  deliberate candidate corruption, and paired/A/A timings are required before
  assessing any implementation value.

## 2026-10-21 — T5c aligned activation-word experiment

- Added an isolated generated benchmark kernel in
  `crates/engine/tests/k4_load_schedule.rs`. The candidate reads the two
  aligned 32-bit words holding four activation halfs, bitcasts to `half2`, and
  converts the same half values to `float`. Production MSL, route and defaults
  were not changed. Input offset32 B and `r0=(lane%4)*2` prove word alignment;
  word indices are `(tk + tile*SG)*8 + lane%4` and `+4`.
- Exact run command:
  `scripts/gpuq try -- env KAPLUMBA_K4_ACTWORD_EXACT_ONLY=1 cargo test -p kaplumba-engine --test k4_load_schedule k4_activation_word_raw_bits_and_paired_timing -- --ignored --nocapture`.
  All18 comparisons passed: nine shapes, ordinary and adversarial half inputs,
  raw FP32 output words. Shapes include real Gate5376x21504, Down21504x5376,
  and KV5376x1024.
- Mutation command adds `KAPLUMBA_K4_ACTWORD_SABOTAGE=1`. It XORs one candidate
  word only when K>=5376; the selected path failed at real Gate K5376/N21504,
  row0, baseline `c17fd8de`, candidate `c1ec208c`. Restored full exact/timing
  test passed. Raw logs are in `evidence/t5c-actword-mutation.log` and both
  timing session logs.
- Two saved paired/A/A timing sessions (16 pairs each per shape; positive gain
  means baseline/candidate-1): Gate medians0.0000% and-0.0792%, versus A/A
  control spread1.19% and1.77%; Down-0.0722% and+0.0509%, versus1.71% and0.92%;
  KV-0.5961% and-0.5829%, versus6.75% and16.85%. Candidate is indistinguishable
  from noise or slower on every real shape; reject. No machine instruction
  reduction or end-to-end gain is claimed.
- Full test logs: `evidence/t5c-actword-repeat.log`,
  `evidence/t5c-actword-session2.log`; selected-path mutation log:
  `evidence/t5c-actword-mutation.log`. Runs were opt-in Metal probes under
  `scripts/gpuq try`; no model was loaded. `rustfmt --check` and `git diff
  --check` passed.

## 2026-10-21 — Installed MLX working-set comparison

- Read-only query reports MLX0.29.3, M4 Pro memory25,769,803,776 B (24GiB),
  and `max_recommended_working_set_size=24,117,248,000 B` (22.46GiB).
  `iogpu.wired_limit_mb=23000` equals that recommended size exactly;
  `vm.user_wire_limit` and `vm.global_user_wire_limit` are19,585,050,869 B
  (18.24GiB). Full output is in `evidence/mlx-working-set.txt`.
- Official MLX-LM's `maybe_set_recommended_wired_limit` calls
  `mx.set_wired_limit(max_recommended_working_set_size)` before generation.
  Apple's docs describe this as an approximate performance threshold and advise
  keeping total GPU resources below it; they do not promise swap-free operation.
- Both18GB decimal (16.76GiB) and18GiB (19.33GB) fall below this host's
  22.46GiB recommendation. The forced Kaplumba trace's19,174,703,104 B
  (17.86GiB) Metal allocation also falls below it. This makes an18GB MLX
  allocation plausible, but does not isolate the prior swap source: the trace
  had pre-existing swap, unpinned mappings, competing Metal apps, and a
  high-overhead recorder. No sysctl was changed.
