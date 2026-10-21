# Tasks: hardware feasibility and implementation decision

Authorization: the user explicitly requested implementation on 2026-10-21.
Rust/Metal prototypes and qualified product changes are authorized. The 5% worthwhile
threshold and 15.8 tok/s final target were explicitly confirmed on 2026-10-21.
Unchecked tasks are future work; partial checks must be logged without marking
their broader acceptance criteria done. Commit each completed step and record
its hash immediately afterward in the ledger.

- [x] **T0 — Draft and audit the four documents**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
  - Intent: confirm threshold/scope, audit prior counters and failed candidates,
    define requirements, mapped tasks, worth calculation, authorization boundary.
  - Verify: relative evidence links/paths, arithmetic, requirement/task mapping,
    no performance claim based on hypothetical savings, and documentation diff.
  - Outcome: scope/threshold confirmed; source/evidence paths and arithmetic
    checked; R1–R10 map to T1–T7; no unmeasured optimization qualifies.
  - Commit: `61a26335`.

- [x] **T1 — Establish current comparison and tooling feasibility**
  - Files: spec evidence and notes; existing tools/executables only.
  - Intent: record source/binary/tool identities, flags and current GPU/memory
    state; check actual K4 route and existing counter/export capabilities.
  - Verify: nonempty supported tool output, truthful limits for missing temporary
    probes/tool components; distinguish source inspection from actual model
    dispatch. Do not load a model to bypass failed admission conditions.
  - Outcome: exact source/probe/release identities recorded; native capture and
    profiling tools exist; `metal-objdump` unavailable (exit 72). No fresh
    full-model baseline/dispatch assertion is made: reported availability
    0.4–2.1 GiB was below the project's 14 GiB warning threshold.
  - Commit: `6cb96bd6`.

- [x] **T2a — Validate bounded projection capture**
  - Files: spec evidence/notes; temporary outputs from unchanged existing probes
    and profiling tools, outside product sources.
  - Intent: reproduce native exact-K4 projection observation without loading
    a model, using the unchanged archived capture probe.
  - Verify: PSO/source/math/geometry identity, supported nonempty counter exports,
    units and trace scope, observer-effect limits, bounded capture footprint,
    orderly termination and GPU cleanup. Empty/missing exports are failures.
  - Outcome: fresh Gate/Down exact-K4 captures and nonempty native text/JSON
    exports. Missing-node errors in the first attempt were detected despite
    process exit zero; separate profile/query calls succeeded. Both sessions
    terminated. Observations reproduce the old lead; no speedup is measured.
  - Commit: `14573fe9`.

- [ ] **T2b — Validate a complete normal-decode timeline**
  - Files: spec evidence/notes; existing profiling tools and release CLI.
  - Intent: obtain nonempty events for ordinary decode under valid model-memory
    conditions, and quantify recording perturbation versus unprofiled execution.
  - Verify: normal admission, actual checkpoint routes, GPU/CPU time correlation,
    no duplicated model capture resources, complete events and known observer
    effects. Currently deferred for memory conditions; no timeline claim.
  - 2026-10-21 retry: `gpuq status` reported 0.1–0.2 GiB top-unused and
    1654 MiB swap, below the 14 GiB warning threshold. No model was loaded;
    forced profiling would not meet normal-admission acceptance. T2b remains
    open pending valid memory conditions.
  - 2026-10-21 forced diagnostic: first `KAPLUMBA_FORCE_LOAD=1` run reached
    weight wiring but failed with `errno=35`, locking 15.38 of 16.06 GB. A
    second run with `KAPLUMBA_NO_PIN_TRELLIS=1` completed the 31/200 CLI request
    at 13.573 decode tok/s. It had 0 pinned bytes, 16.06 GB evictable packed
    weights, and `safe_context=0`; exclude from timeline/performance acceptance.
    Post-run swap was 4064 MiB versus 4072 MiB before the second attempt.
  - Progress-note commit: `fe7b99e7`; T2b itself remains open.

- [ ] **T3 — Attribute expensive work and competing explanations**
  - Files: evidence, notes, evidence-backed sections of `plan.md`.
  - Intent: distinguish integer/dependency pressure, resource management, memory
    waits, submission gaps, and K8 head/other work on the actual critical path.
  - Verify: time ledger with residual/overlap accounting, limiter vs utilization,
    compiler vs dynamic counts, and causal explanation tied to affected source.
  - Commit: pending.

- [x] **T2c — Forced diagnostic timeline and memory attribution**
  - Files: evidence and notes; existing system tools and release CLI.
  - Intent: collect a complete Metal System Trace with normal kernel execution,
    plus OS footprint and vmmap region summaries while loading/generating.
  - Verify: actual nonempty GPU events, model PID attribution, pin/admission
    overrides, observer overhead limits, no duplicate model or captured weights.
    Forced results cannot complete T2b or pass normal-memory speed gates.
  - Commit: `f26d46b0`.
  - 2026-10-21 outcome: completed the fixed31/200 run under an all-process
    Metal System Trace. PID1915 has 959 command-buffer rows and 99 driver-event
    rows. `MTLDevice.currentAllocatedSize` peaked at19,174,703,104 B
    (17.86 GiB); system-wide wired memory peaked at16.58 GiB. `/usr/bin/time`
    footprint was0.58 GiB and misses the Metal allocation. xctrace consumed up
    to5.6 GiB RSS while saving and materially perturbed speed/swap. All weights
    were unpinned and safe_context=0; this remains diagnostic only. No per-
    process swap cause or normal-decode timeline is claimed. See
    `evidence/t2c-forced-memory-trace.txt`.
- [x] **T4 — Calculate candidate value and issue a feasibility decision**
  - Files: spec evidence, notes, plan and results in `spec.md`.
  - Intent: budget the >=5% whole-step saving, cost possible mechanisms, account
    for failed prior variants and make a bounded go/defer/reject recommendation.
  - Verify: fresh baseline where available; historical arithmetic clearly labeled
    otherwise; no overlap/percentage summation; no qualified implementation
    recommendation from counters alone. Missing evidence is an explicit outcome.
  - Outcome: >=5% requires historical3.5635ms saving; old6.45% local QKV
    evidence requires>=78.59% affected-time fraction to qualify alone. That
    fraction/new mechanism saving is unavailable. Existing-tool evidence supports
    diagnosis, not integration. Verdict: insufficient evidence; no implementation.
  - Commit: `44d94143`.

- [ ] **T5 — Prototype one justified mechanism and prove exactness**
  - Authorization: explicitly granted by the user's implementation request.
  - Files: prospective isolated Rust/Metal research files, focused tests and
    mutation/evidence records; exact files selected after T4 diagnosis.
  - Intent: one mechanism per independent commit, avoiding previously failed
    designs unless new causal/compiler evidence changes their premise.
  - Verify: selected-route mutation failure, actual-PSO corruption failure,
    restored bitwise raw FP32/final FP16 fixtures, real weights/shapes, ring/tile
    boundaries, offsets/tails, and unchanged unsupported paths. Then whole-chain
    rotating-weight paired/A/A measurements. Reject on any mismatch or no gain.
  - Commit: pending.

- [x] **T5a — Screen shorter K4 tile live ranges**
  - Files: `crates/engine/tests/k4_load_schedule.rs`, evidence and notes.
  - Intent: move independent loads closer to consumption without changing FP
    expressions, K order, reduction or dispatch geometry.
  - Verify: compiled raw-bit comparisons at tail/unroll/offset boundaries and
    real projection dimensions; selected-kernel corruption must fail; restored
    path must pass. Interleave A/B and A/A on rotating projection buffers.
  - Outcome: serial and pairwise schedules passed 18 raw-word comparisons
    (nine shapes, two input families). Corrupting only the changed unrolled
    loop failed at K512/N256 row0 for both; restoring passed. Gate/Down median
    gains were 0.05–0.34%, below 3.50–5.34% A/A extremes. Reject both for
    integration; no full-model speed/quality acceptance claimed.
  - Commit: `2100a084`.

- [x] **T5b — Screen K4 unroll depths one and two**
  - Files: `crates/engine/tests/k4_load_schedule.rs`, evidence and notes.
  - Intent: reduce live resources while retaining each accumulator's ordered
    FP operations, SG8 partition and original reduction.
  - Verify: raw-bit checks at all existing shapes/input boundaries, actual
    changed-loop mutation failures, restored passes and longer A/B/A/A timings.
  - Outcome: both depths passed the18 raw-bit cases after mutation failures
    in their changed loops. Gate/Down median gains were -1.94/-9.01% (depth1)
    and -0.52/-2.76% (depth2). Reject; original depth4 remains selected.
  - Commit: `d5e62d90`.

- [x] **T5c — Screen packed aligned K4 activation reads**
  - Files: `crates/engine/tests/k4_load_schedule.rs`, evidence and notes.
  - Intent: replace four candidate-only half loads in the exact K4 unrolled
    loop with two aligned 32-bit loads and bitcast halves, preserving all FP
    conversions, expressions, order, geometry, product routes and tail code.
  - Verify: establish aligned indices; run all nine shapes and two input
    families against raw FP32 words; corrupt a candidate activation word and
    require the real-shape comparison to fail; restore and pass; then run
    rotating-buffer paired/A/A timing at Gate, Down and KV shapes. Reject on
    mismatch or gain within A/A variation. Command: `scripts/gpuq try -- env
    KAPLUMBA_K4_ACTWORD_EXACT_ONLY=1 cargo test -p kaplumba-engine --test
    k4_load_schedule -- --ignored --nocapture` (remove exact-only for timings).
  - Status: planned from the observed high instruction limiter; no local gain
    or machine instruction reduction is assumed.
  - Outcome: the aligned `uint`/`half2` candidate matched all18 raw-word
    comparisons (nine shapes, two input families). Candidate-only corruption
    failed on full Gate K5376/N21504 row0 (`c17fd8de` vs `c1ec208c`); restored
    candidate passed. Two saved timing sessions found Gate +0.00% / -0.08%,
    Down -0.07% / +0.05%, and KV -0.60% / -0.58%, all within A/A spread.
    Reject for integration; no machine instruction count or end-to-end gain is
    claimed. Raw repeat, second session and mutation logs are saved as
    `evidence/t5c-actword-repeat.log`, `evidence/t5c-actword-session2.log`,
    and `evidence/t5c-actword-mutation.log`.
  - Commit: `e0323c92`.

- [ ] **T6 — Later: prove >=5% with complete model comparisons**
  - Authorization: implementation and verification are authorized; retain the
    full exactness and normal-memory performance requirements.
  - Files: raw spec evidence/notes; isolated candidate/default binaries.
  - Intent: verify complete IDs and per-step logits, then perform two independent
    sessions of >=10 valid interleaved pairs plus A/A, preserving short benchmark
    settings. Measure normal admission, pinning, swap, footprint and other metrics.
  - Verify: R6–R8 including seeded sampling, default/source/repack identity,
    paired statistics, actual forwards, no rejected forced evidence, and 16k/
    TTFT/prefill/load/reset/3-bpw regression checks. A/A noise invalidates an
    unresolved benefit; a selected lucky run never passes.
  - Commit: pending.

- [ ] **T7 — Record final worth verdict and integration conditions**
  - Files: four spec documents and final evidence summary.
  - Intent: recommend integration only after >=5% qualification; separately
    report remaining time to 15.8. If evidence is unavailable or negative,
    publish that result and the single next discriminating experiment.
  - Verify: all claimed criteria trace to raw evidence, no production change
    has occurred under current authorization, temporary GPU sessions/executables
    are cleaned up, and the parent target is not closed prematurely.
  - Commit: pending.

## Ledger

- 2026-10-21: user confirmed >=5% as worthwhile, with 15.8 tok/s retained. User
  then authorized verification now while withholding implementation. Current
  working-tree server formatting, `scratch/`, and prefill-research files are
  unrelated and excluded from this spec's commits.
- First verification decision: insufficient evidence for product integration.
  T0/T1/T2a/T4 are complete. T2b/T3/T5/T6/T7 remain open; the entire research
  spec and parent performance goal are not marked complete.
