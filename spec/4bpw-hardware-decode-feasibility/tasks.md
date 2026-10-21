# Tasks: hardware feasibility and implementation decision

Authorization: spec documents plus verification with existing tools/sources.
New prototypes and product implementation remain unauthorized. The 5% worthwhile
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
  - Commit: pending initial documentation commit; hash recorded immediately after.

- [ ] **T1 — Establish current comparison and tooling feasibility**
  - Files: spec evidence and notes; existing tools/executables only.
  - Intent: record source/binary/tool identities, flags and current GPU/memory
    state; check actual K4 route and existing counter/export capabilities.
  - Verify: nonempty supported tool output, truthful limits for missing temporary
    probes/tool components; distinguish source inspection from actual model
    dispatch. Do not load a model to bypass failed admission conditions.
  - Commit: pending.

- [ ] **T2 — Validate bounded capture and a complete decode timeline**
  - Files: spec evidence/notes; temporary outputs from unchanged existing probes
    and profiling tools, outside product sources.
  - Intent: reproduce native exact-K4 projection observation; obtain a useful
    normal-decode timeline if existing tools and memory permit it.
  - Verify: PSO/source/math/geometry identity, supported nonempty counter exports,
    units and trace scope, observer-effect limits, bounded capture footprint,
    orderly termination and GPU cleanup. Empty/missing exports are failures;
    model timeline unavailable leaves this task incomplete.
  - Commit: pending.

- [ ] **T3 — Attribute expensive work and competing explanations**
  - Files: evidence, notes, evidence-backed sections of `plan.md`.
  - Intent: distinguish integer/dependency pressure, resource management, memory
    waits, submission gaps, and K8 head/other work on the actual critical path.
  - Verify: time ledger with residual/overlap accounting, limiter vs utilization,
    compiler vs dynamic counts, and causal explanation tied to affected source.
  - Commit: pending.

- [ ] **T4 — Calculate candidate value and issue a feasibility decision**
  - Files: spec evidence, notes, plan and results in `spec.md`.
  - Intent: budget the >=5% whole-step saving, cost possible mechanisms, account
    for failed prior variants and make a bounded go/defer/reject recommendation.
  - Verify: fresh baseline where available; historical arithmetic clearly labeled
    otherwise; no overlap/percentage summation; no qualified implementation
    recommendation from counters alone. Missing evidence is an explicit outcome.
  - Commit: pending.

- [ ] **T5 — Later: prototype one justified mechanism and prove exactness**
  - Authorization: requires permission for new code; not granted by current task.
  - Files: prospective isolated Rust/Metal research files, focused tests and
    mutation/evidence records; exact files selected after T4 diagnosis.
  - Intent: one mechanism per independent commit, avoiding previously failed
    designs unless new causal/compiler evidence changes their premise.
  - Verify: selected-route mutation failure, actual-PSO corruption failure,
    restored bitwise raw FP32/final FP16 fixtures, real weights/shapes, ring/tile
    boundaries, offsets/tails, and unchanged unsupported paths. Then whole-chain
    rotating-weight paired/A/A measurements. Reject on any mismatch or no gain.
  - Commit: pending.

- [ ] **T6 — Later: prove >=5% with complete model comparisons**
  - Authorization: research with an existing qualified candidate is allowed;
    creation/modification of a candidate still requires T5 authorization.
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
