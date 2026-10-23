# Tasks: model process memory guard

The user has authorized implementation and Gemma 31B validation, including an
over-18-GiB stress run through force-load. The guard is additive to host-memory
admission; force-load cannot bypass the live cap. An external process-group
supervisor experiment failed with macOS EPERM and was discarded; the amended
in-process monitor design supersedes it.
Tasks T1-T2 are complete; D1 records an implementation-design amendment. The
remaining checklist is active implementation work.

For later implementation: one independently verifiable step at a time; record
real-path mutation failures before coverage claims, restore the mutation, run
focused/regression checks, update this ledger/notes immediately, then commit.
Reference `spec/model-memory-guard` and the task ID in each commit. Do not stage
another workstream's files. Model trials require the GPU queue and a separate
worktree/target. Lower-cap fixture processes precede any full model trial.

- [x] **D0 — Draft and review the guard documents.**
  - Files: `spec.md`, `plan.md`, this file, `implementation_notes.md`.
  - Intent: record confirmed process scope, 18 GiB cap, abort/exit action,
    fail-closed policy, proposed architecture and admission interaction.
  - Verify: required sections, R1-R10 mapping, task references, Markdown links,
    byte arithmetic, no completed implementation/evidence claim, docs-only diff.
  - Outcome: four documents drafted; consistency/link/reference/cap-arithmetic
    and staged whitespace checks passed. Only these documents are staged;
    product code unchanged. Admission interaction was clarified in T0.
  - Commit: `c5682747` (`spec/model-memory-guard: D0 draft process guard`).

- [x] **T0 — Resolve policy and freeze the implementation baseline.**
  - Files: these documents; future `evidence/provenance.json`.
  - Intent: retain host admission as a separate forecast, confirm proposed
    defaults, record worktree/source/toolchain/macOS/libc identities, and audit
    production loader/child-spawn entrypoints. No product change in this step.
  - Verify: no hidden policy decision, explicit model-PID set and launch modes,
    all integration paths named; distinguish draft proposals from measurements.
  - Outcome: live guard remains independent from host usage; existing
    force-load may enter the stress test but cannot bypass the live cap. Audited
    current loader, CLI, server owner and GPU lock. No product code changed.
  - Depends on: D0. Commit: `b26d6a9f` (`spec/model-memory-guard: T0 preserve admission policy`).

- [x] **T1 — Implement and validate the macOS process sampler.**
  - Files: proposed guard crate Cargo file, `platform.rs`, sampler tests;
    workspace Cargo files; `evidence/telemetry/`.
  - Intent: checked `proc_pid_rusage` V4 calls, current bytes and identity,
    separate per-PID peaks, checked aggregate, explicit errors/exit cases.
  - Verify: API/status/units, current CPU/Metal process readings, invalid PID
    and failed query; checked aggregation/overflow and process-set identity are
    covered in T2/T3. Alter the actual metric source and observe a failure.
  - Outcome: `proc_pid_rusage(RUSAGE_INFO_V4)` returns live bytes, UUID/start
    identity and separate lifetime/interval peaks. Invalid PID and current-
    process cases pass. A touched 32 MiB shared Metal buffer raised measured
    footprint by at least 16 MiB. Mutating `current_bytes` to zero failed the
    exact-path test at `sample.current_bytes > 0`; restored and all 3 tests pass.
    The first `--exact` command omitted the module prefix and matched zero tests;
    the corrected command executed one test and observed the expected failure.
    `cargo fmt --package kaplumba-memory-guard -- --check` passes.
  - Depends on: T0. Commit: `821124f3` (`spec/model-memory-guard: T1 live footprint sampler`).

- [x] **T2 — Implement the pure budget and deadline policy.**
  - Files: proposed `policy.rs`, clock/sample interfaces and focused tests.
  - Intent: fixed 18 GiB maximum, strict greater-than comparison, latched abort,
    recovery grace, cleanup confirmation, stale data and fail-closed decisions.
  - Verify: below/equal/one-byte-over, lower cap/invalid cap, transient breach,
    recovery without cleanup, ignored cancellation, exact deadline boundaries,
    clock errors, no duplicate trip, host-usage independence. Mutate comparison
    and stale-reading handling on the active path and observe failures.
  - Outcome: policy enforces strict `>`, rejects invalid caps/zero samples,
    checked-sums current bytes only, rejects duplicate/empty/overflowed sets,
    latches stale/failed/clock errors, and requires unload plus a later fresh
    under-limit sample before recovery. Tests cover exact cap/deadline, delayed
    reads, failure escalation, unload recovery, no auto-resume and arithmetic.
    Mutating `>` to `>=` failed the equality case; mutating gap `>` to `>=`
    failed the exact-deadline case. Both restored; all 19 tests pass.
    `cargo fmt --package kaplumba-memory-guard -- --check` passes.
  - Depends on: T1. Commit: `800191e0` (`spec/model-memory-guard: T2 budget policy`).

- [x] **D1 — Amend enforcement design after failed group signaling.**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
  - Intent: replace external supervisor/process-group signaling with an
    in-process monitor, atomic cancellation and self-SIGKILL enforcement.
  - Verify: capture EPERM from the actual macOS group-signal test; align R3-R10,
    task sequence and acceptance with the new model PID and future child rules.
  - Outcome: child/group IDs and `kill(pid, 0)` probes succeeded, while
    `kill(-pgid, SIGKILL)` returned EPERM. Process-group route rejected.
    Commit: `1f6c13b9` (`spec/model-memory-guard: D1 in-process enforcement design`).

- [ ] **T3 — Implement monitor runtime and self-termination.**
  - Files: `crates/memory-guard/src/runtime.rs`, guard exports, focused tests.
  - Intent: start before model work, sample the current PID, latch abort and
    fail-closed state, allow unload grace, then SIGKILL its own PID.
  - Verify: synchronous initial sample, lower-limit over-cap subprocess,
    parent survival and observable SIGKILL status; policy sampler/staleness
    failures remain covered in T2. Mutate active kill dispatch.
  - Outcome: in-process 100 ms monitor runtime starts only after a valid initial
    sample, latches the policy trip, and self-SIGKILLs after grace if unload does
    not recover. The child test touched 128 MiB under a baseline+2 MiB test cap;
    child exited with signal 9 and the parent survived. Mutating the actual
    dispatch from SIGKILL to SIGTERM made the test fail (`signal: 15` vs expected
    `9`); restored. All 20 tests pass serially; package rustfmt and diff checks
    pass. One parallel run exposed a flaky pre-existing assertion that lifetime
    peak is always >= a concurrent current-footprint sample; the isolated and
    serial reruns passed. No Gemma/model was loaded in T3.
  - Depends on: T1/T2/D1. Commit: `8c160359` (`spec/model-memory-guard: T3 in-process monitor runtime`).

- [ ] **T4 — Track model-owned helper processes fail-closed.**
  - Files: guard child registry/wrapper and child-process fixtures.
  - Intent: any future helper holding model memory is registered through an
    owned `Child` handle before allocation and included in aggregate footprint;
    unsupported/detached helpers are rejected. Current Gemma has no helper.
  - Verify: child-only breach, registration failure, normal exit vs query error,
    duplicate/reused identity, capacity and no orphan after self-kill. Mutate
    child inclusion and fail-closed behavior; tests must fail before restoring.
  - Depends on: T3. Commit: pending.

- [x] **T5 — Attach engine loading and inference to the guard lease.**
  - Files: engine Cargo dependency, `model.rs`, `generate.rs`.
  - Intent: arm before checkpoint work, store the lease last in `TextModel`,
    fail at load/forward/decode safe points, and release resources on model owner.
  - Verify: compile all engine tests; audit every public forward/generate path;
    check lease drop order and force-load behavior. Runtime model-path proof is
    reserved for the authorized Gemma trial and T9 fault proof.
  - Outcome: the production loader arms before GPU lock/checkpoint work, passes
    the same lease into the model, stores it last, and checks load, prefill,
    decode, hidden-state and generated-token safe points. Force-load retains the
    live cap. `cargo check -p kaplumba-engine`, test compilation (`--no-run`),
    `exposes_engine_name`, and rustfmt checks pass. Model-path behavior remains
    for the Gemma/T9 runs; no model was loaded for this task.
  - Depends on: T3. Commit: `dac38223` (`spec/model-memory-guard: T5 guard engine inference`).

- [x] **T6 — Integrate CLI guard status and exit reporting.**
  - Files: CLI startup/chat/serve/report and CLI/PTY tests.
  - Intent: ordinary CLI invocation starts the guard before model work and
    reports cap/abort outcome while preserving existing IO/signal behavior.
  - Verify: one-shot/chat/benchmark/serve, piped input, PTY, Ctrl-C, GPU busy
    75, distinct budget/monitor errors and normal output identity. No runtime
    option raises/disables the cap.
  - Outcome: one-shot generation already propagates engine guard errors through
    `main`; interactive chat now exits on a guard trip instead of prompting
    again. Session exposes the trip state without violating its model borrow.
    `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-cli`
    passed 25 tests. No model run occurred.
  - Depends on: T5. Commit: `a854e7ac` (`spec/model-memory-guard: T6 exit CLI on guard trip`).

- [x] **T7 — Integrate server model-owner failure/unload lifecycle.**
  - Files: server `worker.rs` and existing status/error bridges as required;
    focused server-worker tests.
  - Intent: the in-process monitor controls the containing server/model PID; abort queued
    and active model work, unload via its owner, expose failure/unloaded state,
    require explicit reload. No model/server RPC architecture rewrite.
  - Verify: owner-thread drops a guard-stopped executor while idle; active runs
    check after return, expose failure/unloaded state, and cannot accept another
    request. Run all server tests; Gemma server trip remains part of T9.
  - Outcome: owner loop checks guard state on a 50 ms receive timeout, after
    validation and after each run. Guard stop exits the owner loop, sets a clear
    reload-required error status, and drops the executor on its owner thread.
    Test confirmed executor Drop, error status and rejected submit. All 37
    server tests passed; no model was loaded.
  - Depends on: T5/T6. Commit: `74b371c8` (`spec/model-memory-guard: T7 unload server owner`).

- [x] **T8 — Audit all production model entrypoints.**
  - Files: engine `TextModel` constructors/loaders, CLI/server call sites,
    examples and future Qwen integration contract.
  - Intent: enforce fail-closed lease creation in the shared engine constructors
    so CLI, server, examples and force-load share one guard; preserve one GPU
    lock owner. Future Qwen loaders must take the same lease; no Qwen backend is
    implemented here.
  - Verify: repo-wide search for model constructors/load calls; all public
    `TextModel` constructors arm a lease, checkpoint loader arms before GPU lock,
    and only the guarded internal constructors accept a prestarted lease. Force
    admission remains independent. Engine/CLI/server compile/tests pass.
  - Outcome: audit found CLI, server, examples and tests all route through
    `TextModel::load_from_dir*`, `new`, or `from_metal_parts*`, each guarded.
    Checkpoint loader has one private constructor handoff with the same lease;
    no other Gemma loader exists. GPU lock stays inside the engine loader.
  - Depends on: T5-T7. Commit: `adb02011` (`spec/model-memory-guard: T8 audit loader entrypoints`).

- [ ] **T9 — Qualify enforcement and failure sensitivity end to end.**
  - Files: guard/engine subprocess integration tests and `evidence/faults/`.
  - Intent: prove the actual packaged route handles CPU/Metal and child-driven
    breaches, unavailable telemetry, stale samples, watchdog death, cleanup vs
    forced kill, and subsequent startup without a stale lock/orphan.
  - Verify: low-cap real processes and fake-clock boundaries; real-dispatch
    sabotage of metric source, child inclusion, abort delivery and kill path
    must fail with recorded messages. No coverage claim from a bypassed route.
  - Partial outcome (2026-10-23): hardened the synchronous initial sample so
    zero/invalid readings are rejected by the actual initial policy before the
    monitor starts; above-cap initial readings retain their distinct error.
    Added invalid, over-limit, and normal lease-drop tests. The serial guard
    package suite passed 23 tests. T9 remains open for packaged-path failure
    injection, stale telemetry/watchdog and child-registration coverage.
  - Depends on: T8. Commit: pending.

- [ ] **T10 — Measure monitor overhead and Gemma lifecycle.**
  - Files: bounded measurement harness, `evidence/performance/`, notes.
  - Intent: quantify cadence/staleness, recovery/kill latency, monitor
    footprint/CPU and non-tripping load/TTFT/prefill/decode cost. Then
    force-load Gemma with a very large context, exceed 18 GiB, and verify the
    active guard kills the model process.
  - Verify: interleaved controlled A/B where safe, raw traces, medians/spread,
    guard active on all runs, GPU queue/single model, lock recovery and no
    quality change. Record any system-pressure limitation; do not weaken guard.
  - Partial outcome (2026-10-23): after the user changed the repository GPU
    instruction to require force-load regardless of host memory, ran the
    guarded release CLI with `KAPLUMBA_FORCE_LOAD=1` and a 5,100-repeat prompt
    (173,400 bytes; near the 32,768-token context limit). Checkpoint verification
    hashed 20,074,492,107 payload bytes; model load completed in 38.116 s.
    The process later exited with signal 9 / shell status 137 during prefill.
    `vmmap -summary` shortly beforehand showed 17.4 GiB total resident; `ps`
    showed 15.6 GiB RSS. The CLI emitted no guard reason before termination and
    macOS unified logs had no matching process/memorystatus event, so this run
    does **not** prove whether the guard or OS killed it or that the sampled
    footprint exceeded 18 GiB. GPU lock was released. Host swap afterward was
    2,276 MiB. Keep T10 pending until a guarded model run records the guard's
    measured breach reason/value or an external sampler distinguishes OS kill.
  - Depends on: T9. Commit: pending.

- [ ] **T11 — Finish packaging, compatibility and implementation handoff.**
  - Files: required docs/package metadata, this spec/plan/ledger/notes and future
    `results.md`; no unrelated cleanup.
  - Intent: publish actual commands/status meanings, complete R1-R10 evidence,
    retain failures/limitations, remove temporary fixtures/worktrees and mark
    the Qwen implementation prerequisite satisfied only after acceptance.
  - Verify: relevant Gemma/CLI/server/GPU-lock regressions pass, monitor
    lifecycle works, open questions closed, no absolute peak guarantee or
    unobserved test-coverage claim. Every implementation task is committed.
  - Depends on: T10. Commit: pending.
