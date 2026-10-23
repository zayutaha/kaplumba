# Tasks: model process memory guard

The D0 request was documentation only. The user has now authorized
implementation and Gemma 31B validation. The new guard is additive to the
existing host-memory admission check; force-load cannot bypass the live cap.
Every task below is future implementation work until checked and committed.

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

- [ ] **T3 — Establish supervisor and process-group ownership.**
  - Files: proposed supervisor executable/bootstrap, process ownership module,
    small sleeping/allocating fixture binaries and lifecycle tests.
  - Intent: supervisor owns a parked model child in a dedicated group; validate
    identity before releasing bootstrap; keep root unreaped through cleanup.
  - Verify: normal exit, failed exec/bootstrap, parent/worker crash, spawn race,
    correct group identity, no signal to shell/unrelated canary, no PID/group
    reuse kill. Verify ownership before enabling any escalation path.
  - Depends on: T1/T2. Commit: pending.

- [ ] **T4 — Add bounded control, child registration and escalation.**
  - Files: proposed `protocol.rs`, supervisor loop/control listener, owned-helper
    registry, subprocess fault fixtures and tests.
  - Intent: private versioned attachment, acknowledged helper registration,
    sampled sums, independent abort/unload and SIGKILL deadline, worker response
    to supervisor death, safe group cleanup and bounded diagnostics.
  - Verify: oversized/stale/malformed messages, wrong identity, child-only
    breach, registry capacity, unregistered/escaped child, child exit vs failed
    query, ignored abort, blocked root, full log pipe, watchdog death and no
    orphans. Mutate child accounting, fail-closed and kill dispatch branches;
    each test must fail before restoration. Use small lower-cap processes.
  - Depends on: T3. Commit: pending.

- [ ] **T5 — Add engine guard leases and model-owner cancellation hooks.**
  - Files: proposed engine `memory_guard.rs`, `lib.rs`; model/load/unload,
    generation/chat and allocation-loop touchpoints; focused fixture tests.
  - Intent: attach typed guard state and owner-thread stop/unload callbacks;
    preserve safe Metal ownership and partial-load cleanup. This preparatory
    step does not yet make every old caller require the wrapper.
  - Verify: load-stage failure/abort, prefill/decode/idle/reset/unload boundaries,
    no cleanup on monitor thread, cancellation merge, partial resources and
    model state released before `Unloaded`. Record this stage as partial only.
  - Depends on: T4. Commit: pending.

- [ ] **T6 — Integrate automatic CLI supervision and exit reporting.**
  - Files: CLI startup/chat/serve/report, guard binary packaging/resolution,
    narrow metrics additions and CLI/PTY tests.
  - Intent: ordinary CLI invocation starts the guard before model work, carries
    stdin/stdout/stderr and signals correctly, and reports cap/abort outcome.
  - Verify: one-shot/chat/benchmark/serve launch, piped input, interactive PTY,
    Ctrl-C, signal forwarding, child signal status, missing/mismatched helper,
    failed handshake, GPU busy 75, distinct budget/monitor errors and normal
    output identity. No runtime option raises/disables the cap.
  - Depends on: T5. Commit: pending.

- [ ] **T7 — Integrate server model-owner failure/unload lifecycle.**
  - Files: server `worker.rs` and existing status/error bridges as required;
    focused server-worker tests.
  - Intent: supervisor controls the containing server/model PID; abort queued
    and active model work, unload via its owner, expose failure/unloaded state,
    require explicit reload. No model/server RPC architecture rewrite.
  - Verify: load, active run, loaded idle, slow client, cancel/reset, blocked
    owner, over-limit parent app, successful cleanup, stale control and reload;
    partial output remains an aborted run. Non-tripping server behavior passes.
  - Depends on: T5/T6. Commit: pending.

- [ ] **T8 — Require the guard at every production model entrypoint.**
  - Files: engine loader gates, CLI/server startup as needed, model-loading
    example/test launchers and future-backend integration documentation.
  - Intent: fail closed before checkpoint/Metal work without valid attachment;
    force-load/chat cannot bypass it; preserve one lock owner. Gate future Qwen
    integration on the same interface without implementing Qwen here.
  - Verify: all inventoried entrypoints, direct loader call, fabricated worker
    environment, force-load paths and examples; absent guard never maps model
    payload. Update launchers before committing the mandatory gate.
  - Depends on: T6/T7. Commit: pending.

- [ ] **T9 — Qualify enforcement and failure sensitivity end to end.**
  - Files: guard/engine subprocess integration tests and `evidence/faults/`.
  - Intent: prove the actual packaged route handles CPU/Metal and child-driven
    breaches, unavailable telemetry, stale samples, watchdog death, cleanup vs
    forced kill, and subsequent startup without a stale lock/orphan.
  - Verify: low-cap real processes and fake-clock boundaries; real-dispatch
    sabotage of metric source, child inclusion, abort delivery and kill path
    must fail with recorded messages. No coverage claim from a bypassed route.
  - Depends on: T8. Commit: pending.

- [ ] **T10 — Measure watchdog overhead and one-model lifecycle.**
  - Files: bounded measurement harness, `evidence/performance/`, notes.
  - Intent: quantify cadence/staleness, recovery/kill latency, supervisor
    footprint/CPU/IPC and non-tripping load/TTFT/prefill/decode cost. Validate
    one Gemma model lifecycle without deliberately allocating 18+ GiB.
  - Verify: interleaved controlled A/B where safe, raw traces, medians/spread,
    guard active on shipped runs, GPU queue/single model, lock recovery and no
    quality change. Diagnostic A may use an explicitly isolated test build;
    no production bypass ships. Resolve material regressions before acceptance.
  - Depends on: T9. Commit: pending.

- [ ] **T11 — Finish packaging, compatibility and implementation handoff.**
  - Files: required docs/package metadata, this spec/plan/ledger/notes and future
    `results.md`; no unrelated cleanup.
  - Intent: publish actual commands/status meanings, complete R1-R10 evidence,
    retain failures/limitations, remove temporary fixtures/worktrees and mark
    the Qwen implementation prerequisite satisfied only after acceptance.
  - Verify: relevant Gemma/CLI/server/GPU-lock regressions pass, installed helper
    discovery works, open questions closed, no absolute peak guarantee or
    unobserved test-coverage claim. Every implementation task is committed.
  - Depends on: T10. Commit: pending.
