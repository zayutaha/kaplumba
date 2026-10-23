# Plan: model process memory guard

Status: proposed design; no product code, tests or benchmarks have been added or
run. The host-memory admission forecast remains a separate pre-load policy; the
live guard never consults it, and force-load cannot disable the guard.

## Architecture and data flow

Use a small Rust supervisor outside the model process. It owns the model child
and can enforce termination even if the inference thread is blocked. Prefer a
small new crate without Metal/engine dependencies so monitoring does not load
model code or consume a material part of the budget.

```text
existing CLI invocation / explicit engine-test wrapper
  -> Rust supervisor (no GPU lock, no model, bounded memory)
     -> model worker in its own verified process group
        -> guarded loader -> model owner -> prefill/decode/chat/server
        -> registered model helpers, in the same supervised group

supervisor: query current footprints -> checked sum -> policy state machine
  below cap: continue watching
  over cap / measurement failure: send latched abort + unload request
    recovery confirmed and current sum <= cap: model remains unloaded
    grace expired without recovery: SIGKILL owned model group, then reap
```

The supervisor's footprint is reported separately: it is the model's parent,
outside the user-selected model PID + children set. The model PID includes the
entire CLI/server runtime sharing that process; the plan does not attempt to
attribute individual heap allocations to tensors.

The CLI should bootstrap this supervision automatically so normal invocation
remains usable. Provide an explicit supervisor command for engine examples and
model-loading test binaries. Every production backend loader requires a valid
supervisor attachment before inspecting payloads or creating Metal/model state.
A worker marker/environment variable alone is insufficient attachment.

This design deliberately does not move server inference into a new RPC backend.
For `--serve`, supervise the existing containing server process; its complete
footprint counts. Normal server requests/status carry the existing model-owner
cancellation/unload result. A blocked owner still receives forced termination.

## File/module touchpoints

All new paths below are proposals, not existing implementations.

| Path | Current behavior | Planned change |
|---|---|---|
| `Cargo.toml`, `Cargo.lock` | Workspace has engine/kernel/CLI/server crates | Add a small Rust guard crate and package its executable |
| `crates/memory-guard/` (new) | Absent | OS sampler, bounded protocol, pure policy, supervisor and executable |
| `crates/engine/src/lib.rs`, new `memory_guard.rs`, engine Cargo file | No live guard | Attach to supervisor and expose model-owner stop/lease lifecycle |
| `crates/engine/src/model.rs` | GPU lock, inspection, host admission, then mapping/Metal | Require guard before inspection; cover load/error/unload safe points |
| `crates/engine/src/generate.rs`, `chat.rs` | Generation loops; chat supports cancellation callbacks | Merge guard abort with existing cancellation; stop chunk/token/round work |
| `crates/engine/src/weights.rs`, `gpu_cache.rs` | Allocations, mapping and cache growth | Audit long load/growth loops for bounded cancellation; keep resources owner-thread managed |
| `crates/engine/src/metrics.rs` | Reports resident-pages peak and external footprint note | Add clearly named guard readings; keep existing field meanings |
| `crates/cli/src/main.rs`, `chat.rs`, `serve.rs`, `report.rs` | Same process loads model; no watchdog | Bootstrap supervised worker, preserve terminal/signals/output and report guard failure |
| `crates/server/src/worker.rs` | Model lives on a non-Send owner thread | Abort/unload through that owner and mark failed/unloaded; no new chat UI |
| `crates/engine/src/admission.rs` | Host-memory forecast with force-load controls | Policy decision pending; no automatic removal; never bypass the new live cap |
| `crates/engine/src/gpu_lock.rs`, `scripts/gpuq` | Engine owns lock, wrapper reports/launches | Preserve ownership; verify supervisor exit/kill does not interfere |
| Guard crate tests and small fixture binaries | Absent | CPU/Metal metric fixtures, owned-child and watchdog lifecycle fault cases |
| `spec/model-memory-guard/evidence/` (future) | Absent | API identities, raw traces, mutation results and performance evidence |
| Future Qwen backend | Loader/forward not implemented | Require the same guard contract when added; no Qwen implementation in this spec |

Inspect the existing dirty tree before implementation and isolate work. The
current CLI/admission/model/server modifications belong to another workstream;
do not absorb, stage or revert them to implement this guard.

## Supported process telemetry

Use `libc::proc_pid_rusage` with the matching `libc::rusage_info_v4` and
`libc::RUSAGE_INFO_V4`; read `ri_phys_footprint` in bytes and record
`ri_proc_start_abstime` with PID as identity. Confirm semantics against the
installed SDK and OS before selecting this as the production implementation.
These declarations already exist in the locked `libc 0.2.189`; no handwritten
`task_vm_info_data_t` or raw offsets are needed.

Each complete sample holds per-PID current bytes, observed identity, sample
timestamps and a checked aggregate. Querying PIDs sequentially is not an atomic
process-tree snapshot. Preserve start/end time and sample age. Freeze the registry
revision for each sweep; reconcile concurrent registration/confirmed exit before
publishing a complete aggregate. A partial sweep cannot grant permission to run.
Identity changes, uncertain membership and overflow fail closed.

Keep a maximum of valid *sampled aggregate sums* for reporting. Per-PID lifetime
peaks are independent diagnostics; adding them would invent a concurrent peak.
Do not promise detection of all aggregate spikes between polls. Validate the
actual OS charging of touched anonymous and Metal buffers; do not use requested
allocation length as an exact expected footprint delta.

## Proposed timing and policy defaults

These are engineering proposals for this draft, not measured capabilities.

| Setting | Proposal |
|---|---:|
| Production ceiling | 19,327,352,832 bytes; cannot be raised |
| Normal sample cadence | 100 ms, monotonic clock |
| Maximum accepted age of a complete sample | 250 ms |
| Abort/unload recovery grace | 500 ms from first detected breach/error |
| Parent detects lost watchdog/control heartbeat | 500 ms |
| Supervisor steady memory target | <=32 MiB; report separately |
| Owned-process registry capacity | 64 including model root; reject excess helpers |

Scheduling delay is measured, not hand-waved away by these constants. A stale
sample or excessive gap between complete samples moves the system to failure
handling; a fresh reading cannot erase an already missed monitoring deadline.
Tests use a fake clock for exact deadlines and
real subprocess traces for scheduling behavior. Report observed latency beyond
targets; revise implementation/deadlines with evidence before qualification.

## State machine and recovery

1. **Bootstrapping:** supervisor spawns a parked worker, establishes a private
   inherited control channel, validates identities/group and obtains the first
   complete sample. No model work is allowed before `Armed`.
2. **Armed:** monitor throughout load, loaded idle sessions, prefill, generation
   and unloading. Force-load and chat modes do not change the guard ceiling.
3. **Tripped:** first breach or telemetry/protocol failure latches reason/time;
   reject new work and send `AbortAndUnload`. The worker uses a small control
   listener and atomic stop state so a blocked inference thread is not needed
   to notice supervisor death. The owner drains/drops resources at safe points.
4. **Recovery:** continue sampling during the 500 ms grace. A lower reading
   alone does not restore service: require owner confirmation that model work
   stopped, model state was released and owned helpers shut down. At the grace
   deadline, take a valid current sample to decide whether recovery succeeded.
5. **Unloaded after trip:** if confirmed cleanup leaves usage <=cap, keep the
   app alive only where its existing lifecycle permits. Fail the interrupted
   request. An explicit reload starts a fresh guarded lifecycle after valid
   telemetry; no automatic retry. A one-shot CLI naturally returns failure.
6. **Forced stop:** if usage remains high, no valid sample/cleanup confirmation
   exists, or IPC cannot complete, signal the owned model group with SIGKILL,
   verify exit, reap, and report a memory-limit or monitor-failure result.
7. **Normal exit:** finish child cleanup and stop the supervisor. On supervisor
   death, the worker's independent listener/liveness path terminates model work
   and its owned group; it must not keep inferring without enforcement.

During initial bootstrap, a telemetry failure rejects loading immediately;
there is no model to unload. An essential child that exits is also an engine
failure if the backend requires it, even when guard bookkeeping can remove it.

## Ownership, signals and cancellation

- Place the worker and its model helpers in a dedicated process group. Never
  signal the caller's shell group. Keep the root child unreaped until group
  cleanup is complete so its PID/group identity cannot be recycled during
  escalation. Verify this lifecycle against macOS process semantics in T3.
- Helpers inherit the controlled group, register before model allocations,
  and wait for acknowledgement. No detached/reparented model helpers or
  unregistered model subprocesses are supported. Cross-check group membership
  against the registry; unexpected membership stops execution.
- Normal child exit and `ESRCH` require positive exit/identity evidence. Do not
  turn an arbitrary inaccessible PID into a zero-byte sample. Do not discover
  ownership by a process-name search.
- Preserve controlling-terminal and Ctrl-C behavior for interactive chat. The
  supervisor forwards intended signals to the worker and propagates normal
  exit/busy status; it must never wait indefinitely for terminal/logging IPC.
- Use the model-owner thread for Metal cleanup. Watchdog/control threads may
  set stop state; they may not destroy non-Send model/Metal objects directly.
- Graceful error reporting is best effort. Forced termination remains possible
  with a full log pipe, dead client, stuck GPU wait or ignored cancellation.

## Interfaces and diagnostic format

Proposed interfaces are `GuardLease` (live attachment/lifecycle),
`GuardStopReason` (budget/metric/stale/protocol/watchdog failure),
`FootprintSample` and `OwnedProcessIdentity`. Keep protocol/version validation,
registration acknowledgements and memory-trip state explicit.

Use a bounded private channel carrying `Arm`, `RegisterChild`, `ModelPhase`,
`AbortAndUnload`, `Unloaded`, `Reload`, and heartbeat/termination messages.
Validate message lengths, versions, identities and lifecycle order. Do not trust
an environment flag, user-supplied PID or arbitrary executable on `PATH` as proof
of a supervisor. Packaging must resolve a matching shipped helper binary.

At start and on trip/exit, emit bounded structured records with protocol/build
identity, cap, phase, per-PID current bytes, sampled sum/peak, sample interval,
reason, abort/deadline/kill timestamps and final outcome. Do not include prompts
or model tensor data. Normal sampling updates bounded in-memory state without
per-poll disk writes. Preserve GPU-busy exit 75; propose distinct supervisor exit
codes 86 (budget) and 87 (monitor unavailable/failed), validated before use.

No persistent runtime state is needed for authority. Future evidence lives under
`spec/model-memory-guard/evidence/`; source models remain untouched.

## Sequencing, risks and fallbacks

Complete telemetry and pure-policy work before lifecycle integration. Prove
small-process ownership/kill behavior before making the guard mandatory in
loaders. Prove CPU/Metal accounting before full model validation. Run a model
only through `scripts/gpuq status` and `scripts/gpuq try --`; the supervisor adds
no GPU lock. Use a separate worktree/target for later implementation.

| Risk | Required handling |
|---|---|
| Polling misses a short aggregate spike or large allocation jumps over cap | Disclose limitation, log observed overshoot/gaps; no absolute peak guarantee |
| Cross-process shared memory is charged twice | Keep conservative sum explicit; do not quietly add guessed deduplication |
| Metric does not reflect a Metal fixture as expected | Block implementation acceptance; validate OS/API semantics independently |
| Cancellation cannot complete during a GPU wait | Supervisor escalates after grace; do not wait indefinitely for cleanup |
| PID/group signalling could reach an unrelated process | Block kill-path acceptance until ownership/reaping/group proof passes |
| Watchdog dies or cannot be shipped/resolved | Fail closed; no model execution without enforcement |
| Existing system admission still rejects before loading | Keep policies separate; use only the existing explicit force-load path for an authorized over-limit guard test |
| Supervisor changes chat terminal or signal behavior | Preserve and verify PTY/interrupt cases before normal CLI integration ships |
| Shared CLI/server/model process crosses cap | Count the full process; no guessed subtraction of app overhead |

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 fixed budget | T2, T9 |
| R2 supported metric | T0, T1, T9 |
| R3 owned processes | T3, T4, T9 |
| R4 lifecycle/independence | T3, T5-T9 |
| R5 abort/reclaim | T2, T5, T7, T9 |
| R6 enforced termination | T2-T4, T9 |
| R7 fail closed | T1-T5, T8-T9 |
| R8 cost/deadlines | T2-T4, T10 |
| R9 diagnostics/status | T4, T6-T7, T10 |
| R10 compatibility/proof | T0, T6-T11 |
