# Plan: model process memory guard

Status: revised implementation design. The host-memory admission forecast
remains separate; the live guard never consults it, and force-load cannot disable
the guard. The first external supervisor experiment failed its macOS signal test
with EPERM and was discarded; implementation follows the in-process design.

## Architecture and data flow

Run a monitor thread inside the model process. It independently samples the
current PID through `proc_pid_rusage`, latches an atomic abort state, and sends
SIGKILL to its own PID after the cleanup grace if usage remains over cap,
telemetry fails, or the owner does not confirm unload. This avoids external PID
lookup/signal races and macOS process-group signaling. The monitor owns no Metal
objects. A `GuardLease` is the last field of `TextModel`, so it drops only after
model fields have been released. During load, a separate load lease remains
active and allocation stages check cancellation.

```text
CLI/server/direct engine loader
  -> start monitor before checkpoint inspection, mappings or Metal allocation
     -> guarded loader -> model owner -> prefill/decode/chat/server

monitor thread: query own PID footprint -> policy state machine
  below cap: continue watching
  over cap / measurement failure: latch abort and notify model owner
    owner drops model fields and acknowledges unload
    grace expires without confirmed recovery: SIGKILL own process
```

The PID includes the complete CLI/server runtime sharing the model process; do
not attribute heap allocations to tensors or subtract a startup baseline. Any
future model-memory helper must be launched through a tracked `Child` owner and
included in aggregate sampling before allocation, otherwise launch is rejected.
Current Gemma inference uses no such helper. No RPC backend or external
supervisor executable is introduced.

## File/module touchpoints

All new paths below are proposals, not existing implementations.

| Path | Current behavior | Planned change |
|---|---|---|
| `crates/memory-guard/` | Sampler and pure policy committed | Add monitor runtime, lease, cancellation latch and self-kill dispatch |
| `crates/engine/src/lib.rs`, new `memory_guard.rs`, engine Cargo file | No live guard | Expose owner-thread stop/lease lifecycle |
| `crates/engine/src/model.rs` | GPU lock, inspection, host admission, then mapping/Metal | Require guard before inspection; cover load/error/unload safe points |
| `crates/engine/src/generate.rs`, `chat.rs` | Generation loops; chat supports cancellation callbacks | Merge guard abort with existing cancellation; stop chunk/token/round work |
| `crates/engine/src/weights.rs`, `gpu_cache.rs` | Allocations, mapping and cache growth | Audit long load/growth loops for bounded cancellation; keep resources owner-thread managed |
| `crates/engine/src/metrics.rs` | Reports resident-pages peak and external footprint note | Add clearly named guard readings; keep existing field meanings |
| `crates/cli/src/main.rs`, `chat.rs`, `serve.rs`, `report.rs` | Same process loads model | Surface guard abort/fatal exit while preserving terminal/signals/output |
| `crates/server/src/worker.rs` | Model lives on a non-Send owner thread | Abort/unload through that owner and mark failed/unloaded; no new chat UI |
| `crates/engine/src/admission.rs` | Host-memory forecast with force-load controls | Policy decision pending; no automatic removal; never bypass the new live cap |
| `crates/engine/src/gpu_lock.rs`, `scripts/gpuq` | Engine owns lock | Preserve ownership; verify self-kill releases the existing lock |
| Guard crate tests and small fixture binaries | Policy and sampler tests exist | CPU/Metal metric fixtures, monitor lifecycle and self-kill tests |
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
| Monitor steady memory target | <=32 MiB; included in model PID footprint |
| Owned-process registry capacity | 64 including model root; reject excess helpers |

Scheduling delay is measured, not hand-waved away by these constants. A stale
sample or excessive gap between complete samples moves the system to failure
handling; a fresh reading cannot erase an already missed monitoring deadline.
Tests use a fake clock for exact deadlines and
real subprocess traces for scheduling behavior. Report observed latency beyond
targets; revise implementation/deadlines with evidence before qualification.

## State machine and recovery

1. **Bootstrapping:** loader starts the monitor and obtains a valid current-PID
   sample before checkpoint inspection, mappings or Metal/model allocation. No
   model work is allowed before `Armed`.
2. **Armed:** monitor throughout load, loaded idle sessions, prefill, generation
   and unloading. Force-load and chat modes do not change the guard ceiling.
3. **Tripped:** first breach or telemetry/monitor failure latches reason/time
   atomically and rejects new work. Generation and load-stage safe points
   observe cancellation. The monitor does not depend on token-boundary progress
   to enforce the final deadline.
4. **Recovery:** continue sampling during the 500 ms grace. A lower reading
   alone does not restore service: require owner confirmation that model work
   stopped, model state was released and registered helpers shut down. At the
   grace deadline, take a valid current sample to decide whether recovery succeeded.
5. **Unloaded after trip:** if confirmed cleanup leaves usage <=cap, keep the
   app alive only where its existing lifecycle permits. Fail the interrupted
   request. An explicit reload starts a fresh guarded lifecycle after valid
   telemetry; no automatic retry. A one-shot CLI naturally returns failure.
6. **Forced stop:** if usage remains high, no valid sample/cleanup confirmation
   exists, or monitor operation fails, send SIGKILL to the monitor's own PID and
   report a memory-limit or monitor-failure result through bounded diagnostics.
7. **Normal exit:** drop the lease, stop the monitor thread and release any
   registered child handles. Monitor thread panic or unexpected exit latches a
   fail-closed state; inability to prove monitoring continues leads to process
   termination.

During initial bootstrap, a telemetry failure rejects loading immediately;
there is no model to unload. An essential child that exits is also an engine
failure if the backend requires it, even when guard bookkeeping can remove it.

## Ownership, signals and cancellation

- The monitor samples `getpid()` and never signals another process. Self-kill
  cannot target the invoking shell or a canary and has no PID lookup race.
- A future helper must be launched through a wrapper retaining its
  `std::process::Child` handle, registered before allocation, and included in
  aggregate sampling. Detached or unregistered model-memory helpers are
  unsupported.
- Preserve current controlling-terminal, Ctrl-C, output and exit behavior; the
  guard adds no process trampoline.
- Use the model-owner thread for Metal cleanup. Watchdog/control threads may
  set stop state; they may not destroy non-Send model/Metal objects directly.
- Graceful error reporting is best effort. Forced termination remains possible
  with a full log pipe, dead client, stuck GPU wait or ignored cancellation.

## Interfaces and diagnostic format

Interfaces are `GuardLease` (live attachment/lifecycle), `GuardStopReason`
(budget/metric/stale/monitor failure), `FootprintSample` and an owned-child
registry for any future model-memory helpers. Keep registration acknowledgements
and memory-trip state explicit.

Use bounded atomics/channels for abort, unload acknowledgement, monitor health
and lifecycle phase. Monitor thread failure is fail-closed; no environment flag
can disable the cap.

At start and on trip/exit, emit bounded structured records with protocol/build
identity, cap, phase, per-PID current bytes, sampled sum/peak, sample interval,
reason, abort/deadline/kill timestamps and final outcome. Do not include prompts
or model tensor data. Normal sampling updates bounded in-memory state without
per-poll disk writes. Preserve GPU-busy exit 75 and select distinct budget vs
monitor-failure reporting without confusing SIGKILL with normal completion.

No persistent runtime state is needed for authority. Future evidence lives under
`spec/model-memory-guard/evidence/`; source models remain untouched.

## Sequencing, risks and fallbacks

Complete telemetry and pure-policy work before lifecycle integration. Prove
small-process ownership/kill behavior before making the guard mandatory in
loaders. Prove CPU/Metal accounting before full model validation. Run a model
only through `scripts/gpuq status` and `scripts/gpuq try --`; the guard adds no
GPU lock. Keep the dedicated guard target separate from other workstreams.

| Risk | Required handling |
|---|---|
| Polling misses a short aggregate spike or large allocation jumps over cap | Disclose limitation, log observed overshoot/gaps; no absolute peak guarantee |
| Cross-process shared memory is charged twice | Keep conservative sum explicit; do not quietly add guessed deduplication |
| Metric does not reflect a Metal fixture as expected | Block implementation acceptance; validate OS/API semantics independently |
| Cancellation cannot complete during a GPU wait | Monitor escalates after grace; do not wait indefinitely for cleanup |
| Monitor thread exits or stalls | Latch fail-closed state; self-terminate if the owner cannot unload |
| Existing system admission still rejects before loading | Keep policies separate; use only the existing explicit force-load path for an authorized over-limit guard test |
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
