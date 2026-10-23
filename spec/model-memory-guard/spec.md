# Model process memory guard

Status: draft, 2026-10-23. This delivery contains specifications only.
Implementation and runtime validation are pending. This guard is to precede
further Qwen backend implementation and model runs.

## Goal

Continuously monitor memory charged to the model process and its model-owned
children on this macOS M4 Pro. If their combined measured footprint exceeds
18 GiB, abort the active load/generation, release model resources, and terminate
the model process tree if it remains over the limit. Stop model execution when
reliable measurement is unavailable. The guard's decisions depend on the model
processes' usage, regardless of how much memory macOS and unrelated apps consume.

## Confirmed choices

- Budget: 18 GiB = **19,327,352,832 bytes**, continuing the agreed binary units.
- Account for the model PID **plus model-owned children**.
- On a breach: **abort generation, then exit if still over the limit**.
- On measurement failure: **fail closed and stop model execution**.
- Current authorization: **draft the spec only; no product code**.

## Memory definition and limits of enforcement

The model PID is the process containing the backend. Count its complete
OS-reported `phys_footprint`, including allocator, tokenizer, KV, scratch and
Metal memory charged to that PID. Add the current `phys_footprint` of every
model-owned helper/descendant. Do not subtract a startup baseline or estimate
which allocations belong to individual tensors. If server code shares the
model PID, its allocations necessarily count too.

Model-owned means an explicitly registered process running inference or holding
model state/weights on the backend's behalf. The browser downloading weights,
shell, other agents, and unrelated apps are outside the set. The proposed
supervisor is a parent of the model PID, performs no inference, and is reported
separately. It must have a small, bounded working set.

The sum is a conservative sum of per-process charges, not a deduplicated account
of shared physical pages. Do not add file sizes, virtual mappings, global page
cache, swap totals, or host-memory reserves to it. OS bookkeeping determines
which clean file-backed pages are charged; this guard does not make a guarantee
about all physical memory used by the machine.

A polling watchdog reacts after observing a breach. It cannot prevent a large
allocation from briefly exceeding 18 GiB or promise that every short aggregate
spike will be sampled. Its contract is continuous sampling, prompt cancellation,
and forced termination when recovery fails. An absolute never-exceed guarantee
would require a separate allocation-control design and is not claimed here.

## Non-goals / restrictions

1. No Qwen implementation, weight conversion/download, model execution, or
   product changes in this documentation delivery.
2. No host `top`/`vm_stat`/free-memory/swap threshold in the new guard's decision.
   Resolving the existing host admission policy is the open question below.
3. No `ru_maxrss`, virtual size, `MTLDevice.currentAllocatedSize`, or tensor-size
   estimate as a substitute for process footprint. No guessed `task_info`
   layouts, raw field offsets, or unsupported OS-memory-limit changes.
4. No quality reduction, KV quantization, pruning, automatic context reduction,
   sampler changes, or other inference shortcuts to recover from a breach.
5. No shell-wide or system-wide kill, process-name matching, deleting model
   files, cancelling an unrelated download, or signalling a recycled PID.
6. No automatic retry/reload/resume after a memory trip. Partial output is
   reported as aborted, never as a completed reply.
7. No bypass through chat mode, force-load, direct engine calls, benchmark mode,
   or a runtime setting that raises/disables the 18 GiB ceiling.
8. No duplicate GPU lock owner. The engine remains the sole lock owner;
   the watchdog must not load a model or acquire `gpu.lock`.

## Requirements

1. **R1 — Fixed process budget.** Trip when the checked sum of current model
   footprints is strictly greater than 19,327,352,832 bytes. Equality alone
   does not trip. Guard tests may use a lower cap; no setting may raise it.
2. **R2 — Correct live metric.** Use supported macOS per-process footprint
   reporting with the queried PID and identity recorded. Validate API layout,
   units, return status and accounting for CPU and Metal allocations. Preserve
   distinctions between current usage, sampled aggregate maximum and per-PID
   lifetime peaks; lifetime peaks must not be summed as a concurrent total.
3. **R3 — Complete owned-process set.** Register helpers before they allocate
   model memory, include descendants, and track process identity through exit.
   Missing registration, aggregate overflow or unresolved identity is an error,
   not a zero-byte observation. Model helpers may not escape the supervised set.
4. **R4 — Independent continuous monitoring.** Arm before checkpoint inspection,
   mappings or Metal/model allocation. Continue through load, prefill, decode,
   idle loaded sessions, cancellation, unloading and partial-load cleanup.
   Monitoring and escalation cannot depend on the inference thread reaching a
   token boundary. Cover current Gemma production loaders and require the same
   attachment from the future Qwen backend without implementing Qwen here.
5. **R5 — Abort and reclaim.** The first breach latches an abort, rejects new
   model work, and requests cancellation/unload on the model owner. Drain/drop
   resources safely where possible. Clear memory-trip status only through an
   explicit fresh model load after cleanup; do not resume the interrupted work.
6. **R6 — Enforce termination.** After the bounded recovery grace, kill the
   model process and its owned children if usage is still over the cap, a valid
   recovery sample is unavailable, or cleanup/control cannot be confirmed.
   Ignore neither a blocked owner nor an ignored cancellation. If cleanup is
   confirmed and usage is within budget, the containing app may stay alive with
   the model unloaded; the request still fails with a memory-limit reason.
7. **R7 — Fail closed.** A failed initial metric/identity/monitor handshake
   prevents model loading. A later unreadable/stale sample, protocol failure,
   or watchdog death stops model execution and escalates if necessary. Positive
   proof that a process exited is handled as lifecycle completion, not silently
   treating an arbitrary read failure as zero usage.
8. **R8 — Bounded cost and deadlines.** Use monotonic deadlines, bounded IPC,
   bounded records and no per-token shell commands or log writes. Proposed
   timing values are in the plan. Report actual sample gaps, cancellation and
   termination latency; do not claim hard realtime behavior from macOS.
9. **R9 — Observable outcome.** Report effective cap, PID identities, current
   per-PID/aggregate readings, sampled aggregate peak, breach/error reason,
   timestamps and cleanup/kill outcome. Preserve exit 75 for GPU busy. A guard
   termination must remain distinguishable from normal completion and user
   cancellation, including when the worker receives SIGKILL.
10. **R10 — Compatibility and verification.** Preserve CLI/chat/server signal,
    terminal, output and GPU-lock behavior on non-tripping runs. Validate
    telemetry, child attribution, cancellation, forced kill, watchdog failure,
    restart and no-orphan behavior with small controlled processes before any
    full model trial. Record actual-path mutation failures before claiming test
    coverage. Existing Gemma/Qwen quality contracts remain binding.

## Acceptance criteria

- Boundary fixtures demonstrate below/equal/above cap, checked addition,
  deterministic first breach, and unchanged decisions when only unrelated host
  usage changes. Injected readings/clock errors exercise the real policy.
- Independent macOS CPU and Metal allocation fixtures validate footprint units
  and direction against the OS. For one PID, compare the API lifetime peak with
  `/usr/bin/time -l` `peak memory footprint`; never compare aggregate usage to
  `time`'s root-only result. No 18 GiB allocation is required to test enforcement.
- A small, lower-cap supervised process is observed below the cap, then crosses
  it through touched allocations. Cooperative cleanup aborts its work; refusal
  to clean up causes forced termination. Repeat with an owned child creating
  the breach and with a blocked root. All owned processes are gone after a kill.
- A transient over-limit sample still aborts the request even if the next sample
  is lower. Recovery requires confirmed model unload; it never resumes the reply.
  Unsampled spikes are reported as a limitation, not claimed as prevented.
- Initial read failure refuses load. Mid-run metric failure, child-registration
  failure and watchdog death stop execution. Normal child exit is diagnosed
  separately. Broken/blocked stderr cannot prevent an enforced termination.
- Process-group/identity controls never signal the shell, an unrelated canary,
  another model job, or a replacement process with a reused numeric PID.
- Grace and sampling targets pass under representative load with raw monotonic
  traces. Quantify sample overhead and representative non-tripping TTFT,
  prefill and decode A/B results; unexplained material regression stays open.
- Only one model is ever loaded in model validation, using `scripts/gpuq status`
  and `scripts/gpuq try --`. Normal and forced exits release the engine's lock;
  subsequent loading is possible without stale watchdogs or owned children.
- This draft is complete when all four documents exist, map requirements to
  tasks and clearly distinguish proposals from evidence. Feature acceptance
  remains pending until the future implementation checklist passes.

## Open questions

1. Does the user intend to replace the existing host-memory admission check, or
   add this guard alongside it? This draft defines the new guard independently
   and does not authorize removing the existing admission policy. The policy
   must be settled before implementation touches admission behavior.

## Primary references

- [Apple: current and peak process footprint](https://developer.apple.com/videos/play/wwdc2022/10106/?time=427):
  `proc_pid_rusage` and process footprint fields.
- [Apple: rusage_info_v4](https://developer.apple.com/documentation/kernel/rusage_info_v4):
  current footprint, process identity/timing and lifetime peak fields.
- Repository constraints and prior incorrect metrics: [AGENTS.md](../../AGENTS.md),
  section 10.3; [metrics.rs](../../crates/engine/src/metrics.rs).
