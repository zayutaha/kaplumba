# T0.3a — Memory accounting source pre-audit

Date: 2026-11-02. Scope: read-only review of Splash source at
`/private/tmp/splash-s2-integrated`, HEAD
`a26a4184a91ebd3d992ebe801f81039880fc3086`, plus already committed status and
footprint receipts. No model was loaded and no code was changed.

## Finding

The prior 0.924 GB “reclaim” sum is not a set of three releasable buffers.
`pipelineReserveBytes` and `runtimeOverheadReserveBytes` are accounting bounds
for unclassified allocations. They are not physical allocations owned by a
runtime object and cannot be freed. The remaining 0.119 GB state staging is a
real buffer, but the file-backed Qwen state path writes through it. No safe
release/recreate path is established. Therefore the old 0.55/0.75/0.95 GB
reclaim targets are **unproven**, and the former “fits inside the reserves”
claims are withdrawn.

## Source evidence

| Item | Source | What the code does |
|---|---|---|
| Pipeline/runtime reserves | `runtime/engine/MemoryPlan.cpp:458-471` | Adds the reserve constants to `fixedRuntimeBytes()` as planned budget. |
| Reserve semantics | `runtime/engine/MemoryAudit.cpp:59-64,137-165` | Uses their sum as a bound for unclassified backend/device allocations and for the backend-peak check; it does not release corresponding buffers. |
| State staging allocation | `runtime/model/QwenState.cpp:261-265` | Allocates `qwen-state-staging` when a state file is configured. |
| State staging use | `runtime/model/QwenState.cpp:191-212` | Copies live state spans into staging and submits the file write. It is live operational storage, not currently a free reserve. |
| Qwen prefill/decode scratch | `runtime/model/Qwen4Steps.cpp:176-185,210-212` | Allocates both buffers in the constructor; `allocatedBytes()` reports their sizes. No release/restore method is present. |
| Shared prefill arena | `runtime/model/RuntimeArenas.hpp:219-259` | Owns a persistent `base_`, creates views, and initializes RoPE frequencies and counters. There is no release/restore API; restoring it requires reinitializing contents and rebuilding valid views. |
| Runtime memory report | `runtime/model/Runtime.cpp:3823-3826` | Reports `prefillArena->bytes() + target.prefill` and decode bytes from logical sizes. A future release must update this reporting. |
| Expert store stats | `runtime/model/ExpertStore.cpp:2173-2174` | Reports physical arena and staging sizes independently. |
| Target weight accounting | `runtime/model/QwenTargetLoader.hpp:195-205`; `runtime/model/ModelFactory.hpp:72-78`; `runtime/engine/RuntimeResources.mm:927-940,1347` | Measures allocation delta around target loading, including the streamed expert store. Do not add the store arena/staging a second time to `target_weights_bytes`. |

## Existing matched-profile evidence

Receipt directory:
`spec/splash-iq3-expert-prefetch-50tps/evidence/t73af2-prefetch-admission-20261102/`.

The 9,200 MiB `enabled-a2-status-after.json` reports
`streamed_experts.arena_bytes = 8,669,642,752`, `staging_bytes = 880,803,840`,
`target_weights_bytes = 13,511,181,072`, `shared_prefill_bytes =
1,988,165,632`, and `state_staging_bytes = 118,751,232`. Matching direct
`/usr/bin/time -l` receipts are in `enabled-a1-footprint.txt` and
`enabled-a2-footprint.txt`: 17,287,516,552 B and 17,287,336,328 B. Use the
larger value, 17,287,516,552 B, for this first-order projection. The 10,500 MiB
refusal is recorded in
`spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3n-refusal-recapture-20261102/report.md`:
fixed runtime 18,563,768,088 B, hard budget 17,995,923,456 B, and refusal
before Ready with a 952,868,632 B deficit.

The same status snapshot reports `fixed_runtime_bytes = 17,272,004,376`,
`minimum_dynamic_bytes = 385,024,000`, `hard_budget_bytes = 17,995,923,456`,
and `memory_actual` allocated/current/peak values of 16,937,912,088 /
16,944,136,192 / 16,944,136,192 B. These are engine/backend accounting fields;
the OS `phys_footprint` above remains the acceptance metric.

## First-order arena-delta projection

This projection replaces only the measured current expert arena with the
logical 2.1 MB/slot target proxy, subtracts the entire 1,988,165,632 B prefill
allocation as if release succeeded, and leaves all other footprint components
(including expert staging) unchanged. It is not an exact layout allocation or
a live max-context measurement.

| Profile | Logical slots | Target arena proxy | Delta from measured current arena | Footprint after assumed prefill release | Over 17.5 GiB OS cap |
|---|---:|---:|---:|---:|---:|
| 60/3,400 | 6,280 | 13.188 GB | +4.518 GB | 19.818 GB | +1.027 GB |
| 60/3,500 | 6,380 | 13.398 GB | +4.728 GB | 20.028 GB | +1.237 GB |
| 60/3,584 | 6,464 | 13.574 GB | +4.904 GB | 20.204 GB | +1.413 GB |

The OS cap is 17.5 GiB = 18,790,481,920 B. Adding the earlier 0.2 GB
max-context KV/state estimate (still unmeasured) raises the projected excess to
about 1.227, 1.437 and 1.613 GB respectively. These are before any speculative
or other new buffers. The target arena proxy must be replaced by exact
`minimumBytesOf`/`arenaBytes` layout-aware totals, and max-context KV/state must
be measured.

This calculation uses the same-profile measured process footprint and arena
delta to avoid double-counting `target_weights_bytes`. It assumes every other
allocation is unchanged. Any proposed memory saving must identify an actual
owned allocation, prove its lifetime/use, and appear in a measured
`phys_footprint` delta. Budget reserves cannot close the projected gap.

## Prefill lifetime constraint

The 1.988 GB shared prefill allocation is real, but current classes retain it
for the lifetime of the runtime. A persistent chat/WebUI runtime needs prefill
again for later prompts. Any release design must restore or recreate its
buffers, reinitialize RoPE/counters/zeros, recreate valid views, update memory
reporting, and be safe with no in-flight GPU work. The 1.988 GB is not counted
as reclaimed until that lifecycle is implemented and measured.

## T0.3 status and next evidence

This source audit is complete as T0.3a. It **does not complete T0.3**. T0.3b
must calculate exact per-layout cache bytes, identify physical allocations that
can actually be released or reused, and measure max-context prefill/decode
`phys_footprint` with the candidate profile. Current evidence does not support
memory feasibility for 42 or 47 at the proposed 3,400–3,584 L2 capacities; the
profiles are likely over the OS cap unless approximately 1.0–1.6 GB of real
savings are found beyond the assumed prefill release. No memory claim is
accepted from this projection alone.

## T0.3b follow-up — exact arena and savings result

The source-geometry calculation and physical-savings inventory are complete in
[`layout-report.md`](layout-report.md). The calculator reproduces the current
arena and reports exact provisional 60/3,400, 60/3,500 and 60/3,584 arenas.
No currently identified safe allocation release closes the projected gap, so
the T0.3b memory gate is **negative**. Live max-context `phys_footprint` has not
been measured: no cache profile is approved to load, and the external SSD is
still absent. A smaller cache profile or a verified physical-allocation change
must be replayed before memory-dependent runtime work proceeds.
