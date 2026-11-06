# Splash memory trim: where the bytes go and what can move

Source: `~/.kaplumba/dev/wt-packed/runtime`. Run: `~/.kaplumba/scratch/bogus0/za_1/status-after.json` (schema 7), `server.log`. Read-only; nothing built or run.
Unit: MiB = 1,048,576 B. "measured" = status field; "plan" = planner number; "inferred" = my reconciliation.

## 1. Resident memory

Decode (after run): `memory_actual.current_bytes` = 15,001,485,312 (14,306.5 MiB). Prefill peak `memory_actual.peak_bytes` = 16,989,650,944, and peak minus current is exactly `shared_prefill_bytes` 1,988,165,632. So prefill peak = decode resident + prefill arena.

| Category | Bytes | MiB | Source / status |
|---|---|---|---|
| Expert arena, 4,464 slots (93 per layer pool x 48) | 9,375,055,872 | 8,940.8 | measured `streamed_experts.arena_bytes`; pool `cache_pools[].arena_bytes` 202,407,936 each |
| Non-expert target weights | ~4,180,935,440 | ~3,987 | inferred: `memory_plan.model.memory.target_weights_bytes` 13,555,991,312 minus arena |
| Expert read staging | 220,200,960 | 210.0 | measured `streamed_experts.staging_bytes` (ExpertStore.cpp:435-455) |
| DFlash draft weights (resident) | 523,436,032 | 499.2 | plan `draft_weights_bytes` |
| Shared decode arena (8 rows x 4 lanes) | 292,707,336 | 279.1 | plan `shared_decode_bytes` |
| Lane state, ONE lane preallocated | 276,496,384 | 263.7 | plan `lane_state_bytes`; = `state.allocated_bytes` minus `state.bytes` |
| Published (replay) GDN state | 118,751,232 | 113.3 | measured `state.bytes`, `state.publications`=1 |
| KV allocated (1 extent = 256 pages) | 108,527,616 | 103.5 | measured `kv.allocated_bytes`, `kv.pages_allocated` |
| PLE row cache | 25,165,776 | 24.0 | measured `streamed_table.cache_bytes` (63,608 rows, 48,753 used) |
| Hot KV block cache | 0 | 0 | measured `kv_spill.block_cache.bytes`=0; plan floor 408,944,640 (390 MiB) |
| History staging | 0 | 0 | measured `kv_spill.history_stream.staging_bytes`=0; plan 34,078,720 |
| SSD state staging buffer | 118,751,232 | 113.3 | plan `state_staging_bytes`; allocated when SSD file opens (QwenState.cpp:262-266); not separately visible |
| Shared prefill arena (prefill only, released after prompt) | 1,988,165,632 | 1,896.1 | plan `shared_prefill_bytes`; `phase_memory.shared_prefill_release_reported_bytes` 1,290,518,528 (gap 0.70 GB unexplained) |
| Pipeline reserve | 268,435,456 | 256 | plan only (Model.hpp:639), not an allocation |
| Runtime overhead reserve | 536,870,912 | 512 | plan only (Model.hpp:640), not an allocation |
| Index runway | 6,291,456 | 6 | plan `kv_spill.index_runway_bytes` |

Reconciliation: decode categories above sum to 15,121,276,648 with expert staging, 14,901,075,688 without, vs 15,001,485,312 measured. At startup, `memory_audit.categorized_bytes` 14,994,661,144 matches the with-staging sum within 8 MB, so staging is probably resident. The status JSON has no per-category actuals; a precise split needs a per-category audit dump.

Governor: `memory_governor.limit_bytes` 18,750,000,000; `charged_bytes` 15,825,733,736; `headroom_bytes` 2,924,266,264. But `host_headroom_bytes` is only 385,990,656 and `memory_pressure` is "warning". Do not count the 2.9 GB as free.

## 2. Over-provisioned or planning-only items

- **Lanes.** `maximumBatchWidth=4` (Model.hpp:585) does not multiply lane state. The plan reserves one lane (`laneBytes()`, StateLayout.hpp:116-118), and `state.allocated_bytes` at startup equals one lane exactly. Lanes are not over-provisioned. The shared decode arena is the part sized for 4 lanes (RuntimeArenas.cpp:330; RuntimeArenas.hpp:459-465).
- **KV capacity at 262,144.** `--max-context 8192` does not shrink the window. `memory_plan.model.maximum_context_tokens` stays 262144, because `servedFor` only changes RoPE scaling (ModelDescriptor.mm:917-929; NativeArguments.cpp:218-224). `kv_capacity_bytes` 5.18 GiB and `kv_capacity_tokens` 409,600 are virtual budget. Actual KV at 8K is one extent = 108.5 MB, which is exactly 8,192 tokens at 423,936 B/page, so there is no rounding waste at 8K.
- **Hot block cache floor (390 MiB).** Reserved in the plan (MemoryPlan.cpp:155, floor via planSpill), but the cache allocates only on spill (KvBlockCache.cpp:162-166). Actual is 0. It stays in the plan only because `--max-cache-disk` is non-zero, which enables spill. Physical saving: 0.
- **Resident KV allowance (65,536 tokens).** kResidentAllowanceTokens (MemoryPlan.cpp:20) feeds allowance() (MemoryPlan.cpp:218-222). With `--expert-memory 9200M` (Size mode, NativeArguments.cpp:180), the expert arena is fixed, so the allowance costs only dynamic budget.
- **State staging (113 MiB).** Set aside whenever the disk quota holds a state (RuntimeResources.mm:692-700). Positional `MAX_CACHE_DISK_BYTES` = 0 turns it off (NativeArguments.cpp:139-141; server.log 05:10:10).
- **Shared prefill arena (1.99 GB).** Sized for kPrefillRows=2048 (RuntimeArenas.hpp:36; RuntimeArenas.cpp:17-107). Measured command size is 6 rows, not 7 (see section 4). Only chunk 0 of the four group chunks is ever used at 6 rows. Group tensors are x4 (RuntimeArenas.cpp:139-141; kPrefillGroupChunks=4 at RuntimeArenas.hpp:45, set at :86).
- **Decode arena.** Fixed at kDecodeRows=8 (RuntimeArenas.hpp:31) regardless of `--verify-rows`. Lane-scaled tensors use kLaneCount=4. Single-user traffic is all b1 (`scheduler.decode_batches_by_width.b1`=557).
- **Reserves.** 256 MiB pipeline and 512 MiB runtime overhead (Model.hpp:639-640) reduce only the dynamic budget. The live guard uses phys_footprint, which the status JSON does not report, so these cannot be calibrated from it.
- **PLE cache.** 24 MiB. Decode hit rate 0.34, p50 read 0.13 ms (`streamed_table.read_ms.p50`). Shrinking to 8 MiB saves 16 MiB; negligible.

## 3. Knobs

| Item | Knob (path:line) | Lossless? |
|---|---|---|
| Expert arena | `--expert-memory` (NativeArguments.cpp:180; Size mode in MemoryPlan.cpp resolve()) | Yes; the only lever that converts bytes to speed |
| Prefill chunks | kPrefillGroupChunks (RuntimeArenas.hpp:45); prefillChunks set at :86 | Yes at 6-row commands; slower SSD history reads only on spill paths |
| Prefill rows | kPrefillRows (RuntimeArenas.hpp:36; Model.hpp:594) | Probably not bit-exact (GDN chunking, tiling); A/B greedy required |
| Disk tier / state staging / hot cache | `MAX_CACHE_DISK_BYTES`=0 (NativeArguments.cpp:139-141); `--sparse-kv-memory` (NativeArguments.cpp:181-185; floor can't drop below) | Yes for output; loses SSD state reuse and spill beyond 4.8 GiB |
| Lanes | kLaneCount / maximumBatchWidth (Model.hpp:585) | Compile-time; not runtime-tunable |
| Reserves | Model.hpp:639-640 | Planner only; physical effect unknown until measured |
| PLE cache | `--ple-memory` (NativeArguments.cpp:178) | Yes |
| KV format | `--kv-format int8` (NativeArguments.cpp:147-149) | bf16 doubles KV (~+108 MB at 8K); see note below |
| GDN state | `--state-format fp32` (NativeArguments.cpp:151-153) | bf16 is lossy; excluded by AGENTS.md |

Note: `--kv-format int8` conflicts with AGENTS.md section 8 ("No KV cache quantization") unless a spec lifts it. Flagging only; not changing.

## 4. Corrections to the brief

- Rows per prefill command = 6, not 7. `Runtime::prefillGroupRows` (Runtime.cpp:3710-3725) computes min(4x2048, floor((minSlots-32)/expertsPerToken)). minSlots=93 (`cache_pools[].slots`), expertsPerToken=10 (Qwen4Exp.hpp:81). That gives floor(61/10)=6. Corroborated by `scheduler.prefill_batches`=22 = ceil(127/6).
- Expert economics: one 93-slot block = 193 MiB. One slot is 2.08 MiB per layer pool, so +1 slot in all 48 pools is ~99.6 MiB. +1 GB of experts is about +480 slots (+10.7%).
- Lane count: one lane is allocated, not four.
- Prefill: peak = decode resident + 1,988,165,632 exactly. The "1.29 GB released" figure is not the same quantity.

## 5. Ranked trims (bytes freed; speed only if converted to experts)

Rows-per-command thresholds: 7 rows needs minSlots>=102 (+9 slots/pool, about 0.9 GB of experts). 8 rows needs minSlots>=112 (+19 slots/pool, about 1.85 GiB).

1. **Size the prefill arena to the slot-limited rows** (not 2048). Frees up to ~1.9 GB at prefill peak (16.99 GB to ~15.1 GB). Zero at decode. Must derive size from prefillGroupRows at startup, since the cap moves with slot count. Risk: medium. Chunk geometry changes GDN chunk scan and attention tiling, so greedy outputs need bit-exact A/B. Estimate, not measured: most tensors scale linearly with rows.
2. **Prefill group chunks 4 to 1** (RuntimeArenas.hpp:45). Frees ~0.3-0.4 GB at prefill peak (estimate: ~54 MB + 10.5 MB x captured layers per chunk, times 3 unused). Lossless at 6-row commands. Risk: low. Keep `groupPages` (RuntimeResources.mm:763) in step.
3. **Disable the SSD tier for 8K serving** (`MAX_CACHE_DISK_BYTES`=0). Frees 113.3 MiB real (state staging), plus 390 MiB planner floor and 32.5 MiB staging. Risk: medium. Lose SSD state reuse and KV spill beyond 4.8 GiB. 8K fits in resident KV.
4. **Lane-scale the decode arena** (kLaneCount 4 to 1). Frees at most ~0.22 GB at decode (3/4 of the lane-scaled share; share not measured). Risk: medium-high. Compile-time change touching admission and lane kernels.
5. **Lower the reserves** (Model.hpp:639-640, 768 MiB). Frees 0 physical; 768 MiB of planner budget only. Risk: high. Measure phys_footprint first (`/usr/bin/time -l`, per AGENTS.md section 10.3).

What actually buys speed: raise `--expert-memory` by the freed bytes (Size mode). Only do so if `host_headroom_bytes` stays healthy under load. Right now it is 386 MB with pressure at "warning", so there is no safe room yet.

Not worth touching: KV at 8K (108 MB, exact extent); one lane (264 MiB, needed); PLE cache (16 MiB possible); draft (499 MiB, no knob found); expert staging (210 MiB, no knob found).
