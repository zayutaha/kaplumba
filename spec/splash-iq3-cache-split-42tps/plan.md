# Plan: 40/4,376 layout-aware cache at 42 tok/s

## Architecture

One arena per expert layout, as today. Within each layout, slots are split into
two policy tiers:

- **L1**: 40 slots per block, reserved for that block's hottest experts.
- **L2**: a global pool per layout, 4,376 slots total, assigned by the
  demand-weighted table `[42, 778, 129, 1,435, 303, 1,225, 464]`.

The block kernel already addresses an expert through the block's slot table
(`runtime/ops/MoE.cpp`, `moe_expert_slab.h`). An L1 eviction demotes the slot
to L2 in place; an L2 hit claims the resident slot; only a true miss reads
staging and GPU-repacks. No payload copy on a hit.

The allocation is a **static per-layout table**, not a per-request policy. It
is computed offline from the paired trace by
`tools/iq3_layout_cache_optimizer.rb` and checked into the profile.

## Data flow

```text
router -> per-block L1 lookup -> global L2 (layout pool) lookup
       -> hit: bind slot table entry, no copy
       -> miss: read SSD into staging -> GPU repack into the layout arena
```

L1 eviction publishes the slot to the layout's L2 LRU. L2 eviction frees the
slot. The slot map is per block; the arena is per layout.

## Memory plan

The arena stays 13,187,055,616 B. The fixed allocations shrink:

| Constant | Current source | Profile |
|---|---|---|
| Staging places | `kCycleRows = 4 * 8 = 32` -> 320 places | 1 lane -> 80 places |
| Lane state | `kLaneCount = 4` | 1 |
| PLE cache | `--ple-memory auto` (280 MB) | `--ple-memory 16M` |
| State staging | 118,751,232 | lazily allocated / chunked |

The staging change is the first code task. `stagingOf()` is the single source
for `fixedBytes`, `minimumBytes`, `capacityPlanOf`, `growth`, and the
constructor, so one switch keeps plan and allocation consistent.

## Touchpoints

| Path | Current | Change |
|---|---|---|
| `runtime/model/ExpertStore.cpp` | `stagingOf` uses `kCycleRows` | `SPLASH_EXPERT_STAGING_LANES` (1..4), default 4; validate and use for places |
| `runtime/model/ExpertStore.hpp` | capacity plan fields | expose staging lanes in stats if needed |
| `runtime/model/ExpertBlockPolicy.hpp` | isolation switch | keep; L1 slot count is a new policy input |
| `runtime/model/GlobalSlotPool.hpp` | metadata pool (T1.1a) | use for L1/L2 tiers |
| `runtime/model/ExpertProtectionPolicy.hpp` | selector (T1.3a) | optional protected set |
| `runtime/engine/RuntimeResources.mm` | expert-memory plan | pass the 40/4,376 profile; PLE 16M |
| `runtime/model/RuntimeArenas` | lane arrays | single-user width |
| `server/*` | launch flags | profile defaults |
| `tools/iq3_layout_cache_optimizer.rb` | offline search | emit the checked-in table |

## Sequencing

1. **T1 staging lanes** (this spec's first commit): env opt-in, default 4,
   focused capacity/store tests, fail-first.
2. **T2 PLE cache**: launch profile with `--ple-memory 16M`; record the actual
   `streamed_table_bytes` and memory-plan delta. No code if the flag suffices.
3. **T3 lane state**: single-user width 1 (or staging-only), tests.
4. **T4 global per-layout L2**: integrate `GlobalSlotPool` into `ExpertStore`
   with the 40-slot L1 reservation and 4,376 L2 slots; copy counter zero test.
5. **T5 per-layout table**: feed `[42, ...]` into the capacity planner; exact
   arena and replay check.
6. **T6** 128-token native screen; **T7** 1,024-token C0; **T8** acceptance.

## Risks and fallbacks

- **In-sample allocation.** The 7.05% gain is from one trace. Fallback: keep
  block-weighted at 40/4,360 (15.020 GB) and report 42 as byte-blocked; or
  capture a longer trace first.
- **Staging lanes vs engine batch width.** The store cannot see the engine
  config. The env is opt-in; the profile must run width 1. A mismatch should
  throw in the decode load path, not under-stage silently. Fallback: keep 4.
- **Overlap.** 13.960 GB at 4.8 GB/s is 2.908 s vs a 3.048 s target; 4.8%
  overhead. If the scheduler exposes more, 42 misses even though bytes fit.
  Fallback: demand-only reads and later-layer read-ahead.
- **Memory.** The projection lands within ~40 MB of the cap before the PLE
  saving; the PLE saving gives ~230 MB. Live `phys_footprint` is the gate.

## Requirement mapping

R1 -> T4, T5. R2 -> T5, T6. R3 -> T1, T2, T3. R4 -> T4/T5 fail-first. R5 -> T7,
T8. Acceptance 6 -> prefetch policy in T6.
