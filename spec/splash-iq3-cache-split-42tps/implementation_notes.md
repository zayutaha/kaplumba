# Implementation notes — 40/4,376 layout-aware cache

Append-only. Parent: `../splash-iq3-sustained-42-47tps/`.

## 2026-11-03 — the split is the missing lever

- Replayed the paired 128-token trace at the **same** 13,188,000,000 B cache
  budget with different L1/L2 splits. Fixed 2.1 MB/slot proxy, T4 61.5/54.75,
  request-1 decode:

  | L1/L2 | Demand GB |
  |---|---:|
  | 60/3,400 (parent) | 14.729 |
  | 90/1,960 | 15.084 |
  | 80/2,440 | 15.030 |
  | 70/2,920 | 14.673 |
  | 55/3,640 | 14.874 |
  | 50/3,880 | 14.536 |
  | 45/4,120 | 14.097 |
  | 40/4,360 | **14.068** |
  | 35/4,600 | 14.272 |
  | 30/4,840 | 14.475 |
  | 20/5,320 | 14.202 |
  | 10/5,800 | 14.280 |
  | 0/6,280 | 14.200 |

- The exact layout-aware optimizer at L1=40, budget 13,187,235,840:
  - block-weighted 4,360 slots: arena 13,187,235,840 B, **15.020 GB**, 7,332 misses;
  - optimized 4,376 slots: arena 13,187,055,616 B, **13.960 GB**, 6,790 misses;
  - gain 1.059 GB / 7.05% vs block-weighted, in-sample.
  - allocation `[42, 778, 129, 1,435, 303, 1,225, 464]` vs
    `[91, 818, 91, 1,272, 272, 1,362, 454]`.
  - 42 budget at 4.8 GB/s: 14.63 GB / 128 outputs. 13.960 GB leaves 4.6%.
- Exact command:
  `ruby tools/iq3_layout_cache_optimizer.rb <trace> --byte-budget 13187235840 --l1-slots 40 --comparison-l2-slots 4360 --request 1 --phase decode`

## Memory arithmetic

From `enabled-a2-status-after.json` / the 128-token status:
`phys_footprint` 17,287,516,552; current arena 8,669,642,752; prefill release
assumed 1,988,165,632; cap 18,790,481,920.

```text
after = 17,287,516,552 - 1,988,165,632 + (13,187,055,616 - 8,669,642,752)
      = 19,816,763,784  -> 1,026,281,864 over cap
savings (staging 660,602,880 + lane 207,372,288 + state staging 118,751,232)
      = 986,726,400     -> 39,555,464 over cap
PLE cache 280,241,046 -> 16,777,216 saves 263,463,830 -> 223,908,366 under cap
```

The +200 MB max-context estimate is **not** added: the measured 17.287 GB run
already allocated 256 KV pages (8,192 tokens).

- Staging: `Places = max(2, min(512, kCycleRows * expertsPerToken))`,
  `kCycleRows = maximumBatchWidth(4) * targetVerifyRows(8) = 32`,
  `expertsPerToken = 10` -> 320 places; `880,803,840 / 320 = 2,752,512 B/place`.
  One lane -> 80 places -> 220,200,960 B.
- PLE: `per_layer_token_embd.weight` is 28,800,138,240 B; the cache is
  280,241,046 B; decode read 691,920 B, 5,632 rows, 7,688 cached, no evictions.
- Lane state: 276,496,384 / 4 = 69,124,096 B.

## T1 decision

`stagingOf()` is the single sizing source for `fixedBytes`, `minimumBytes`,
`capacityPlanOf`, `growthAllocationBytes`, `grow` and the constructor, so one
process-wide lane setting keeps plan and allocation consistent. The env is
read on each sizing call; it must not change while a store lives. The default
stays 4, so existing behavior is unchanged. The single-user profile sets 1.

## T1 implemented — Splash 8c4143d

- `SPLASH_EXPERT_STAGING_LANES` accepts 1..`ExecutionLimits::maximumBatchWidth`
  (4), default 4. `stagingOf()` multiplies it by `targetVerifyRows` (8) before
  the `experts` cap, so one lane stages 80 places instead of 320 on IQ3_S:
  **880,803,840 -> 220,200,960 B**.
- `stagingOf()` feeds `fixedBytesOf`, `minimumBytesOf`, `capacityPlanOf`,
  `growthAllocationBytes`, `grow` and the constructor, so the plan and the
  allocation cannot diverge.
- Test: `make -j12 BUILD=/private/tmp/splash-15-root-build
  test-expert-store-capacity-plan` -> `expert_store_capacity_plan_test: PASS`.
  Covers the default, the quarter-size one-lane plan, fixed/minimum byte
  consistency, and zero (0), above-width (5), and malformed (`two`) rejection.
- First test run failed because the fixture shape `{256, 16, 4, 512}` has only
  16 experts: both the 4-lane (32 rows x 4) and 1-lane (8 x 4) requests cap at
  16 places, so the staging cannot differ. Fixed by using a 512-expert shape
  `{256, 512, 4, 512}` for this test. Not a code failure.
- The env is read per sizing call, so a store must be created, grown and
  queried under one value. The engine must run at a batch width <= the value;
  the single-user profile sets both to 1.
- Next: T2 (`--ple-memory 16M`, config only), T3 (single-user lane state),
  then T4/T5 (global per-layout L2 + the checked-in 40/4,376 table).

## T4 implemented — Splash 2e9c744

- `SPLASH_EXPERT_SLOTS_BY_LAYOUT` is a comma-separated per-layout slot table
  for the **shared** per-layout pool (`SPLASH_EXPERT_ISOLATE_BLOCKS` off). It
  replaces the block-weighted binary search when set, validates each count
  against the layout's `[minSlots, blocks*experts]`, the per-pool buffer cap
  and the arena budget, and rejects isolated-block stores.
- Test PASS: exact 700-slot/arena plan on a 2-block, 512-expert fixture, whole
  budget use, zero/above-range/wrong-count/malformed, isolation rejection and
  over-budget rejection.
- **Critical ordering gap:** the table is read by the constructor's sizing call
  as well as growth. Loading with `--expert-memory 9.2G` and the 13.19 GB table
  throws `SPLASH_EXPERT_SLOTS_BY_LAYOUT needs ... but the arena budget holds ...`.
  The table is a **growth target**, so `capacityPlanOf` needs an `allowTable`
  flag: false from the constructor, true from `growthAllocationBytes`, `grow`
  and `planCapacity`. This is the immediate next code fix.
- Table order is **store layout order**, not the calculator's order. The store
  order from the status pools is `[9,9,2], [12,12,43], [12,12,2], [9,9,43],
  [7,7,2], [7,7,43], [1,1,2]`; the calculator order is `[1,1,2], [7,7,2],
  [7,7,43], [9,9,2], [9,9,43], [12,12,2], [12,12,43]`. The env table in store
  order is `1995,664,1825,423,1138,169,82` (sum 6,296 slots).
- Growth target: store `memoryBytes` = arena 13,187,055,616 + staging
  220,200,960 + tables/prediction ~1 MB = ~13.408 GB. The measured footprint
  after the T1/T2/T3 savings projects 18.566 GB, under the 18.75 GB decode cap
  and the 18.79 GB OS cap.

## T4b growth-only table — Splash dba8b11

- `capacityPlanOf(..., bool allowTable = true)`: the constructor passes false,
  `growthAllocationBytes`/`grow`/`planCapacity` use true. The 13.19 GB table no
  longer throws at a 9.2G load; it is a decode growth target. Focused test
  still PASS.
- **Blocking arithmetic:** `RuntimeResources::decodeExpertBudgetBytes()` adds
  only `kDecodePhaseBudgetBytes - breakdown.hardBudgetBytes` (18.75 - 17.996 =
  0.754 GB) to the load-time expert budget and the released prefill:
  `9.2 + 1.988 + 0.754 = 11.942 GB`. The table needs **13.408 GB**. The fixed
  savings (staging 0.661, PLE 0.263, lane 0.207, state 0.119) do not enter the
  formula, so growth is refused before the table can apply.
- Fix: compute the decode store budget as `kDecodePhaseBudgetBytes` minus the
  decode plan's non-expert fixed bytes (target weights/draft/KV/state/decode
  scratch/PLE/reserves), or add the measured fixed savings to the current
  formula. Then rebuild, run a 128-token screen, and only then the C0 run.
- No live run was attempted on the new `6163d300…` binary. The startup reserve
  gate and the growth budget are unresolved; **no 42 tok/s claim exists**.
  The honest status is: cache split and memory code implemented and unit-tested;
  the live growth path is blocked.

## Live attempt 2026-11-03 (this session)

Three separate blockers, found in this order by running the real binary. None
is a benchmark result.

1. **`--ple-memory` units.** The native CLI wants raw bytes, `auto` or `off`;
   it rejects `16M`. The Python server's `parse_ple_memory` also hands the
   native CLI a value it rejects, so use **25,165,824** (24 MiB). 16 MiB is
   below the table store's smallest store (18 MiB), so even the right unit
   fails at 16 MiB. See `server/serve_options.py:183`, `runtime/main.mm`.

2. **Force-load did not bypass OS pressure.** `requireStartupHeadroom`
   (`runtime/engine/RuntimeResources.mm:64`) threw whenever macOS reported
   `MemoryPressure::Critical`, even with `SPLASH_FORCE_LOAD=1`; it only lowered
   the byte reserve. The model therefore refused to load on a box holding
   Firefox (+WebKit) and ~3 GB of swap ("not enough free memory to start
   (4336 MiB reclaimable … system pressure critical)"). Fixed: the force path
   now skips the pressure *verdict* but keeps the byte reserve and the live
   18 GiB guard, which is what AGENTS.md §10.2.1 specifies. Built clean.

3. **The table is in the wrong unit, and the split it encodes cannot be
   expressed.** `pool.slots` is the **total** slots of a layout, and every
   streamed layout with more than one layout needs at least
   `minimumStreamedSlots` = 128 slots. The checked-in table
   `[42, 778, 129, 1,435, 303, 1,225, 464]` is **L2-only** (sum 4,376) and in
   the optimizer's layout order; fed to the code it fails at load:
   `SPLASH_EXPERT_SLOTS_BY_LAYOUT slot count is outside its layout's range`
   (42 < 128). The correct per-layout totals for the known-good 60/3,400
   distribution (`runtime/model/ExpertStore.cpp:437`) are
   `[131, 1178, 131, 1832, 392, 1962, 654]` = 6,280 slots = 13,187,235,840 B
   (the arena the T0.3 calculator verified).

4. **The two-tier gain is not implemented.** `ExpertStore.cpp` contains no
   `GlobalSlotPool`, no L2 counter and no demotion path (grep for
   `GlobalSlotPool|l2_` is empty). T4 only added the sizing table. So
   `pool.slots` changes the *total* arena, not an L1/L2 split, and the
   13.960 GB / 40-L1 demand cannot be reproduced by this binary at all. The
   7% demand reduction is still an offline optimizer number, and the arena at
   the same bytes is the 60/3,400 arena above.

Consequence: the live growth path is blocked on (4), not on the budget formula.
The formula fix (`decodeExpertBudgetBytes` = decode cap) is built and committed,
but it cannot make a missing cache tier exist.

Commands that work:

```sh
make -j12 BUILD=/private/tmp/splash-15-root-build
SPLASH_FORCE_LOAD=1 SPLASH_EXPERT_STAGING_LANES=1 \
SPLASH_EXPERT_SLOTS_BY_LAYOUT=131,1178,131,1832,392,1962,654 \
  /private/tmp/splash-15-root-build/splash serve-native \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  8192 auto --ple-memory 25165824 --expert-memory 9646899200
```

The 60/3,400 table above loads (its arena is the same 13.187 GB); it is the
15.020 GB demand profile, i.e. ~34 tok/s at 4.8 GB/s, not 42.

## The single-block layouts break the 40/4,376 assumption (decisive)

Splash `4136bcc` makes the error name the offending pool. Live output:

```
layout 5, slots 131, blocks 1, all 512, minimum 512
```

The table is indexed in **geometry order**, which is block order:
`[9,9,2]×14, [12,12,43]×5, [12,12,2]×15, [9,9,43]×3, [7,7,2]×9,
[7,7,43]×1, [1,1,2]×1` — not the layout-report order. More importantly,
`capacityPlanOf` sets `minSlots = minimumStreamedSlots(...)` and for a single
block that is `min(all=512, kCycleRows × expertsPerToken)` = **512**: a
one-block layout must hold **every** expert of its block. Neither
`[7,7,43]` nor `[1,1,2]` can be given 40 or 131 slots.

Consequences:

- The optimizer's 40-L1 assumption is invalid for those two layouts. Its
  13.960 GB demand is understated by roughly 1.6–1.9 GB (two pools that must
  be full instead of 40 slots), so the 42 budget of 14.63 GB does **not**
  close at that split.
- Any valid table is at least `[128,128,128,128,128,512,512]` = 1,664 slots on
  top of the fixed bytes; the two full layouts alone are 411.7 MB.
- This is independent of the missing L2 tier (item 4 above). Both must be
  fixed before a 40/4,376-style split is even expressible.

So the 42–47 target is **not reachable by configuration**. It needs (a) an
L2 demotion tier in `ExpertStore`, and (b) a re-run of the optimizer with the
single-block layouts pinned at 512, and (c) a memory plan that admits the
result. No 42 claim exists; the last measured native decode remains ~11 tok/s
at the 8.67 GB arena.

## Measured result 2026-11-03 — the premise is wrong

`evidence/t6-baseline-20261103/`. One server, one prompt, 128 outputs, three
identical requests, `tools/screen.rb`. Stock plan, T1 one-lane staging, PLE
24 MiB.

| | request 1 | request 2 | request 3 |
|---|---:|---:|---:|
| decode t/s | 9.53 | 9.54 | 9.47 |
| decode demand bytes | 30.22 GB | 29.90 GB | 28.93 GB |
| expert reads | 16,474 | 16,367 | 15,967 |
| host work | 10.29 s | 10.24 s | 10.11 s |

Arena 9.43 GB, 4,385 slots, hit rate 0.6998.

**The decode wall time is the GPU's.** Request 1: wall 13,897.5 ms, GPU
13,873.9 ms — 57 ms, 0.4%, outside the GPU. The 30 GB of reads are almost
entirely hidden behind compute. Warm requests change nothing: identical
routes, identical 29–30 GB, identical 9.5 t/s. There is no cross-request
cache warm-up to exploit.

Consequences, in order of certainty:

1. **A bigger expert cache cannot reach 42.** 42 t/s is 23.8 ms/token; the
   measured GPU is 108 ms/token. Even with a perfect cache the rate would be
   ~9.2 t/s. Cache bytes are not on the critical path for this workload.
2. **The offline hit-rate model is optimistic by ~20 points.** Measured hit
   rate is 70.0% at 4,385 slots (17.8% of the 24,576 experts). The 4,128-slot
   replay implied ~89% (11.99 GB / 128 outputs). That gap is what made 42 look
   reachable; it is not.
3. **The valid 13.185 GB table exists but would gain ~7% at most.** Sized
   with the 512-slot floor: `1298,916,1435,731,945,512,512` (6,349 slots,
   13,185,089,536 B). It is also not admissible: the governor has 2.874 GB of
   headroom and the growth needs 3.759 GB. So it is doubly moot.
4. **The A/B on staging lanes:** one lane 9.53 t/s vs four lanes 8.98 t/s at
   the same charged bytes. T1 is a 6% win, not a regression. Keep it.
5. `metrics.decode_tokens_per_second` is cumulative over the process and is
   therefore identical across requests; use the per-request wall/GPU delta.

The 42–47 goal is refuted by measurement, not by tuning. The next lever is
target-forward time: 108 ms/token for a 31B-class MoE at 3 bpw is ~4.5x the
compute floor implied by 42. That is a kernel/execution problem (verify width,
draft acceptance, per-block load serialization), not a cache problem.
