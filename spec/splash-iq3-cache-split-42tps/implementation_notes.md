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
