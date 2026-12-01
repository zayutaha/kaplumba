# JOB-C report: slimmable KV extents (spec/inkling-kv-half-32k, T5b, research.md R5 Design #2 steps 1 and 3)

Worktree: `/Users/zayaantaha/.kaplumba/work/kvhalf-b` (branch `kvhalf-extents`, base 3becb28).
Nothing committed or staged. Build dir: `/Users/zayaantaha/.kaplumba/work/kvhalf-c-build`.
No model loaded, no server, no gpujob. Metal compiler absent, so only CPU test binaries were built and run.

## 1. Diff summary

| File | Change |
|---|---|
| `runtime/ops/PagedKv.hpp` | New `kSlimmableAllocationExtentTargetBytes = 24 MiB`. New `Layout::slimmableBFloat16()` (`format == BFloat16 && slimmable()`), `Layout::allocationTargetBytes()` (24 MiB for slimmable BF16, else the unchanged 128 MiB), `Layout::minimumAllocationBytes()` (3/4 of target for slimmable BF16, else 1/2 as before). `minimumExtentPages`, `maximumExtentPages` (1.5x target) and `extentPagesFor` (distance tie-break) now read those helpers. Non-slimmable layouts compute exactly the same integers as before. |
| `dev/tests/engine/q8_paged_kv_test.cc` | New `testSlimmableBFloat16Extents()` (Inkling's 3..6 bounds, pool 1000 -> 4, leftover-minimal sweep over 0..5000 pages, 64 KiB region offsets for every extent size, Int8 Inkling / Flint Int8 / unwindowed BF16 unchanged). Added `#include <string>`. |
| `dev/tests/engine/engine_memory_plan_test.cpp` | New `testInklingPlansSmallExtents()`: Inkling BF16 planned on M6 (Q2 stand-in) and M5 Max (Q4 stand-in) at lanes 1 and 2; asserts 6 MiB / 1 MiB pages and extent in 3..6 with whole-page bytes. |
| `dev/tests/engine/family_values_golden.txt` | 4 lines changed: the `kv bf16` page/extents and extent-pages lines of **Flint** (22..62 -> 6..10) and **Inkling-2-Mini** (11..32 -> 3..6). All other lines, including every Qwen line, are byte-identical. |

`runtime/engine/MemoryPlan.cpp` is **not** changed. Every extent size it uses (`extentPagesFor`, `minimumExtentPages`, `kvPagesWithin`, `kvPagesBytes`, `minimumRequiredBytes`) reads through `kv::Layout`, so the header change reaches the plan with no edit there.
`Cache.cpp`, `KvCache.*`, `RuntimeResources.mm`, `WriteBehind.*` untouched (runway trim left to the other worker).
No Metal shader, `KvExtent.h` ABI, or `SplashKvLayer` change.

## 2. Chosen extent and why

- Target 24 MiB = 4 Inkling Full pages (6 MiB each; Slim 1 MiB). Allowed range: min 3 pages (18 MiB), max 6 pages (36 MiB), alignment 1 page.
- Why 3..6 and not a fixed 4: `extentPagesFor` (existing rule, unchanged) picks the extent in range that leaves the fewest pages of the pool unused, ties to the one nearest the target. A pool of 1000 pages takes 4; a pool of 1002 takes 3 (leftover 0, nearer target than 6). Unused pool pages are not allocated, so this costs no bytes.
- Why min 3, not the formula's 2: a 2-page extent is 12 MiB, and each extent costs an allocation and release (`PagedKv.hpp` comment at line ~112). Min 3 keeps 18 MiB as the floor.
- Why the slimmable target is not 128 MiB: at 128 MiB an Inkling extent is 21 Full pages (126 MiB), and an extent is charged whole.
- Planner probe (temporary print, reverted): with the stand-in weights, Inkling BF16 picks **extent 4** on M6 and on M5 Max at lanes 1 and 2 (`cap 1821 pages` M6, `cap 2997` M5 Max). The stand-in weights are not Inkling's, and lanes 1 and 2 gave identical plans because the stand-in does not reproduce the lane-dependent shared-decode bytes. **The real Studio pick must be read from the coordinator's `/status` (`kv_extent_pages`) run.** Expected 3..6.

## 3. Every consumer of extentPages checked (path:line)

Limits a smaller extent could hit, and the result for 3..6 pages:

- **Page-index bits.** `SPLASH_KV_PAGE_INDEX_BITS 14` (`runtime/metal/abi/KvExtent.h:24-25`). Enforced at `runtime/ops/PageStorage.cpp:27-31` (extentPages <= 16383). Max used 6, with 2-bit indices. OK.
- **Extent address alignment.** `PageStorage.cpp:101` throws if `gpuAddress & SPLASH_KV_PAGE_INDEX_MASK`. Extents are Metal buffers (page aligned), and 4 MiB and 24 MiB sizes keep that. Runtime check, not assumed. OK.
- **Region alignment (64 KiB).** `splash_kv_offset` (`KvExtent.h:80-89`): region of layer l = `l * E * 2 * 65536`, always a multiple of 64 KiB for any E, because BF16 `dataBytesPerLayerPage` = 64 KiB and the index is absent. Checked for every E in 3..6, every layer and all four tensors in the new q8 test. OK.
- **Alignment units.** `Layout::extentAlignmentPages()` (`PagedKv.hpp` ~l.286-296) = 1 for Inkling BF16. `PageStorage.cpp:27` requires `extentPages % alignment == 0`. OK.
- **Runway.** `ExecutionLimits::runwayPages(E, lanes)` (`runtime/model/Model.hpp:689-693`) rounds 64 pages up to whole extents: 64 at E=4, 66 at E=3, 65 at E=5, 66 at E=6 (72 at E=18 today). Callers: `Runtime.cpp:855` (`requireRunway`), `Runtime.cpp:4460` (`page >= runwayPages` check), `KvPool.cpp:21-31` (ctor allocates runway extents), `RuntimeResources.mm:1279`. All take the actual extent, so they stay consistent. Runway floor at 64 is unchanged.
- **minimumRequiredBytes.** `MemoryPlan.cpp:176` uses `runwayPages(minimumExtentPages(), lanes)`: Inkling now 3 pages, runway 66, same as the old min 11 (runway 66). No change in the minimum-required floor.
- **Pool extent count.** `RuntimeResources.mm:1273-1277`: Slim idExtentBytes = 4 * 1 MiB, `poolExtents = hardBudget / 4 MiB ~ 4,300` -> `~17,200` page ids, far under `uint32` (`numeric_limits<uint32_t>::max()/E`, line 1277). OK. Pool metadata grows: `KvPool::extents_` and `PageStorage::extents_` are vectors, no fixed cap.
- **Plan kv pages in whole extents.** `MemoryPlan.cpp:184-185, 195-199, 202-210, 460-466`: capacity rounded to whole extents, so unused-page slack shrinks.
- **Cache walks.** `Cache.cpp:672-682` (growthNeed/growthPages), `:719` and `:753` (Shortfall extent), `:1031` (freePageCount >= extent), `:1063-1072` (completedExtents / landing), `:1104`, `:1148` (`page / extentPages` pinning). All are integer arithmetic valid for any E >= 1. Smaller E means less Full memory is pinned per extent.
- **EngineMemory.cpp:1023, 1211.** Release sizing rounds to `extent` pages; generic.
- **Host page reclaim.** `KvPool.cpp:227, 381-382, 557, 563`: bytes per extent = `E * bytesPerPage(form)`; accounting exact.
- **Metal kernels.** `kv_extent.h:18` (index mask), `attention_sequence.h:33` (`extent_pages > 0`), `kv_path_commit.h:65`, `kv_stage.metal:29-31`: take E as a uint32 parameter; no compile-time bound below 16383.
- **Path commit.** `Runtime.cpp:3021` passes `kvPages.extentPages()` to `addKvPathCommit` (`Inkling2LoopTarget.hpp:70`). Generic.
- **Residency reach (not a correctness limit, a cost).** `MetalBackend.mm:2540-2575` (`setTableReach`) records one reached range per extent a table touches. At 32k that is 257 extents (25 Full + 232 Slim) instead of 58 (6 + 52). Each command makes resident only what its tables reach, so per-token residency work and per-extent allocation/release both grow. **Not measured here; a tg/s and TTFT A/B is required.**
- **KvBlockCache.cpp:32, 93; KvHistoryStream.cpp:33, 74-78; StreamedMemoryPlan.cpp:31-34, 123, 270; RuntimeResources.mm:441, 772, 1322, 1329.** Spill-only (`!spillable()` throws / gated). Inkling is not spillable, so these are not on its path. `StreamedMemoryPlan.cpp:270` (`kvPagesBytes(..., extentPagesFor(budget))`) is generic.
- **Persistent cache namespace.** `RuntimeResources.mm:534-560` does not include the extent size, so Inkling's namespace hashes are unchanged (golden shows the same `namespace` lines). Caches are not emptied.
- **Metal-only tests that read extents (NOT run, no Metal compiler):** `dev/tests/engine/inkling2_target_test.mm:197` (uses `maximumExtentPages()`; now 6, pageCount rounds to whole extents, should hold), `model_runtime_oracle_test.mm:7264` (`budgetPages` max with `minimumExtentPages()`, now 3; budget is already >= 64+16*lanes, so no change), `runtime_resources_test.mm:147`, `kv_page_tier_test.mm`, `q8_page_storage_test.mm`, `paged_attention_plan_test.mm`, `attention_*` fixtures. Coordinator should run `test-engine-metal` subset for Inkling (`inkling2-target`) on the GPU box.

## 4. Test commands and results

Build (both before and after):
```
make BUILD=/Users/zayaantaha/.kaplumba/work/kvhalf-c-build <27 CPU test binaries listed in kvhalf-c-targets.txt>  -j8
```
Binary list: engine-memory-plan kv-page-cache engine-cache cache-property elastic-kv-pool engine-sim memory-audit model-execution-plans kv-slot-format kv-page-tier-host q8-paged-kv family-values model-configuration engine runtime-status fake-memory command-limits execution-plans memory-governor memory-ledger persistent-cache slot-recycler verify-budget draft-context-plan model-boundary ragged-scheduler weight-residency.

Run (from the worktree): `$B/engine-tests/<name>`; family-values with `dev/tests/engine/family_values_golden.txt`; runtime-status with `status_golden.json status_variants_golden.jsonl`; model-configuration with `dev/tests/fixtures/model-configs`.

| Binary | Before | After |
|---|---|---|
| engine-memory-plan | pass | pass (includes new testInklingPlansSmallExtents) |
| kv-page-cache | pass | pass |
| engine-cache | pass | pass |
| cache-property | pass | pass |
| elastic-kv-pool | pass | pass |
| engine-sim | 8/8 | 8/8 |
| memory-audit | pass | pass |
| model-execution-plans | pass | pass |
| kv-slot-format | pass | pass |
| kv-page-tier-host | pass | pass |
| q8-paged-kv | ok | ok (includes new testSlimmableBFloat16Extents) |
| family-values | match | match (golden regenerated, 4 lines) |
| model-configuration | pass | pass |
| engine | 489/0 | 489/0 |
| runtime-status | pass | pass |
| fake-memory | 11/0 | 11/0 |
| command-limits | pass | pass |
| execution-plans | PASS | PASS |
| memory-governor | pass | pass |
| memory-ledger | 87/0 | 87/0 |
| persistent-cache | pass | pass |
| slot-recycler | PASS | PASS |
| verify-budget | PASS | PASS |
| draft-context-plan | pass | pass |
| model-boundary | pass | pass |
| ragged-scheduler | 63/0 | 63/0 |
| weight-residency | 6/0 | 6/0 |

Pre-existing failures: **none**. All 27 passed before the change. Logs: `/Users/zayaantaha/.kaplumba/work/kvhalf-c-logs/before/` and `.../after/`.

Note: `make test-engine-cpu` was not used (it fails on the missing Metal compiler per the coordinator's note); the per-binary list above is what the target runs, minus the Metal-only pieces.

## 5. Sabotage (each new check broken once, then reverted)

Sources restored from copies and verified byte-identical (`cmp`). Binaries were deleted before each rebuild, because make does not relink test binaries on header-only edits (first sabotage pass gave stale results, which were discarded).

| # | Sabotage | Caught by | Message observed |
|---|---|---|---|
| S1 | `slimmableBFloat16()` returns `false` | q8 test: compile error, `q8_paged_kv_test.cc:128` static_assert `inkling.slimmableBFloat16()` (no runtime message, the static assert fires first). Plan test: runtime | `elastic memory plan tests failed: Inkling-2-Mini at 1 lane(s) on the M6 24 GB: its extent is 20 pages, not 3 to 6` |
| S2 | slimmable target = 128 MiB | q8: `q8_paged_kv_test failed: Inkling-2-Mini's pool does not aim at the 24 MiB slimmable target`. Plan: same as S1 | plan: `its extent is 20 pages, not 3 to 6` |
| S3 | slimmable minimum = half target (2 pages) | q8 | `q8_paged_kv_test failed: Inkling-2-Mini's extents are not 3 to 6 Full pages (18 to 36 MiB)`. Plan test passes (chosen extent still in 3..6; the minimum alone does not change the pick) |
| S4 | chosen extent 4 -> 5 | q8 | `q8_paged_kv_test failed: a 1000-page pool of Inkling-2-Mini's did not take 4-page extents`. Plan passes |
| S5 | Inkling BF16 alignment doubled to 2 pages | q8 | `q8_paged_kv_test failed: Inkling-2-Mini's BF16 extents are not whole pages`. Plan passes |
| S6 | every layout takes the slimmable target | q8: stops at existing `q8_paged_kv_test.cc:27` static_assert (`bf16.minimumExtentPages() == 32`), so the new Int8/unwindowed checks were not reached at runtime. Plan test: existing check | plan: `the BF16 fixture's smallest extent changed` |

Caveats: S6 shows the new unchanged-layout checks are only reachable once the older static asserts pass; they did not fire by themselves. The 64 KiB region-offset loop in the q8 test has no sabotage of its own. Changing `kExtentRegionAlignmentBytes` fails a compile-time static_assert first, so that loop's runtime message was not observed. Plan-test sabotages S3-S5 are not caught by the plan test, by design: it checks range, not the exact pick.

## 6. Expected KV change at 32k (active = `kv.active_bytes`, per research R2 formula)

Formula per form: `ceil(pages / E) * E * page_bytes` (Full 6 MiB, Slim 1 MiB). Reproduces the recorded baselines exactly: 1,584 MiB (32k sample, 99 Full + 927 Slim, E=18) and 1,314 MiB (T1 base2, 39 Full + 982 Slim, E=18).

| Case | Old (E at lanes 2 / lanes 1) | New E=3 | New E=4 | New E=5 | New E=6 | Ideal (no slack) |
|---|---|---|---|---|---|---|
| 32k sample, 1,026 pages | 1,584 (E=18) / 1,550 (E=25) | 1,521 | **1,528** | 1,530 | 1,542 | 1,521 |
| T1 base2, 1,021 pages | 1,314 (E=18) / 1,300 (E=25) | 1,218 | **1,224** | 1,225 | 1,236 | 1,216 |

Expected at E=4 (the target): active at 32k **1,584 -> 1,528 MiB (-56 MiB, -3.5%)** at lanes 2, and 1,550 -> 1,528 (-22 MiB) at lanes 1. T1: 1,314 -> 1,224 (-90 MiB, -6.8%) at lanes 2 and 1,300 -> 1,224 (-76 MiB) at lanes 1. The whole range E=3..6 gives 1,521-1,542 at 32k. Slack falls from 63 MiB to 7 MiB.

Allocated (`kv.allocated_bytes`), estimate only: the old 1,710 MiB = active 1,584 + 126 MiB of empty extents, which is one empty Full extent (108) plus one empty Slim extent (18). With 4-page extents an empty Full extent is 24 MiB and a Slim one 4 MiB, so the empty part should shrink to roughly 28 MiB. Expected allocated ~1,530-1,560 MiB at 32k (-150 to -180 MiB). This is derived, not measured.

Not included here: the runway trim (other worker's Cache.cpp job), which would release the remaining empty extent.

## 7. Side effects and open questions for the coordinator

1. **Flint BF16 also changes.** Flint is slimmable and BF16 (`kv bf16 page 3211264`, alignment 2). Its extents go 22..62 -> 6..10 pages (3 MiB Full pages, so 18-30 MiB extents). The task scoped the change to slimmable BF16 layouts "such as Inkling", so I applied the rule generally. If Flint must stay byte-identical, gate on `alignment == 1` or on the Inkling window mask. Tell me which and I will change it. The golden diff shows exactly these two families.
2. **Chosen extent at the real Studio launch** is unverified (see section 2). Expect 3..6; read `kv_extent_pages` from `/status`.
3. **Performance risk:** more extents per table and per pool allocation (section 3, residency reach). Needs an A/B on decode tg/s and TTFT, interleaved (AGENTS §10.2 #5).
4. **Metal tests** listed above were not built or run.

## 8. Files (absolute paths)

- `/Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/ops/PagedKv.hpp`
- `/Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/q8_paged_kv_test.cc` (new test at l.124)
- `/Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_memory_plan_test.cpp` (new test at l.566)
- `/Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/family_values_golden.txt`
- Logs: `/Users/zayaantaha/.kaplumba/work/kvhalf-c-logs/before/`, `/Users/zayaantaha/.kaplumba/work/kvhalf-c-logs/after/`, `/Users/zayaantaha/.kaplumba/work/kvhalf-c-sabotage3.log`
