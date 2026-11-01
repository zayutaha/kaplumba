# Read-only audit: per-block expert slot geometry

Date: 2026-11-01

## Scope and snapshot

Audited `/private/tmp/splash-s2-candidate` at `5ceb4533eb3b6519ee349e46b28a4f8cc0f4e00c` (base `87bd915`). It was clean at inspection. Read the reported `/private/tmp/iq3-s2-candidate-screen-7000/server.log` and source only. No edits, builds, tests, model loads, or GPU work were performed.

## Finding

The 64-slot pool is below the load's possible live routed-expert union when `--verify-rows all` executes the physical eight-row target graph. It is a sizing-floor inconsistency, not evidence that speculation somehow routes more than the graph can ask for.

Relevant facts:

- The failing single-request server trace has one active lane and `--verify-rows all`, so its physical row count is 8 and its per-block route union is bounded by `8 * 10 = 80` (Qwen3.8-Flash-Next has 10 routed experts per token, `runtime/model/Qwen4Exp.hpp:81`). Important broader limit: `ExecutionLimits::maximumBatchWidth` is 4 and `targetVerifyRows` is 8 (`runtime/model/Model.hpp:584,600`), hence `kCycleRows` is 32 (`ExpertStore.cpp:231`), not 8. The serving scheduler may admit multiple lanes; Bootstrap’s isolate-mode width 1 applies only to startup warmup and explicitly is not a serving concurrency limit (`runtime/engine/Bootstrap.mm:213-218`). Therefore 80 slots is safe only if the runtime also caps active routed lanes at one for this configuration. Without that cap, the structural maximum is 4 * 8 * 10 = 320 distinct experts per block.
- `MoeShape::routesPerToken()` adds shared slices, but `ExpertStore::Impl::route()` filters IDs `>= shape.experts` (`ExpertStore.cpp:786`), so the shared expert is not an extra routed-expert slot. Actual distinct routed expert identities per block are bounded by `8 * 10 = 80`; duplicates across rows are deduplicated by `routedIn[expert] == serial`.
- The candidate log says `--verify-rows all`, 3,072 slots for 24,576 experts = 48 isolated block pools × 64 slots, and 6,151 MiB arena payload. The load failed after two emitted tokens with `leased=64 total_slots=64` (`server.log:8, 14-18`). `load=35425` is the route serial/load ID, not a 35,425-expert demand: `route()` increments `serial` then passes it to `SlotRecycler::claim` (`ExpertStore.cpp:763-765, 874`). The failure means it encountered another distinct miss while all 64 slots had active leases/no evictable victim. The exception does not report the exact route-union cardinality; it proves the live union exceeded capacity 64.
- With 8 actual verifier rows, the current verification can need up to 80 expert slots for one block at once. The selected experts are all execution demand even if a later proposal is rejected.

## Why construction accepts 64

`SPLASH_EXPERT_ISOLATE_BLOCKS=1` makes one pool per block (`ExpertStore.cpp:2077-2096`). Both the advertised minimum and allocator then impose a hard-coded 64-slot per-block floor:

- `minimumBytesOf()` uses `64 * g.blocks[layout]` under isolation (`ExpertStore.cpp:374-388`). This is why 5,500 MiB is rejected at the reported 6,992 MiB minimum but 7,000 MiB is accepted.
- `slotsAt()` repeats `minSlots = 64` under isolation (`ExpertStore.cpp:2057-2067`). Its binary-search share cannot add one slot to every isolated pool with the remaining ~8 MiB, so the result remains exactly 64 slots/block.

This is inconsistent with the existing non-isolated `minimumStreamedSlots()` helper, which computes `max(kCycleRows*10, 128)` (bounded by expert count) and therefore 320 at the current compile-time maximum (`ExpertStore.cpp:359-370`). The nearby comment says “8 * 10 = 80,” which is stale relative to `kCycleRows=32`. Isolation bypasses the helper and substitutes 64. For the observed single-lane request, the correct route bound is 80; for the runtime’s unconstrained four-lane serving bound it is 320.

`Runtime::prefillGroupRows()` is a separate prefill guard: at 64 slots it subtracts 32 and caps prefill chunks at `floor(32/10)=3` rows (`Runtime.cpp:3402-3417`). That does not constrain decode's configured all-row verification width and cannot prevent the observed decode failure.

## Leases versus speculative/retired slots

The evidence points to actual same-block route cardinality as the primary problem, not an extra 16 speculative or retired-slot pins. `route()` leases each unique resident route and claims/leases each unique miss. It releases candidate reservations after the authoritative route has acquired its own leases and before sorted misses claim slots (`ExpertStore.cpp:841-844`). A wrong prefetch candidate that is not routed therefore does not remain as an extra permanent lease during miss allocation. The route job intentionally holds leases over the computation so weights cannot be evicted while the GPU consumes them.

Thus 80 is the safe structural slot count for one active lane with eight verifier rows and top-10 routing. A particular trace may use fewer unique experts; the log only establishes >64 for this failing route, not exactly 80. It is not a safe bound for four concurrent lanes; that needs 320 unless serving concurrency is explicitly clamped or the actual route capacity is reserved otherwise. If the implementation retained additional independent same-pool leases in another lifetime, the test should expose that separately, but no such extra candidate lease explains this route path.

## Rough memory for 80 slots/block including fixed scratch

The current log gives 6,151 MiB for 3,072 slots (64 × 48). Scaling the per-block arena payload to 80 slots gives approximately:

`6,151 MiB × (80 / 64) = 7,689 MiB` of arena payload.

The reported minimum is 6,992 MiB, about 841 MiB above the logged arena payload for fixed staging, tables, job/control/prediction allocations (`fixedBytesOf`, `ExpertStore.cpp:351-357`). Keeping that fixed allocation gives an estimated 80-slot total minimum of:

`6,992 MiB + (7,689 - 6,151) MiB ≈ 8,530 MiB` (about 8.33 GiB).

This is a sizing estimate from rounded log output. The exact threshold must come from `fixedBytesOf + sum(arenaBytes(layout_i, 80))`; per-plane `alignWeightOffset` means the final result may differ slightly. Recompute and print the exact `minimumBytes()` after fixing the geometry. The total explicitly includes the existing staging/tables/scratch, rather than adding only 1.5 GiB to the `--expert-memory` flag without considering fixed bytes. This ~8.33 GiB estimate assumes one serving lane. For the unconstrained four-lane all-row maximum, a rough linear estimate is `6,151 * (320 / 64) + 841 ≈ 31,596 MiB` (about 30.9 GiB), which cannot be admitted under the 18 GiB process guard or 24 GiB UMA. Thus the isolated-pool all-row configuration must cap serving width to one (consistent with the single-user objective), or it is not memory-feasible at the compile-time maximum.

## Narrow safe fix and proof needed

For the observed single-lane graph-eight/all-row configuration, the smallest safe planning fix is to use a shared helper for both `minimumBytesOf()` and actual `slotsAt()` so each isolated single-block streamed pool gets `min(shape.experts, max(activeMaxLanes * targetVerifyRows * expertsPerToken, 64))`, which is 80 only when `activeMaxLanes=1`. If serving remains width 4, the same formula gives 320 per pool and is not feasible under current memory limits; either clamp serving width under the isolated policy and make that cap part of admission, or fail early for unsupported width/policy. Do not just raise the minimum check while leaving `slotsAt()` at 64, or accept 80 in planning and silently allocate 64. Conversely, if a configured logical width is guaranteed never to execute more than six rows, a width-specific smaller bound may be possible, but that config must be wired into the store plan and validated; the current all-row run cannot rely on it.

Minimum tests before a model rerun:

1. CPU planning contract: the Qwen shape yields 80 minimum slots for each isolated all-row pool, and the exact minimum-byte calculation includes all fixed scratch and per-plane alignment.
2. Allocator/plan agreement contract: at exactly the calculated minimum, every isolated pool receives at least 80; one byte/slot quantum below the threshold fails before allocating/binding, with a message naming required slots per block and selected width.
3. Slot-route regression: with a CPU/fake backend or factored pure route-capacity contract, pin 80 distinct expert IDs for one eight-row block and prove the 80th claim succeeds; make the 65th claim fail under 64 so the previous defect is fail-first detectable. Include duplicate routes across rows to confirm deduplication and a smaller fixed logical budget boundary.
4. Then perform the controlled guarded model run on the frozen candidate, using a separate build/target directory. Confirm pool init is 80 × 48 slots and the first all-row decode cycle completes. This model run is the required runtime proof; a theoretical upper bound or constructor test is insufficient.

If the corrected minimum exceeds the memory safely available to the process, fail during startup with a clear compatibility error or select a separately specified exact lower logical width. Bootstrap’s temporary warmup width cap does not establish a serving cap; test/review the scheduler limit itself. Do not let the first request discover the mismatch after loading.

## Host memory / model-run gate

The runtime's `ProcessFootprintGuard` defaults to 18 GiB (`runtime/engine/ProcessFootprintGuard.hpp:26,39`) and is constructed in `runtime/main.mm:439` for normal runtime startup. Leave it enabled. Follow the root repository's GPU rules: launch the one model process directly, do not gate on `gpuq` free-memory readings or wrap it in `gpuq`, and do not start another model instance concurrently. A guard-protected direct run is the gate; do not infer safety from `--expert-memory` alone because the whole process footprint includes other runtime allocations and Metal memory.
