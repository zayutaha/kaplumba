# Technical Plan: `kv-q8-rolling-trim`

## Architecture & Data Flow

Live `/status` diagnostics on `Inkling-2-Mini IQ3_S` with `q8` (`int8`) KV default and `--expert-memory 8G` showed:
- `memory_actual`: idle `11.69 GB` (`10.88 GiB`), boot/prefill peak `13.65 GB` (`12.72 GiB`), 90k peak `14.55 GB`.
- `streamed_experts`: `8.59 GB` total = `8.10 GB` arena (`2,567` / `3,072` experts) + `492.8 MB` staging (`64` places at `7.70 MB` each). Reducing arena to `7G` (`2,236` slots) cost `-13.9 tok/s` on diverse decode (`65.4 -> 51.5 tok/s`), proving active expert slots must stay at `2,567`.
- `RollingPrefillKv` (`PageStorage::writeRollingWindowTables`, `Runtime::supportsRollingPrefillKv`) is gated on `slimmableBFloat16()`, disabling it completely under the `q8` default even though `layerExtentBytes` already accounts for `scaleBytesPerLayerPage()`.
- `kv` idle holds `553.6 MB` (`2` Full extents = `415.2 MB` + `4` Slim extents = `138.4 MB`) for `202` cached pages (`195.7 MB` payload) because `Cache` compacts only at `>= 2 * extent` (`128` pages) and holds an empty `207.6 MB` Full runway (`keepRunway = true`).
- `shared_prefill_bytes = 1,150.1 MB` uses `kPrefillGroupChunks = 4` (`8,192` carried rows) and `studio_model_manager.rs` reserves `2` concurrent lanes (`--max-concurrent-requests 2`) + `--max-cache-disk 4G`.

### Touchpoints

1. **T1 — `RollingPrefillKv` for `int8`/`q8` (`~/.kaplumba/work/kv-opt-lossless`)**
   - `runtime/ops/PageStorage.cpp:215`: change `!layout_.slimmableBFloat16()` to `!layout_.slimmable()`. Keep `PagedKv.hpp` `slimmableBFloat16()` untouched so extent alignment sizing (`64` pages for Inkling Q8 scales) stays valid.
   - `runtime/model/Runtime.cpp:2408` and `:4464`: change `kvPages.layout().slimmableBFloat16()` to `kvPages.layout().slimmable()`.
   - Tests: `dev/tests/engine/q8_page_storage_test.mm` (verify Q8 `writeRollingWindowTables` with Slim/Full mixes, non-zero scale offsets, `SPLASH_KV_PAGE_INDEX_MASK` alignment, `layerOffset` addressing, and sabotage check when `slimmableBFloat16()` guard is restored).

2. **T2 — Configurable / Single-Lane Bounded `ExpertStore::staging`**
   - `runtime/model/ExpertStore.hpp`: add `uint32_t stagingPlaces = 0;` to `ExpertStoreOptions`, and overload/default parameter `uint32_t stagingPlaces = 0` on `ExpertStore::fixedBytes` and `ExpertStore::minimumBytes`.
   - `runtime/model/ExpertStore.cpp`: pass `options.stagingPlaces` into `stagingOf(geometry, shape, stagingPlaces)` and `fixedBytesOf(geometry, blocks, shape, stagingPlaces)`. Clamp non-zero `stagingPlaces` with `std::clamp<uint64_t>(..., 2, min(shape.experts, kCycleRows * shape.expertsPerToken))`. Keep `roundPlaces(rows)` returning `places.count` for `cycleLoad` and `std::max<uint32_t>(1, places.count / 2)` otherwise, and adjust `fill()`/`addLoad()` round calculations (already `ceil(routable / perRound)`).
   - `runtime/model/ModelFactory.hpp`, `ModelFactory.cpp`, `ModelSizing.cpp`, `runtime/engine/RuntimeResources.mm`: add `uint32_t expertStagingPlaces = 0;` to `ModelLoadOptions`; propagate through `streamableWeights` and `RuntimeResources`. In `RuntimeResources.mm`, honor optional `SPLASH_EXPERT_STAGING_PLACES` env override for clean A/B benchmarking, defaulting to `24` when `lanes <= 2` (`16` when `lanes <= 1` if A/B benchmark confirms `<= 2–3 tok/s` loss).
   - Tests: `dev/tests/engine/expert_store_test.mm` (`stagingPlaces = 16`, `24`, multi-round load & fill, lower `fixedBytes` preserving slot capacity).

3. **T3 — Lower KV Extent Compaction Threshold & Drop Idle/Excess Full Runway**
   - `runtime/engine/Cache.cpp`:
     - In `Cache::offloadInactivePages()` (`2141-2149`): lower `2 * extent` -> `extent`. When `requests_.empty()` and `kv_.diskBackedWindows()`, allow `reclaimEmptyExtents(false, ...)` once `pool_.freePageCount(form) >= extent`.
     - In `Cache::trimWindows()` (`2868-2878`): lower `2 * extent` -> `extent`. After compacting fragmented Full extents, if `!spill_` (`kv_.diskBackedWindows()`), release empty Full extents with `keepRunway = false` when `pool_.freePageCount(kv::PageForm::Full) >= extent + std::max<uint32_t>(1, window_->windowPages / 2)` (preserving at least half a window of free Full pages in the active extent).
   - Tests: `dev/tests/engine/engine_cache_test.cpp` (verify Full & Slim compaction at `1 * extent` and release of empty Full extent while preserving active window headroom + `checkInvariants()`).

4. **T4 — `kPrefillGroupChunks` `4 -> 2` & Studio Single-User Tuning + A/B Benchmark + Deploy**
   - `runtime/model/RuntimeArenas.hpp:51`: evaluate & set `kPrefillGroupChunks = 2` (subject to prefill TTFT A/B check in `bench`). Update `prefill_scratch_test.cpp` expectations cleanly (`2` chunks instead of `4`, and confirm `kvWindowFloorPages` drops `289 -> 161`).
   - `/Users/zayaantaha/coding/kaplumba/crates/server/src/bin/studio_model_manager.rs`: set `--max-concurrent-requests 1`, `--max-cache-disk 8G`, and exact `--expert-memory` keeping `2,567` resident slots with T2's chosen `stagingPlaces`.
   - Run full C++ suites, Rust tests, and interleaved Q8 A/B parity/throughput/memory benchmark (diverse decode + 19k–32k prefill peak & TTFT). Deploy binaries and verify live `/status`.

## Sequencing & Dependencies

1. **T1** (Q8 rolling prefill) -> unit test + sabotage check -> commit (`kv-opt-lossless`).
2. **T2** (Bounded expert staging) -> unit test + sabotage check -> commit (`kv-opt-lossless`).
3. **T3** (KV compaction + Full runway release) -> unit test + sabotage check -> commit (`kv-opt-lossless`).
4. **T4** (`kPrefillGroupChunks` `4 -> 2` + Studio args + A/B measurement + deploy).

## Risks & Fallbacks

- **Risk (T2):** `stagingPlaces = 16` (`-369.6 MB`) could trigger occasional 2-round stalls on cold bursts if `> 16` experts miss in one layer.
  - **Mitigation:** A/B benchmark `16` vs `24` (`-308.0 MB`) vs `32` (`-246.4 MB`) on diverse decode and cold 19k prefill; enforce user's `<= 2–3 tok/s` ceiling.
- **Risk (T4):** `kPrefillGroupChunks = 2` reads streamed missing experts twice as often per `4,096` rows on completely cold prefills.
  - **Mitigation:** A/B benchmark cold 19k prefill TTFT at `chunks = 4` vs `chunks = 2`; revert to `4` if prefill slows unacceptably and rely on T1+T2+T3+single-lane (`~1.0–1.4 GB` saved at peak/90k!).
- **Risk (T3):** Releasing empty Full runway might trigger a single extent allocation (`~17 ms`) if a request expands sharply past free pages in Extent 0.
  - **Mitigation:** Require `>= max(1, windowPages / 2)` (`16` pages = `512` tokens) free in Extent 0 during active decode, and with T1 Q8 rolling prefill, cold prefills mostly allocate Slim extents.

## Requirement -> Task Mapping

- R1 -> T1
- R2 -> T2, T4
- R3 -> T3
- R4 -> T4
