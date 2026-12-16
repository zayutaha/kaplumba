# Implementation Notes: `kv-q8-rolling-trim`

## Baseline Observations (2026-12-08)

- Active `splash-studio` baseline with `q8` (`int8`) default and `--expert-memory 8G`:
  - Diverse 128-tok decode median (`8G`, `2,567` slots): **`65.4 tok/s`** (`52.2`, `65.4`, `68.0 tok/s`).
  - Reducing `--expert-memory` to `7G` (`2,236` slots) dropped diverse decode median to **`51.5 tok/s`** (`50.0`, `55.4`, `51.5 tok/s`, `-13.9 tok/s` / `-21%`), confirming expert arena must remain `>= 8,096.9 MB` (`2,567` slots).
  - Idle `8G` `/status`:
    - `memory_actual`: `current_bytes = 11,685,462,016` (`11.69 GB`), `peak_bytes = 13,653,803,008` (`13.65 GB`).
    - `streamed_experts`: `cap_bytes = 8,589,784,592` (`arena_bytes = 8,096,890,880`, `staging_bytes = 492,830,720`, `slots = 2,567`), decode `hit_rate = 0.9908` (`0.16` reads/load), prefill `hit_rate = 0.8649` (`4.9` reads/load).
    - `kv`: `allocated_bytes = 553,648,128` (`384` pages allocated = `2` Full extents + `4` Slim extents, `202` cached = `32 Full` + `170 Slim`, `182` free pages, `reclaimable_bytes = 242,221,056`), `extent_pages = 64` (`207,618,048 B` Full extent, `34,603,008 B` Slim extent).
    - `state`: `allocated_bytes = 98,713,600` (`45.7 MB` cached states + `48.4 MB` active lane buffers at `lanes = 2`).
    - `memory_plan.model.memory`: `shared_prefill_bytes = 1,150,091,264` (`1.15 GB`), `shared_decode_bytes = 92,880,896`, `lane_state_bytes = 48,431,104`.
- Worktree `~/.kaplumba/work/kv-opt-lossless` uses `make build/... -o build/splash.metallib -o build/host-step.metallib -j8` (`xcrun metal` is absent; `.metal` shaders must not be modified).

## T1 Completed (`kv-opt-lossless` commit `dba5033`)

- Relaxed `slimmableBFloat16()` -> `slimmable()` in `runtime/ops/PageStorage.cpp` (`writeRollingWindowTables`), `runtime/model/Runtime.cpp` (`encodePrefillGraph`, `supportsRollingPrefillKv`). Kept `PagedKv.hpp` `slimmableBFloat16()` unchanged so Q8 64-page extent alignment stays intact.
- Added `rollingWindowTablesCoverSlimmableQ8AndBf16` + `--rolling` runner in `dev/tests/engine/q8_page_storage_test.mm`: verified Q8 (`48` layers, `8` KV heads, `128` dim, `64`-page extents) allocates `1 * layerExtentBytes = 4,325,376` B ring and maps every sliding layer + scale offset cleanly while keeping full tail entries intact.
- Verification: `q8-page-storage --rolling build/splash.metallib` pass, `q8-paged-kv` pass, `engine-cache` pass, `engine` (`498 passed, 0 failed`).
- Sabotage check: restoring `!layout_.slimmableBFloat16()` in `PageStorage.cpp` failed `q8-page-storage --rolling` with `invalid rolling KV mapping` (exit 1).

## T2 Completed (`kv-opt-lossless` commit `27ca48a`)

- Parameterized `ExpertStore` host-to-GPU staging places without reducing resident expert arena slots:
  - Added `uint32_t stagingPlaces = 0;` to `ExpertStoreOptions` and `stagingPlaces` parameter (default `0` = legacy `min(experts, kCycleRows * expertsPerToken)`) to `ExpertStore::fixedBytes` and `ExpertStore::minimumBytes` (`runtime/model/ExpertStore.{hpp,cpp}`).
  - Propagated `expertStagingPlaces` through `ModelLoadOptions` (`ModelFactory.{hpp,cpp}`), `model::streamableWeights` (`ModelSizing.{hpp,cpp}`), and `RuntimeResources.mm` (`SPLASH_EXPERT_STAGING_PLACES` env override; default `24` when `lanes <= 2` -> `-308.0 MB` staging while preserving `2,567` arena slots at `--expert-memory 7904M`).
  - Updated `ExpertStore::Impl::roundPlaces(rows)` (`cycleLoad(rows) && routable(rows) <= places.count ? places.count : max(1, places.count / 2)`) and added an unended read-ahead drain guard in `Impl::stage()` so reduced staging never hits `free < needed` even under multi-row verify/prefill overlap.
- Added `streamedBoundedStaging` to `dev/tests/engine/expert_store_test.mm` checking `stagingPlaces = 16` and `24` across `kShapes`, release/restore, single-round 1-row decode, multi-round wide decode/prefill, and exact slot capacity gain (`288 -> 434` slots at same `memoryBytes`).
- Verification: `command-limits` pass, `engine-memory-plan` pass, `engine` (`498 passed, 0 failed`), `expert-store` PASS.
- Sabotage check: ignoring `stagingPlaces` in `ExpertStore.cpp:stagingOf` failed `expert-store` with `FAIL: bounded stagingPlaces did not shrink fixedBytes/minimumBytes by the exact staging delta` (exit 1).

## T3 Completed (`kv-opt-lossless` commit `caaad9b`)

- Lowered KV extent compaction & release threshold from `2 * extent` to `1 * extent` and dropped idle/excess empty Full KV runways cleanly via shared `compactAndReclaimExtents` helper (`runtime/engine/Cache.cpp`):
  - `Cache::offloadInactivePages()`: compacts Full & Slim at `>= 1 * extent` free pages; when `requests_.empty() && kv_.diskBackedWindows()`, releases all empty extents (`keepRunway = false`), freeing fragmented Full (`-207.6 MB`) and Slim (`-34.6 MB`) extents while keeping cached prefix pages intact.
  - `Cache::trimWindows(allocate=true)`: compacts fragmented Full extents at `>= 1 * extent` and releases empty Full runway when `freePageCount(Full) >= extent + max(1, windowPages / 2)` (`80` pages on Inkling -> `>= 16` free Full pages = `512` tokens active headroom preserved).
- Added `testWindowedCompactsAtOneExtentAndReleasesIdleRunway` to `dev/tests/engine/engine_cache_test.cpp`: covers active fragmentation compaction + empty extent release above headroom, active runway retention below `extent + headroom`, and idle runway release after `endRequest()`.
- Verification: `engine-cache` PASS, `cache-property` PASS, `persistent-cache` PASS, `engine` (`498 passed, 0 failed`).
- Sabotage check: restoring `2 * extent` threshold and `keepRunway = true` in `Cache.cpp` failed `engine-cache` with `engine cache tests failed: trimWindows did not compact at 1*extent or release excess Full runway past active headroom` (exit 1).
