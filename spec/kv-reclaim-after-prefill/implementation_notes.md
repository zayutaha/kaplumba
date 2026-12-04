# Implementation notes

- 2026-12-04: Confirmed root cause from the 13k active-decode detailed snapshot: approximately 0.74–0.81 GiB held by live KV data and approximately 1.04 GiB reported as reclaimable empty KV extents. The existing low-level cache/pool tests cover reclaim semantics, but no test drives the engine's scratch-release lifecycle.
- The production call site is `runtime/engine/Engine.cpp:2316-2323`; it ignores the boolean from `model_.releasePrefillScratchIfIdle(now)`. The cache exposes `releaseEmptyExtents(true)` and existing tests establish the keep-runway behavior.
- Existing diagnostic A/B (before this change): original median engine footprint 13.591 GiB; fixed scratch-release build 12.616 GiB; 512 generated token IDs matched exactly. Decode medians were 66.56 vs 66.77 tok/s. These are not post-change validation.
- Planned focused tests: build/run `$(TEST_ENGINE_TEST)` through `make` in the Splash checkout, plus `$(TEST_ENGINE_CACHE_TEST)` and `$(TEST_ELASTIC_KV_TEST)` if needed. Exact command/configuration will be recorded after checking the local native build setup.
