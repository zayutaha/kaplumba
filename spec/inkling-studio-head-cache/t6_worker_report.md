# T6 worker report: cache lifecycle trace

## Changes

Added `SPLASH_CACHE_LIFECYCLE_TRACE` diagnostics to the four assigned runtime files. With the macro undefined, the logging macro expands to `((void)0)`, trace-only helpers and locals are preprocessed out, and no trace format strings or runtime logging work remain.

The trace records numeric request IDs, KV block IDs and token boundaries; head and cache status flags; capture reservation/outcome/cut; resume/head selection and walk flags; candidate unit/kept decision; KV leaf/subtree operations; and state removal/invalidation/retirement. It emits no prompt text, token IDs, image data, salt, or user content. No cache policy, identity, or capacity rules changed.

Reservation happens before the boundary's KV block exists, so its record uses `block=0`; the later publication record carries the actual block ID with the same request and boundary. Cache/state operations that have no request ID in their existing APIs use numeric `request=0`; their block and boundary correlate them to Engine publication records. Unit values match `Cache::Unit` in `Cache.hpp` (1 Extent, 2 Trim, 3 Reclaim, 4 Checkpoint, 5 DeadLeaf, 6 State, 7 Leaf, 8 LeafState, 9 UsedState, 10 UsedLeaf, 11 UsedLeafState). State removal reasons are numeric: 0 ordinary reclaim, 1 retirement, 2 invalidation; KV removal records use 2 for a leaf and 3 for a disk subtree. `kv_page_drop` records a page demotion while the block remains in the tier.

Trace points were added in:

- `Engine::reserveCaptures` and `Engine::publishStateBoundary` (`EngineMemory.cpp`, `Engine.cpp`)
- `Cache::kept`, `Cache::reclaimKvLeaf`, and `Cache::dropDiskSubtree` (`Cache.cpp`)
- `StateCache::publishCompositeState`, `StateCache::sharedHeadPoint`, `StateCache::reclaim`, `StateCache::discardState`, and `StateCache::erase` (`StateCache.cpp`)
- `testLifecycleTraceRecordsNumericStateIdentityAndRemovalReason` (`engine_cache_test.cpp`), compiled only with the trace macro

## Verification

All build outputs stayed under `/tmp/inkling-studio-head-cache-t6-build-normal` or `/tmp/inkling-studio-head-cache-t6-build-trace`.

Ordinary macro-off builds and tests:

```text
make -B -j2 BUILD=/tmp/inkling-studio-head-cache-t6-build-normal /tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine-cache /tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine
PASS: both binaries built with -Wall -Wextra -Werror
/tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine-cache
PASS: engine cache tests passed
/tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine
PASS: 489 passed, 0 failed (release-tree simulation printed its existing four expected refused-request cases)
strings /tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine-cache /tmp/inkling-studio-head-cache-t6-build-normal/engine-tests/engine | rg SPLASH_CACHE_LIFECYCLE
PASS: no matches
```

Trace-enabled build and focused event-content test:

```text
make -B -j2 BUILD=/tmp/inkling-studio-head-cache-t6-build-trace ENGINE_TEST_CXXFLAGS='-std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -DSPLASH_CACHE_LIFECYCLE_TRACE' /tmp/inkling-studio-head-cache-t6-build-trace/engine-tests/engine-cache /tmp/inkling-studio-head-cache-t6-build-trace/engine-tests/engine
PASS: both trace-enabled binaries built
/tmp/inkling-studio-head-cache-t6-build-trace/engine-tests/engine-cache
PASS: engine cache tests passed; focused test asserted state publication and removal records include block/boundary, head bit, RAM/disk state, and invalidation reason
```

```text
git diff --check
PASS
```

No model, server, or Studio request was run. No benchmark, staging, or commit was performed.
