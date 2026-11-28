# Plan

## Architecture and data flow

Splash stores prompt blocks in a content-addressed KV tree and associates composite recurrent model states with selected KV block boundaries. `Cache::lookup` finds matching blocks, then leases the deepest state still available. The T1e probe matched 2,912 KV tokens but had no resumable state. T1h shows that states are reclaimed by class/recency and that aggregate evidence does not establish the specific victim.

The candidate changes only which eligible state is selected for reclaim. A KV block with multiple child branches has reuse value across distinct prompt suffixes. Under the same state-memory ceiling, reclaim should prefer a less-shared eligible state first. It must retain the current no-progress fallback so pressure can always reclaim something when possible.

```text
shared prefix state ──┬── chat A suffix
                      └── settings/chat B suffix
leaf state ────────────── one prompt path

reclaim preference: leaf state first; same memory cap and exact identity
```

## File/module touchpoints

- `runtime/engine/Cache.cpp` / `Cache.hpp`: state reclaim selection, candidate ordering, progress fallback.
- `runtime/engine/KvCache.cpp` / `KvCache.hpp`: existing branch/child topology queries; do not add persistent metadata unless strictly necessary.
- `runtime/engine/StateCache.cpp` / `StateCache.hpp`: current class/recency/pin and disk-write rules; preserve these invariants.
- `dev/tests/engine/engine_cache_test.cpp`: fixture-level real admission, state publication, branch construction, reclaim, and lookup regression.
- `dev/native.mk`: focused CPU cache test target; keep outputs in a separate target directory/worktree.

## Interfaces and data

No request/API or disk-format change. Prompt identity remains token block IDs + image spans + cache salt. No new state allocation or budget. Branch status must be computed from the existing KV tree only during reclaim/candidate choice. Do not retain additional pointers or copies after reclaim returns.

## Sequence

1. T1 audit identifies existing branch query and reclaim hook; if branch membership is not safely available without new hot-path work, stop.
2. T2 adds a real CacheFixture test with one shared prefix state and multiple leaf states, asserts reclaim order and exact resume boundary.
3. Demonstrate fail-then-pass sabotage on the exact new selection branch; revert sabotage.
4. Run focused engine-cache test and relevant cache regressions using the build-matched source tree and independent build output.
5. Coordinator reviews diff, memory bound, test path, and toolchain evidence. For this C++-only cache change, reuse the exact compiled libraries from the verified parent only if every Metal source and kernel header is unchanged; record their hashes and the resulting engine build id.
6. Run a separate single-process Studio A/B with the same installed model/settings. Capture cache boundary/hit and lost-state counters for the shared-prefix option-change case, confirm stream/stop/follow-up health, and measure `phys_footprint`. Restore the original engine if cache reuse does not improve or any health/memory gate fails.
7. If the candidate leaves the observed lost-state misses unchanged, do not tune reclaim heuristically. Create a separate diagnosis spec to trace publication, capture cuts, invalidation, reclaim, and lookup at the exact common-prefix boundary, then scope any fix from that evidence.

## Risks and fallbacks

- Branches may not predict future chat reuse; the candidate can lower hit rate for recent leaf states. Keep the change small and test both shared and linear prefixes.
- KV nodes can be on disk, poisoned, held, pinned, or in use. Existing safety policy always wins.
- A branch preference can reduce reclaim progress if applied as a hard keep. It must remain a preference and fall back to existing behavior when all candidates are shared.
- The active Xcode selection is Command Line Tools and `xcrun -find metal` fails. This focused C++ target may not need the Metal compiler; test it explicitly. Full engine/Metal rebuild and live deployment remain separate gates.
- A C++-only cache candidate can be linked with a verified parent metallib, but only when all shader inputs remain byte-identical. A normal Metal source/header change must wait for the Metal compiler.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–4 Exact identity, branch-aware reclaim, unchanged budget | T1 |
| 5–6 Real cache regression and sabotage proof | T1 |
| 7 Focused and existing cache tests | T1 |
| 8 State bytes/boundaries and no deployment | T1, coordinator review |
