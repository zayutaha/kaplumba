# Plan

## Architecture and data flow

Splash stores prompt blocks in a content-addressed KV tree and associates composite recurrent model states with selected KV block boundaries. `Cache::lookup` finds matching blocks, then leases the deepest state still available. The bounded T2 traces now show two outcomes for the same four requests: one run reclaimed state block 91 at 2,912 tokens before request 4 and then reported `lost_state`; another retained and selected that state. In both runs requests 2 and 3 resumed at 2,944. The state cache is therefore pressure/branch-shape sensitive, not reliably retaining the reusable system prefix.

The candidate may change capture admission or reclaim selection, but must keep the same state bytes and entry limit. A prefix shared by settings variants has reuse value across distinct suffixes. The live trace also shows the deeper state can be in use while the earlier prefix state is reclaimable; merely preferring leaves is not enough. Test whether skipping or deferring a branch-specific cached state can preserve the common prefix under pressure. Keep current reclaim progress when every state is in use; never block recovery to pin a state.

```text
state at 2,912 ───────────── system and tool prefix shared by variants
     ├── state at 2,944 ─── branch A; may be leased during generation
     └── settings variant ─ should still resume at 2,912

candidate: same cache bytes, preserve the shared boundary by admission,
           capture or victim choice; exact salt and token identity
```

## File/module touchpoints

- `runtime/engine/Cache.cpp` / `Cache.hpp`: state reclaim selection, candidate ordering, progress fallback.
- `runtime/engine/Engine.cpp` / `Engine.hpp`: capture boundary scheduling/publication if preserving the prefix requires declining a deeper duplicate state.
- `runtime/engine/KvCache.cpp` / `KvCache.hpp`: existing branch/child topology queries; do not add persistent metadata unless strictly necessary.
- `runtime/engine/StateCache.cpp` / `StateCache.hpp`: current class/recency/pin and disk-write rules; preserve these invariants.
- `dev/tests/engine/engine_cache_test.cpp`: fixture-level real admission, state publication, branch construction, reclaim, and lookup regression.
- `dev/native.mk`: focused CPU cache test target; keep outputs in a separate target directory/worktree.

## Interfaces and data

No request/API or disk-format change. Prompt identity remains token block IDs + image spans + cache salt. No new state allocation or budget. A candidate may change which already-computed boundaries are published as cached states, but active-request recurrent state and numerical values remain exact. Branch status comes from the existing KV tree; do not retain extra pointers/copies after reclaim returns.

## Sequence

1. T1 implements leaf-first reclaim preference; real Studio A/B shows it did not change cache misses.
2. T2 diagnostic task records state lifecycle at the exact boundary. Completed: one safe replay observed reclaim/lost-state, another retained the same prefix state. Exact traces are in `spec/inkling-prefix-state-diagnosis/evidence/t2/`.
3. Add a fixture that models the observed pressure point: shared state at 2,912, deeper state at 2,944 leased by an active branch, and a competing settings variant. Assert same byte count and exact resume boundary.
4. Implement one bounded candidate that controls the captured cache states so the shared state survives without extra bytes. If no safe candidate exists, make the fixture prove why and stop before production changes.
5. Add salt/token isolation and pinned/all-in-use reclaim-progress tests; sabotage the actual candidate path and prove fail-then-pass.
6. Run focused engine-cache and related property/persistent/KV tests in an isolated build. Record compiler and shader-library identity evidence.
7. Coordinator reviews and builds a candidate using exact parent shader libraries only after all Metal inputs match. Keep candidate isolated pending the live gate.
8. Run repeated one-process Studio A/Bs on the saved four-request sequence. Capture reuse boundary, output exactness, stream/stop/follow-up, and `phys_footprint`; restore original engine if any gate fails.

## Risks and fallbacks

- Branches may not predict future chat reuse; the candidate can lower hit rate for recent leaf states. Keep the change small and test both shared and linear prefixes.
- KV nodes can be on disk, poisoned, held, pinned, or in use. Existing safety policy always wins.
- A branch preference can reduce reclaim progress if applied as a hard keep. It must remain a preference and fall back to existing behavior when all candidates are shared.
- The active Xcode selection is Command Line Tools and `xcrun -find metal` fails. This focused C++ target may not need the Metal compiler; test it explicitly. Full engine/Metal rebuild and live deployment remain separate gates.
- A C++-only cache candidate can be linked with a verified parent metallib, but only when all shader inputs remain byte-identical. A normal Metal source/header change must wait for the Metal compiler.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–4 Exact identity, memory-neutral shared-prefix retention | T4–T5 |
| 5–7 Cache regression, isolation and sabotage proof | T4–T5 |
| 8 Focused and existing cache tests | T4–T5 |
| 9–10 Candidate engine identity and live acceptance | T6 |
| 8 State bytes/boundaries and no deployment | T1, coordinator review |
