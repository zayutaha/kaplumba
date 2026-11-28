# T1h — shared-prefix state lifecycle audit

## Finding

A matched token/KV prefix is not itself a resumable model state. `Cache::lookup` independently reports the matched KV extent and leases the deepest still-present composite state. Consequently `kvBoundary == 2,912` with `resumeBoundary() == 0` is a valid outcome when all matched blocks exist but no state exists in RAM or the disk tier. The source establishes how a lost-state miss is counted; the aggregate T1e deltas do not identify the exact state block, its prior publication, or the cause of its absence.

Source audited: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`, the T1g source tree whose deterministic identity matches the active binary when its production Makefile constants are supplied. Identity was not recomputed in this task.

## Lifecycle and source locations

- **Publication:** `Engine::publishState` resolves a boundary to a KV block, checks window-tail validity, then either snapshots and publishes to RAM, reuses a stored copy, or publishes directly to disk when supported: `runtime/engine/Engine.cpp:1480-1552`. The RAM publication call is `Cache::publishCompositeState` at `runtime/engine/Engine.cpp:1535-1537`; cache window-tail guard and delegation are `runtime/engine/Cache.cpp:504-510`. A failure to snapshot/admit can mean a boundary was never captured; this code does not promise a state at every KV boundary.
- **Lookup and resume boundary:** matched blocks determine `kvBoundary`; `StateCache::acquireDeepest` searches the chain from deepest to shallowest, and its result supplies the resume boundary: `runtime/engine/Cache.cpp:299-325`; `runtime/engine/StateCache.cpp:69-99`; `runtime/engine/Cache.hpp:39-56`. Thus zero means no state lease was acquired, not no matching tokens.
- **Lost state:** after lookup, the engine scans matched blocks deeper than the selected state. It sets `lostState` only when a block's KV metadata says it had a state and `StateCache::contains` says neither tier has it: `runtime/engine/Cache.cpp:327-335`. Counter increment is separate and occurs when the lookup result is recorded: `runtime/engine/Cache.cpp:338-346`; field definition is `runtime/engine/Cache.hpp:86-96`. This is a cumulative counter, not inherently a per-request eviction cause.
- **Capacity/reclaim policy:** there is no simple fixed entry-count limit in `StateCache`; reclaim candidates are ordered by class/recency. Oldest unpinned RAM checkpoint is first, then ordinary state, while in-use state is eligible only for in-use-class reclaim. The resume point is explicitly kept by qualifying reclaim walks. See policy comments `runtime/engine/StateCache.hpp:224-249`, candidates and `reclaimable` at `:228-255`, and state victim selection/reclaim at `runtime/engine/Cache.cpp:942-987, 990-1000`. `StateCache::reclaim` writes when possible; otherwise erases the state, while a disk copy permits dropping only RAM: `runtime/engine/StateCache.cpp:370-400`. A refused disk write can drop the state (`StateCache.hpp:291-294`).
- **Request holds/releases:** lookup leases pin the state and retain its KV block (`StateCache.cpp:78-99`); RAII lease destruction calls `StateCache::release`, which unpins/reindexes and releases the active KV reference (`StateCache.cpp:669-685`; lease release setup `StateCache.cpp:34-67`). Active resume points are held by `StateUse`; its contract says unfinished requests keep the point in-use and reclaim prioritizes it (`StateCache.hpp:190-201`), with actual use established at `Engine.cpp:1182` and replay publication at `:1487-1490`. Request teardown resets the replay-point handle at `Engine.cpp:2271-2287`; `Cache::endRequest` releases page holds and active KV tail at `Cache.cpp:199-220`.
- **T1e-relevant instrumentation:** `Engine` records the lookup at `runtime/engine/Engine.cpp:1200-1206`; the started event contains both resume and KV boundaries plus `lostState`. `CacheLookup::resumeBoundary()` is the leased state's boundary or zero (`Cache.hpp:54-56`).

## T1e causes: established versus plausible

| Explanation | Assessment from available evidence |
|---|---|
| Matched KV prefix with no resumed state | **Established.** The T1e interval reports +2,912 KV-hit tokens and +1 lost-state miss, while reported resume/cache boundary is zero. The source permits exactly this combination. The exact prompt token arrays also show a long common prefix. |
| State eviction | **Plausible, not established for this specific state.** T1e reports state-cache evictions +1, but this aggregate increment does not bind the victim to the 2,912 boundary or that request. An eviction could have removed it. |
| State never captured/published at 2,912 | **Plausible.** Publication is conditional on a captured state, a valid tail and successful memory/disk admission. T1e does not provide the publication history/counters needed to exclude this. |
| Branch/junction or state-chain mismatch | **Plausible but not demonstrated.** Lookup acquires the deepest state on the actual matched block chain; a branch may have a different chain/state placement even when tokens match. No per-block chain/state trace in T1e identifies this. Exact token equality alone does not prove composite-state lineage identity. |
| Host memory pressure | **Observed warning, causal role unproven.** It could have triggered/reinforced reclaim, but the aggregate eviction delta and warning do not show the pressure-triggered victim or timing. |
| Ordinary cache/reclaim policy | **Plausible and consistent with source.** Unpinned states are reclaim candidates by class and recency; whether the relevant state was eligible/selected depends on reclaim walk and live memory need. No such per-victim record accompanies T1e. |
| Thinking option caused eviction | **Not established.** The option change itself emitted no request. The capture aggregates counters over an interval; source does not attribute reclaim to a Thinking setting. Do not claim causality. |

The test `testLostStatesAreCounted` demonstrates the generic behavior: it deliberately drops a state, performs a real fixture lookup over matched KV, and asserts `kvBoundary == 128`, no state, and `lostState` (`dev/tests/engine/engine_cache_test.cpp:1566-1594`). It does not establish the live 2,912-token event's victim or cause.

## Memory-neutral fix assessment

No source-justified memory-neutral fix is identified. Retaining an additional RAM composite state would add resident state bytes, contrary to the constraint. Retaining more disk state might avoid a future loss only if disk admission/write is available, but T1e does not establish that the state was evicted, that disk admission failed, or that its relevant state is still recoverable; a new write also has costs and is not a demonstrated fix. A safe reuse must preserve the exact token/image/salt identity and state-chain boundary already enforced by the cache; changing Thinking/template semantics or weakening isolation is out of scope. First collect per-block publication/eviction/reclaim provenance for a reproduction. Until then, do not change retention policy.

## Regression test for any later implementation

Extend the engine cache test fixture to enter real admission and lookup, not just a state helper:

1. Admit and publish exact-token KV blocks with the same prompt identity/salt and publish a composite state at a known shared boundary; issue a second prompt with the identical prefix and different suffix through `Cache::lookup` and normal restore admission. Assert KV boundary, leased resume boundary, and `lostState == false`.
2. Exercise the targeted lost-state branch by reclaiming/dropping that state through the real fixture reclaim path, then lookup/admit the same identity. Assert matched KV remains, resume is zero, lost-state is true, and recorded counter increments once. Add controls for a never-published boundary, a state on disk, changed salt/token, and a true branch/junction so those outcomes remain distinct.
3. **Fail-then-pass proof:** sabotage the exact state lookup/admission route under test in the fixture (for example, make `acquireDeepest` skip the seeded state or prevent the seeded publication), run the focused regression and capture the diagnosed failure showing the expected nonzero resume boundary is zero. Revert sabotage, run the same test, and capture the pass. If sabotage still passes, the test bypasses the target path and must be redesigned.

Existing fixture entry points include `admitTokens` at `dev/tests/engine/engine_cache_test.cpp:164`, `CacheFixture` around `:188-220`, and real lost-state lookup coverage at `:1566-1594`. This audit did not run or alter tests.

## Implementation prerequisites / blockers

- Establish a reproducible per-boundary event trace on the verified source: publication result and boundary, state class/tier, reclaim candidate and victim, and lookup chain/state acquired. T1e's aggregate counters cannot select a change safely.
- Keep implementation separate from the active installation and preserve production build constants/source identity. Do not infer identity from a constants-free hash.
- Before implementation acceptance, the required focused regression must pass the fail-then-pass sabotage proof and cover admission, identity isolation, disk-only state, and missing-state paths.
- Full Metal build/deployment verification is currently blocked by the recorded toolchain issue: the active developer directory is Command Line Tools and `xcrun` cannot find `metal` (T1e cache-toggle findings). No source was built in this audit. A compiler/toolchain that supplies the required Metal compiler is a prerequisite for a full production build; do not deploy an unbuilt shader candidate.
- No build, benchmark, model load, service call, process stop/restart, source edit, test run, or live counter collection was performed for this read-only audit.
