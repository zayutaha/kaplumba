# T2 worker report: shared-head cache preference

## Findings

- `Engine::headBoundary` rounds the request's explicit `headTokens` down to a whole KV page. `configureDraftStatePlan` adds that boundary explicitly, and `publishStateBoundary` publishes it through the ordinary state path. No ordinary boundary is inferred to be a head.
- Cache block identity already includes exact prompt tokens, image-span identity, and cache salt. The head marker is attached only to the explicit Engine head publication and remains on its `StateCache` entry through reuse, RAM/disk transitions, and promotion. Full state invalidation clears it; eviction removes the entry and marker.
- On walks reclaiming state buffers or bytes, `Cache` now protects the most recently used explicitly marked, resident, unpinned head in place of the speculative newest resume point. Page-only walks and walks without a marked head keep the existing selection. The cache's existing KV-backed entry and byte bounds are unchanged.

## Changes

- Added an explicit per-entry `sharedHead` marker and threaded the computed boundary bit through Engine publication, resident reuse, stored-state promotion, and disk publication.
- Added cache tests for head-vs-newest-state reclaim, exact head-boundary resume, token/salt/image mismatch isolation, cap accounting, pinned-state protection, and finite refusal. Existing no-head resume-point coverage remains in `testCheckpointDoesNotOutrankTheResumePoint`.
- Added an Engine memory test using synthetic prompts: it publishes a head, reclaims under a bounded state-buffer claim, resumes a different suffix at the head, evicts the newer option-specific resume state under pressure, and confirms the following variant starts at the head.

## Verification

All builds used the separate output directory `/tmp/inkling-t2-build`; no model or server was used.

```text
make BUILD=/tmp/inkling-t2-build /tmp/inkling-t2-build/engine-tests/engine-cache
PASS: build completed
/tmp/inkling-t2-build/engine-tests/engine-cache
PASS: engine cache tests passed

make BUILD=/tmp/inkling-t2-build /tmp/inkling-t2-build/engine-tests/engine
PASS: build completed
/tmp/inkling-t2-build/engine-tests/engine
PASS: engine: 489 passed, 0 failed
      (release-tree simulation also printed its existing four expected refused-request cases)

git diff --check
PASS: no whitespace errors
```

The cache diagnostic for the expected victim is `shared head retained; option-specific resume state evicted assertion failed` if the preference is removed or inverted. The cache test also asserts that the head boundary remains resident and the newer resume boundary is gone.

No Studio replay, model benchmark, staging, or commit was performed; those are outside T2.
