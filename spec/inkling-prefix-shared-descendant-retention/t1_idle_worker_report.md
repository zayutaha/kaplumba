# T1 idle descendant follow-up report

## Changes

- Extended `Cache::nextUnit`'s existing branch-aware reclaim preference to recognize any resident composite-state descendant, including one whose reply lookup lease has ended. A shared prefix is preferred over eviction only while another state candidate in the same reclaim class remains; when no alternative exists, the existing oldest-candidate fallback remains available. No state entries, byte limits, slots, identity rules, or public interfaces changed.
- Added a real `Cache` fixture at the measured 2,912-token boundary. It seeds the shared state, deeper descendant, and same-branch alternate state; looks up the deeper state and releases its lease; then reclaims the alternate state. The fixture checks exact 2,912-token resume, token and salt isolation, zero pins after reply completion, unchanged state entry/byte caps, and cache invariants.
- The existing active-lease fixture continues to exercise same-branch reclaim, all-protected fallback, and progress after leases end. Existing cache cases continue covering LRU, pins, and resume-point behavior.

## Test evidence

Built and ran only the focused non-model cache test, using an isolated task-local build directory:

```text
make BUILD=/tmp/inkling-prefix-idle-followup2-build /tmp/inkling-prefix-idle-followup2-build/engine-tests/engine-cache
/tmp/inkling-prefix-idle-followup2-build/engine-tests/engine-cache
engine cache tests passed
```

`git diff --check` also passed. No service, model, GPU, Studio, live request, staging, or commit was used.

The separate 2,912-token capture refusal observed in T3 is not fixed by this reclaim-policy change.
