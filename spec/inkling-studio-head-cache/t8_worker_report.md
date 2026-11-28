# T8 worker report

## Change

Updated `Cache::kept` and `Cache::keptStates` so an eligible resident shared head remains protected during a state-unit walk even when `keepResumePoint=false`. Other walks retain their existing resume-point behavior. Added `testInServiceStateReclaimKeepsSharedHead` to the focused cache test: an in-service state-buffer claim keeps the marked head, evicts the later reply state within the existing entry/byte limits, and preserves the no-head fallback. The existing cache tests continue to verify exact token, salt, and image identity, plus pinned-state fallback.

No cache bytes, buffers, prompt behavior, or diagnostics were changed.

## Commands and results

All build output was kept in the unique directory `/tmp/inkling-studio-head-cache-t8-build`.

```sh
make -B -j2 BUILD=/tmp/inkling-studio-head-cache-t8-build \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/engine-cache \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/engine \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/cache-property \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/persistent-cache \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/kv-page-cache
```

Result: all five binaries built successfully with `-Wall -Wextra -Werror`.

```sh
/tmp/inkling-studio-head-cache-t8-build/engine-tests/engine-cache
/tmp/inkling-studio-head-cache-t8-build/engine-tests/engine
/tmp/inkling-studio-head-cache-t8-build/engine-tests/cache-property
/tmp/inkling-studio-head-cache-t8-build/engine-tests/persistent-cache
/tmp/inkling-studio-head-cache-t8-build/engine-tests/kv-page-cache
```

Results:

- Cache: passed, including in-service retention, token/salt/image identity, pin, and no-head fallback cases.
- Engine: 489 passed, 0 failed (the existing release-tree simulation printed four expected refused-request cases).
- Cache-property: passed, 40 plain and 400 windowed seeds.
- Persistent cache: passed.
- KV-page cache: passed.

Fail-first sabotage: temporarily restored the old guard requiring `keepResumePoint=true` for shared-head protection, rebuilt `engine-cache`, and ran it. It failed as expected with `in-service reclaim evicted the eligible shared head instead of the later reply state`. Restored the T8 predicate, rebuilt, and reran `engine-cache`; it passed.

```sh
git diff --check
```

Result: passed.

## Divergences and limits

- The requested `evidence/t7/findings.md` path does not exist in this worktree. Read the available T7 findings at `spec/inkling-studio-head-cache/findings.md` and the T7 finding embedded in `spec.md`.
- An initial build command using `-f dev/Makefile` failed because that makefile is included by the repository-root `Makefile` and the standalone invocation did not set up its compiler variables. The corrected root Makefile command above built all requested targets.
- An initial broad sabotage failed at the pre-existing generic shared-head assertion before reaching the new in-service case. The final sabotage preserved that earlier behavior and isolated the new T8 assertion as described above.
- No model was loaded; no service was started or stopped; Studio and live benchmarks were not used. Nothing was staged or committed.
