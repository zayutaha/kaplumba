# T2 coordinator validation

## Fail-then-pass

- Deliberately changed the all-protected fixture expectation from `fallback` to `fallback_sabotaged`; the focused test failed with `all-protected fixture did not record fallback after a leased-prefix comparison` (exit 1).
- Restored `fallback`; the trace-enabled focused `engine-cache` test passed. The fixture also checks the new decision-event record cap and incomplete marker.
- Default regressions passed: `engine-cache`, `cache-property` (40 plain + 400 windowed seeds), `kv-page-cache`, and `persistent-cache`. `nm -gU /tmp/inkling-prefix-reclaim-default/engine-tests/engine-cache | rg 'CacheLifecycleTrace|recordReclaimDecision'` returned no symbols. `git diff --check` passed.

## Diagnostic engine provenance

- Source worktree: `/tmp/inkling-prefix-reclaim-decision-trace`, Splash commit `c3e4c83`.
- `diff -qr` reported no changed files across the 118 `runtime/metal/` inputs compared with `/tmp/inkling-prefix-state-diagnostic-t2`.
- Reused parent `splash.metallib` SHA-256 `eb4f453e238e9b62f2d91ca5813406974c04cf716eab1e6c9339da4954483694` and `host-step.metallib` SHA-256 `8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a`.
- The Mac has Command Line Tools but no `metal` compiler. Built only the isolated diagnostic C++ engine, overriding just the already-verified metallib targets:

```bash
make BUILD=/tmp/inkling-prefix-reclaim-diag \
  ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -DSPLASH_CACHE_LIFECYCLE_TRACE' \
  ENGINE_OBJCXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -DSPLASH_CACHE_LIFECYCLE_TRACE -fobjc-arc' \
  -o /tmp/inkling-prefix-reclaim-diag/splash.metallib \
  -o /tmp/inkling-prefix-reclaim-diag/host-step.metallib all
```

- Candidate: `/tmp/inkling-prefix-reclaim-diag/splash`, build ID `src-18d2e1eee1a51f837edd3d513744903d3178d2627b2e13bbb7a87a93a24b6c93`; the `dev/tools/build_identity.py check` command using production constants returned `verified: true`.
- No model, service, browser, or live request ran in T2. Original service remains running.
