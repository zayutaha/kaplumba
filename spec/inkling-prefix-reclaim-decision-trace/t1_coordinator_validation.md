# T1 coordinator validation

## Review and correction

Luna's initial report is retained in `t1_worker_report.md`. Its first assertion failed because it expected `chain_length:64` for a 64-token test prompt; the trace field counts KV blocks, so the correct value was 1. The saved trace showed the decision event itself was emitted. I corrected the expectation and extended the measured-prefix fixture to cover both the T5 preferred-victim path and the all-protected fallback path.

The preference fixture proves two same-cache facts: at 2,912 tokens the common salted prefix has a leased deeper descendant at 2,944, and an unrelated eligible state is selected as the victim. The fallback fixture creates two unrelated 1,024-token states, each with a leased deeper descendant; both are protected by the T5 predicate, so reclaim records its oldest-candidate fallback while still making progress.

## Fail-then-pass evidence

- With the test expecting `fallback_sabotaged`, the focused trace test failed: `engine cache tests failed: all-protected fixture did not record fallback after a leased-prefix comparison` (exit 1).
- After restoring the correct `fallback` expectation, the diagnostic `engine-cache` test passed.
- The test also drives the new reclaim-decision writer past the record cap and asserts the configured record/byte limit plus a `trace_incomplete` marker.

## Commands and results

Diagnostic fixture:

```bash
make BUILD=/tmp/inkling-prefix-reclaim-t1-build \
  ENGINE_TEST_CXXFLAGS='-std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -DSPLASH_CACHE_LIFECYCLE_TRACE' \
  /tmp/inkling-prefix-reclaim-t1-build/engine-tests/engine-cache
/tmp/inkling-prefix-reclaim-t1-build/engine-tests/engine-cache
```

Result: `engine cache tests passed`.

Default regressions built and passed: `engine-cache`, `cache-property` (40 plain + 400 windowed seeds), `kv-page-cache`, and `persistent-cache`. `nm -gU /tmp/inkling-prefix-reclaim-default/engine-tests/engine-cache | rg 'CacheLifecycleTrace|recordReclaimDecision'` returned no symbols. `git diff --check` passed.

## Source and service state

- Splash commit: `c3e4c83` (`spec/inkling-prefix-reclaim-decision-trace T1: trace reclaim choices`) on `codex/inkling-prefix-reclaim-decision-trace`.
- The default selection path remains in a `#else` block with the original early-return loop; candidate enumeration/JSON formatting exists only in trace-enabled diagnostic builds.
- No model, server, browser, or live request was used in T1. The active service remains the original Inkling build and configuration.
