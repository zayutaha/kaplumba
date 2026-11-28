# Technical plan

## Architecture and data flow

Use only committed live evidence from `/Users/zayaantaha/coding/kaplumba/spec/inkling-studio-options-visuals/evidence/t1e-20261129/` plus the build-matched Splash source at `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`. These paths are outside the Splash source worktree; read them by absolute path. Reconstruct request token prefixes and cache status, then follow the corresponding cache operations from prompt token block admission through state publication and reclaim to lookup result. Compare this trace against T1's isolated `CacheFixture` and T2's same-process live A/B.

```text
saved request/token IDs -> KV blocks -> composite-state publish/capture
                       -> reclaim/branch topology -> next request lookup
```

## File/source touchpoints

- `/Users/zayaantaha/coding/kaplumba/spec/inkling-studio-options-visuals/evidence/t1e-20261129/request-bodies.json`: exact Studio request sequence.
- `/Users/zayaantaha/coding/kaplumba/spec/inkling-studio-options-visuals/evidence/t1e-20261129/rendered-token-arrays.json`: actual template token IDs and common boundary.
- `/Users/zayaantaha/coding/kaplumba/spec/inkling-studio-options-visuals/evidence/t1e-20261129/thinking-toggle-counters.json` and `cache-toggle-findings.md`: counters, TTFT and prior interpretation.
- `/Users/zayaantaha/coding/kaplumba/spec/inkling-prefix-state-retention/implementation_notes.md`: T1 fixture result and T2 live A/B.
- `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/runtime/engine/Cache.cpp`: lookup, state publication, reclaim walk.
- `runtime/engine/StateCache.cpp` and `KvCache.cpp`: state ownership, identity, branch/block lifecycle.
- `spec/inkling-prefix-state-retention/implementation_notes.md`: T1 cache fixture result and T2 failed live A/B.

## Sequence

1. Verify the evidence is from original build `src-0fd8c23...` and the same normalized request sequence. The production source commit is `d40c250ff248938edebdb91fb6124514e32daeaa`. Build identity recomputation from this source using its Makefile production constants matched the active engine at `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`; generated identity files for the check are `/tmp/prefix-id-header.hpp` and `/tmp/prefix-id-stamp.json`.
2. Trace functions and guards that decide publication boundary, capture, invalidation, reclaim, and restore eligibility.
3. Identify which diagnostics distinguish causes and which missing counters prevent attribution.
4. Compare the actual lost-state request boundary and branch topology with T1's fixture.
5. Write one report with facts, deductions, unknowns, and the next test's explicit pass/fail outcomes. Do not modify source, load a model, or run the live service.

## Risks and fallbacks

- Aggregate counters may be insufficient to identify a victim; report this as unresolved rather than guessing.
- Current code may not publish a state at every 32-token boundary; verify actual publication rules before proposing a keeper policy.
- Disk cache is disabled and the tested SSD tier had zero usable capacity under the volume reserve; do not assume disk recovery.
- If source identity cannot be mapped to the saved token sequence, stop at the narrowest defensible conclusion and describe the missing evidence.
- The main project and Splash source checkout are separate repositories. A missing relative path in the Splash worktree is not evidence that the input is absent; use the absolute paths above.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–4 Exact evidence and lifecycle trace | T1 |
| 5 Bounded diagnostic recommendation | T1 |
| 6 Conservative evidence boundaries | T1 |
