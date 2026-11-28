# Technical plan

## Architecture and data flow

Use committed live evidence from `/Users/zayaantaha/coding/kaplumba/spec/inkling-studio-options-visuals/evidence/t1e-20261129/` plus the build-matched Splash source at `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`. These paths are outside the Splash source worktree; read them by absolute path. Reconstruct prompt token prefixes and cache status, then follow the corresponding cache operations from admission through state publication and reclaim to lookup. If static data cannot identify the stage, compile a separate diagnostics-only binary with bounded lifecycle tracing and replay the same request sequence through the existing one-model Studio path.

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
6. T2, if required: implement an opt-in trace isolated behind a compile-time flag, with a fixed record/byte cap and no default-build code or allocation. Record only capture scheduling/cuts/results, state publish acceptance/rejection, state removal reasons, and lookup results. Drop verbose per-KV-block publication events unless they relate to a state.
7. Add fixture tests for event content, cap marker without exception, and fail-then-pass. Build against the verified unchanged shader libraries; coordinator performs the model restart and live capture. A capped live sequence is incomplete and must not be interpreted.

## Risks and fallbacks

- Aggregate counters may be insufficient to identify a victim; report this as unresolved rather than guessing.
- Current code may not publish a state at every 32-token boundary; verify actual publication rules before proposing a keeper policy.
- Disk cache is disabled and the tested SSD tier had zero usable capacity under the volume reserve; do not assume disk recovery.
- If source identity cannot be mapped to the saved token sequence, stop at the narrowest defensible conclusion and describe the missing evidence.
- The main project and Splash source checkout are separate repositories. A missing relative path in the Splash worktree is not evidence that the input is absent; use the absolute paths above.
- A diagnostic binary may use the already-running model only after the coordinator stops it and confirms its engine lock is free. It must never coexist with the original.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–6 Source/evidence trace and bounded experiment design | T1 |
| 7–10 Opt-in instrumentation and live capture | T2 |
