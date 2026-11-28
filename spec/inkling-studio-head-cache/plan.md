# Plan

## Architecture and data flow

Studio serializes messages and settings into the existing `/v1/chat/completions` API. Splash's frontend derives `head_tokens` from the initial system message and the tools rendered before later turns. The engine plans a composite state at that head boundary; `Cache` retains the state and the KV blocks it restores through. Current live traces show the longer state can be reclaimed after a reply, while a newer resume point stays protected. The change must keep the reusable head within the same bounded state cache and allow the option-specific newest state to be reclaimed under pressure.

```text
current: [stable system/tools head][option policy][chat tail]
         head state is reclaimed; newest option state stays
         next toggle → reread full prompt

target:  [stable system/tools head][option policy][chat tail]
         head state stays; newest option state may be dropped
         next toggle → reuse exact head, prefill short suffix
```

## File/module touchpoints

- `server/frontend.py::_head_tokens`: computes the head ending before the first non-system/tool-rendered turn; read-only audit unless tests prove the head changes across toggles.
- Splash `runtime/engine/Engine.cpp` and `EngineMemory.cpp`: `headBoundary`, `keepsCheckpoint`, state-boundary planning, and capture reservation order.
- Splash `runtime/engine/Cache.cpp` and `StateCache.cpp`: resume-point and shared-head reclaim preference under the existing entry/byte cap.
- Splash `dev/tests/engine/engine_memory_test.cpp` and `engine_cache_test.cpp`: exact capture/reclaim/failure fixtures.
- `spec/inkling-studio-options-visuals/evidence/t1e-20261129/request-bodies.json`: saved Studio bodies.
- `spec/inkling-prefix-shared-descendant-retention/evidence/t3/`: matched runs showing the live failure and the unchanged original service.

## Interfaces and formats

No public API, request wire format, prompt, persistence format, or cache quota changes are planned. The existing `head_tokens` field and exact KV token/image/salt identity remain authoritative. The only permitted reclamation trade-off is between the system/tools head state and a newer option-specific state in the same bounded cache.

## Sequence

1. T1: Luna performs a read-only audit of exact frontend head calculation, saved request token prefixes, and C++ state planning; it writes a source-level handover report without loading the model.
2. T2: Luna implements the memory-neutral head-first capture/reclaim policy and exact failure/identity tests in its isolated worktree.
3. T3: coordinator reviews/sabotages/restores the condition, runs engine-memory and cache regression suites, builds a trace-free Splash candidate with verified unchanged Metal inputs.
4. T4: coordinator runs the first fixed-seed original/candidate Studio sequence through the existing gateway. If any request misses the shared head, stop the candidate run and restore the original immediately.
5. T5: Luna performs a read-only audit of the failed live candidate's request/counter evidence against its marker and reclaim paths. The report confirms aggregate counters cannot identify the exact removal path.
6. T6: Luna adds compile-time-gated state lifecycle trace records at capture reservation, publication, reclaim decision, KV-chain removal, and state erase. No policy changes and no default-build trace code.
7. T7: coordinator runs one fixed-seed saved Studio sequence against the trace build, records trace + SSE, restores the packaged original, and identifies the exact failed boundary.
8. T8: after T7 evidence, amend this spec with the proven cause, then implement only that bounded correction and rerun regressions plus interleaved live acceptance.

## Risks and fallbacks

- If saved settings alter the head itself, the cache cannot reuse it safely; keep the cache exact and amend the prompt layout so only the suffix changes.
- Head capture may be denied when no current bounded resource can satisfy its reservation. Do not overcommit; report that limit and keep the original.
- Evicting the newest option-specific state can add short-suffix prefill to a later follow-up. This is the chosen trade-off for avoiding full system-prefix prefill; output values must remain identical.
- A latest state used by active work, a pin, or a pending write is never evicted. The existing bounded fallback remains non-blocking.
- No Xcode Metal compiler is installed. This C++-only candidate may reuse prebuilt shader libraries only after verifying all Metal inputs match and both library hashes are recorded.
- The first candidate (`src-eb55982a87625201e3ab6e7411b906f8083d02699510545f63e8d2869bc107a6`) did not improve live reuse: request 3 and 4 still had `lost_state=true`. It was not deployed; the packaged backend `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` was restored. See `evidence/t4/`.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 exact common head audit | T1 |
| 2–4 retention/capture/identity/fallback | T1, T2, T3 |
| 5 real engine/cache and edge tests | T1, T2 |
| 6 sabotage and regression suites | T3 |
| 7 three-repeat one-process Studio A/B | T4 |
| 8 output, memory, UI acceptance and restoration | T4 |
| 9 early rejection and source-level diagnosis after a live miss | T4, T5 |
| 10 diagnostic trace is compile-time gated and content-safe | T6, T7 |
