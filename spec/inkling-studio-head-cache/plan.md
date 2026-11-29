# Plan

## Architecture and data flow

Studio serializes messages and settings into the existing `/v1/chat/completions` API. Splash's frontend derives `head_tokens` from the initial system message and the tools rendered before later turns. The engine plans a composite state at that head boundary; `Cache` retains the state and the KV blocks it restores through. T7 proved that an in-service state-buffer claim sets `keepResumePoint=false`; `Cache::kept` and `keptStates` then exclude even the eligible shared-head state, and reclaim it to make room for a later checkpoint. The correction must retain that existing head state on state-unit walks while allowing the later checkpoint to be skipped or reclaimed within the same bounded cache.

```text
current: [stable system/tools head][option policy][chat tail]
         in-service claim sets keepResumePoint=false
         eligible head state is reclaimed for later checkpoint
         next toggle → reread full prompt

target:  [stable system/tools head][option policy][chat tail]
         in-service claim keeps eligible head state
         later checkpoint may be skipped or dropped
         next toggle → reuse exact head, prefill short suffix
```

## File/module touchpoints

- `server/frontend.py::_head_tokens`: computes the head ending before the first non-system/tool-rendered turn; read-only audit unless tests prove the head changes across toggles.
- Splash `runtime/engine/Engine.cpp` and `EngineMemory.cpp`: `headBoundary`, `keepsCheckpoint`, state-boundary planning, and capture reservation order.
- Splash `runtime/engine/Cache.cpp`: align `kept` and `keptStates` so an eligible shared head is retained during state-unit walks even when `keepResumePoint=false`; retain the existing fallback when no eligible head exists.
- Splash `runtime/engine/StateCache.cpp`: existing shared-head eligibility and exact identity remain unchanged; tracing records the live decision only in diagnostic builds.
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
8. T8: retain the eligible shared head for state-unit walks regardless of `keepResumePoint`; add an in-service fixture proving a later state can be skipped/reclaimed without evicting the head. Sabotage the condition and observe the fixture fail. Run cache, Engine, property, persistence, and KV-page regressions.
9. T9: run three interleaved original/candidate saved Studio sequences through the existing gateway. Compare prefix reuse, `lost_state`, visible output, cache size, and native `phys_footprint`; restore the packaged original if any run misses or exceeds the memory gate.
10. T10: after T9 passes, install its exact T8 binary into the active package's `engine/splash`, preserving the original as a rollback file. Restart only the backend, confirm the embedded and served build ids, readiness, Studio HTTP response, and one saved shared-prefix follow-up. Restore the original and restart if any check fails.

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
| 2–4 retention/capture/identity/fallback | T1, T2, T3, T8 |
| 5 real engine/cache and edge tests | T1, T2, T8 |
| 6 sabotage and regression suites | T3 |
| 7 three-repeat one-process Studio A/B | T9 |
| 8 output, memory, UI acceptance and restoration | T9 |
| 9 early rejection and source-level diagnosis after a live miss | T4, T5, T7 |
| 10 diagnostic trace is compile-time gated and content-safe | T6, T7 |
| 11–13 in-service head retention, failure-proof, and live acceptance | T8, T9 |
| 14 active deployment, rollback, and post-restart health | T10 |
