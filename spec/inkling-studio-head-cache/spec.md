# Preserve Studio's exact system prefix under memory pressure

## Goal

Keep the exact shared system/tools prefix reusable across Search, Tools, and Thinking variants on the existing bounded state cache. When memory pressure forces a choice between that common head state and a newer option-specific reply state, prefer the head state; the newer turn can replay only its short suffix. Keep the existing memory and cache limits, and preserve model outputs exactly.

## Non-goals / restrictions

- No added state slots, cache bytes, memory quota, or peak footprint.
- No changes to weights, KV values, sampling, model math, prompt-visible setting text, output semantics, or chat history.
- No KV quantization, approximate state reuse, stale prefix matches, or skipped tool/search/thinking policy enforcement.
- No extra hardware, cloud, external storage, llama.cpp, or second model process.
- Do not hide or falsify a real cache miss in Studio.
- Do not deploy unless source/build identity, cache tests, exact output comparison, Studio behavior, and native process footprint pass.

## Requirements

1. Measure the four saved Studio requests' exact common head tokens, cache salt, and identity. Option changes must remain after that exact common prefix; otherwise stop and amend the Studio prompt design before implementation.
2. Under memory pressure, preserve the reusable head state ahead of a newer option-specific resume state when both cannot fit. Use the same existing entry/byte limits; the policy may evict the newest composite state so the next request replays only the suffix from the head.
3. Give the head boundary first claim on the existing state-buffer capacity when the current reservation order would otherwise drop it. Do not allocate an extra state buffer or retry indefinitely.
4. Preserve exact token, image, and salt identity. Different conversation content or salt must never reuse the head state. Keep pins and active reads safe; use the existing fallback if the head cannot be reserved or all candidates are protected.
5. Add real engine/cache tests for head capture under a constrained reservation, reuse across settings variants, eviction of the option-specific state, salt/token/image isolation, normal resume-point behavior without a shared head, cancellation/failure fallback, and unchanged entry/byte caps.
6. Sabotage the head-preference condition and prove the test fails with a clear cache-boundary assertion; restore it and run the relevant cache and engine-memory suites.
7. Run the saved Studio option-toggle sequence through the existing gateway on one model process at a time. Record cached tokens, `lost_state`, TTFT, output, cache entries/bytes, pressure, and `phys_footprint`; compare at least three serial runs per binary.
8. Require every request to reuse the exact shared head without `lost_state`, outputs to match the fixed-seed baseline, and candidate peak footprint/cache limits to be no higher than baseline. Restore the packaged original if any gate fails.
9. If the first candidate replay fails a cache-reuse gate, stop that candidate run immediately, restore the packaged backend, and trace the actual state-publication/reclaim path before revising policy. Do not infer success from the unit fixture alone.
10. Diagnostic lifecycle tracing must be compile-time gated and absent from the normal build; it may record state IDs/boundaries and decision reasons but must not record prompt text, token contents, or weaken identity checks.
11. On a state-unit reclaim, retain an eligible resident shared-head state even when an in-service memory claim sets `keepResumePoint=false`. This must use the already captured state and current cache limits; it must not allocate another state buffer or make an otherwise optional reply checkpoint mandatory.
12. Prove that the in-service reclaim keeps the exact head while dropping a later reply state, including with `keepResumePoint=false`; prove the unmodified behavior fails that assertion. Preserve exact token/image/salt identity and prove requests without an eligible matching head retain their prior fallback behavior.
13. Re-run the saved Studio toggle sequence after the correction. The thinking-on/off requests must resume from the retained 2,912-token head, report `lost_state=false`, and process only the unmatched suffix. Visible answer text must match the fixed-seed baseline. Keep memory/cache caps unchanged and demonstrate no increase in native process footprint.
14. Deploy the exact T8 candidate that passed T9 into the active Inkling backend package, preserving the current binary for immediate rollback. Verify the served engine build id is `src-163c9bca4d17094794180281152d73fe59e70c03ab29dcd2319e54713db81ce4`, the backend is ready, and Studio remains reachable. Recheck shared-head reuse after restart.

## Acceptance criteria

- The saved request bodies have an identical token/salt head prefix and option-policy changes occur after it.
- The constrained real-cache and engine-memory fixtures preserve the exact head while reclaiming only option-specific state, within the original cache limits.
- The correct candidate reuses the head on all four Studio turns, with no `lost_state`, no output mismatch, and no increase in cache bytes/entries or native `phys_footprint` across three serial repeats.
- An in-service `keepResumePoint=false` state-unit reclaim does not evict the eligible shared head; optional later checkpoints may be skipped instead of replacing that head.
- Original Studio chat streaming and follow-up remain healthy; the packaged backend is restored unless all gates pass.
- The active backend runs the T8 build proven in T9; the original binary remains available for rollback, and Studio is healthy after restart.

## Open questions

None. T7 proved the live cause: during request 3 the 2,912-token head was published at block 187, then an in-service state-buffer claim walked state units with `keepResumePoint=0` and erased block 187 to make room for a later reply checkpoint. Request 4 had the same 2,912-token prefix but no state to restore, so it processed the full prompt and reported `lost_state=true`. The trace build reproduced the miss on requests 3 and 4; the packaged backend was restored. T8 tests a memory-neutral rule to retain an eligible shared head on these in-service state-unit walks. Exact weights/KV, no quality loss, unchanged memory cap, and preserving the shared prefix remain fixed constraints.
