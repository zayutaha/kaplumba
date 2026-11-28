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

## Acceptance criteria

- The saved request bodies have an identical token/salt head prefix and option-policy changes occur after it.
- The constrained real-cache and engine-memory fixtures preserve the exact head while reclaiming only option-specific state, within the original cache limits.
- The correct candidate reuses the head on all four Studio turns, with no `lost_state`, no output mismatch, and no increase in cache bytes/entries or native `phys_footprint` across three serial repeats.
- Original Studio chat streaming and follow-up remain healthy; the packaged backend is restored unless all gates pass.

## Open questions

The first shared-head policy candidate passed unit/regression suites and built with unchanged Metal inputs, but the first live Studio sequence still reported `lost_state` on requests 3 and 4. The original backend is restored. T5 source audit confirmed the current B1 artifacts cannot identify whether the head was captured/marked or removed by an alternate reclaim path. Open question: which exact live state or KV removal path caused the miss? T6 adds compile-time-gated lifecycle diagnostics; T7 captures one trace sequence before any further policy change. Exact weights/KV, no quality loss, unchanged memory cap, and preserving the shared prefix remain fixed constraints.
