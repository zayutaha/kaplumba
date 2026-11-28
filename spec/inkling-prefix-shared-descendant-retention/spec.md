# Preserve shared prefix states with leased descendants

## Goal

Change Splash's bounded composite-state reclaim preference so it can preserve a long shared prompt state while any reusable deeper state still exists, whether that descendant is actively leased during generation or idle after a completed reply. The T3 trace shows that a leased descendant can be preserved during a request, then the 2,912-token shared state is reclaimed immediately after the lease ends. This still causes the next settings variant or chat turn to reread the prompt. Preserve the shared state when any eligible alternative victim exists, including a state on the same branch. Keep the existing cache entry/byte limits and ensure reclamation still falls back when every candidate is protected.

## Non-goals / restrictions

- No new state entries/bytes, cache slots, pinning, memory quotas, persistent disk writes, or waiting that blocks reclaim.
- Do not change token/image/salt identity, model, weights, KV values, sampler, state values, output math, or Thinking semantics.
- Do not modify the Studio prompt/template or hide a genuine cache miss in the UI.
- No extra hardware, cloud, external storage, or llama.cpp.
- One model process only; workers do not load a model. Coordinator owns all live A/B and service restarts.
- Do not deploy unless exact source/build identity, cache tests, live cache sequence, Studio behavior, and memory limits pass.

## Requirements

1. Use the T3 diagnostic event as the regression geometry: a state at a ≥32-block common prefix, a deeper descendant state that may be leased or idle after reply completion, and another reclaimable state whose chain contains the shared prefix.
2. Preserve the shared prefix while any resident descendant state remains and an alternative reclaimable state exists, even if that alternative is on the same branch. Do not treat token/salt-related states from another prompt identity as equivalent; exact identity remains enforced by KV lookup.
3. If all alternative candidates are protected or unavailable, choose the existing bounded fallback and continue reclaim. Do not add pins or slots.
4. Add actual `Cache` fixtures for the related-branch case, unrelated-victim behavior, all-protected fallback/progress, exact salt/token isolation, linear/no-branch LRU behavior, and resume-point/pinned-state invariants.
5. Prove the test reaches the exact reclaim preference: sabotage the protection predicate and observe a clear test failure, restore, and rerun all relevant cache regressions.
6. Build an isolated C++ candidate against the exact served Splash source. Reuse prebuilt Metal libraries only after verifying every Metal input is identical and recording both hashes. No Metal kernel or math changes are in scope.
7. Run interleaved one-process Studio baseline/candidate replays of the four saved settings-toggle prompts. Record cached tokens, `lost_state`, TTFT, outputs, cache entries/bytes, pressure, and native-engine `phys_footprint`. Reject any quality/output mismatch, cache/memory growth, or UI/runtime regression.
8. Restore the original engine/configuration if any gate fails. If the candidate passes, keep it isolated until its source/build identity and Studio verification are recorded; no user-visible performance claim without the repeated live result.
9. Report that the separate 2,912-token capture refusal observed in T3 is not fixed by this reclaim-policy change.

## Acceptance criteria

- In both active-lease and post-reply fixtures, reclaim preserves the 2,912-token shared state while removing an eligible related descendant state; the alternate prompt resumes from the exact shared boundary.
- Token or salt mismatch resumes at 0; existing LRU, pins, and resume-point behavior remain intact.
- When all candidates are protected/in use, reclaim falls back and makes progress once a lease is released.
- The focused test fails under predicate sabotage and passes after restoration; relevant cache regressions pass.
- Candidate live replay increases cache reuse without increasing cache entries/bytes or `phys_footprint`; all four Studio requests stream/follow up on the same model.
- Original service remains healthy and configuration is restored unless the isolated candidate demonstrably passes all gates.

## Open questions

None. If the only way to preserve the shared state adds memory or blocks reclamation, stop and report the constraint.
