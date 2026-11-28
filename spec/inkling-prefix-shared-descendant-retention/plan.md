# Plan

## Architecture and data flow

Modify only the branch-aware candidate preference in Splash `Cache::nextUnit`. If a state has a resident descendant composite state, consider the prefix useful regardless of whether the descendant is actively leased or idle after a completed reply, and regardless of whether the alternative is a separate root or a descendant on the same branch. If no alternative candidate exists or every remaining candidate is protected, retain the current oldest-candidate fallback. The policy runs only during cache reclamation; entries and quotas remain unchanged.

```text
current: common 2912 state → 2944 state
         after reply, 2944 lease ends and is idle
         → common state is evicted → next toggle rereads

target:  common 2912 state is protected while any reusable descendant or alternative can be reclaimed
         → evict alternative; if all are protected, use existing fallback
```

## File/module touchpoints

- Splash `runtime/engine/Cache.cpp`: descendant-state protection and `preferredState` in `Cache::nextUnit`.
- Splash `dev/tests/engine/engine_cache_test.cpp`: measured-boundary active-lease and post-reply fixtures, plus LRU/pin/fallback regressions.
- `spec/inkling-prefix-reclaim-decision-trace/evidence/t3/lifecycle.jsonl`: exact live candidate 283 → leased descendant 286, `unrelated_eligible=false`, selected for eviction.
- `spec/inkling-prefix-reclaim-decision-trace/t3_replay_summary.md`: cache and TTFT results and separate capture refusal.
- `spec/inkling-performance-100tps/evidence/`: matched one-process baseline/candidate throughput and footprint if live cache gain is shown.

## Interfaces and formats

No public APIs, storage formats, or prompt bodies change. State identity remains the current exact KV block/token/image/salt identity. No cache quotas or buffer sizes change. The decision stays in the existing reclaim walk.

## Sequencing

1. T1: Luna changes only the reclaim condition and adds the T3-like active-lease fixture; coordinator extends it to the post-reply idle-descendant geometry, preserving fallback.
2. T2: coordinator reviews, sabotages/restores, runs focused plus cache regressions, builds exact isolated candidate with verified parent shader libraries.
3. T3: coordinator runs matched one-process baseline/candidate Studio replay, records state counts/bytes, cache results, output comparison, TTFT, pressure, and native process `phys_footprint`; restore the original if any gate fails.

## Risks and fallbacks

- Related states may not be individually reclaimable due active leases, writes, or resume-point rules. Candidate enumeration must use the same eligibility class as current reclaim; fallback must remain unchanged.
- Protecting more shared ancestors could change which branch state is evicted without increasing total bytes. Measure exact cache entries/bytes and memory at each step.
- T3 also found a capture cut at 2,912 tokens on the first request; retaining an uncaptured state cannot fix that event. Report the remaining limit honestly.
- The active toolchain lacks Apple's Metal compiler. This C++-only change can build with verified unchanged shader libraries; if source/flags require shader regeneration, stop before deployment.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–4 preservation, isolation, fallback tests | T1, T2 |
| 5 sabotage and regressions | T2 |
| 6 build provenance | T2 |
| 7 matched live A/B and memory | T3 |
| 8 restore/deploy gate | T3 |
| 9 report capture-cut limitation | T3 |
