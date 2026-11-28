# Plan

## Architecture and data flow

Extend the existing `SPLASH_CACHE_LIFECYCLE_TRACE` instrumentation in the diagnostic Splash source. The default engine retains no trace code. The diagnostic build records one bounded event for each relevant state candidate while `preferredState` determines its result. The coordinator then replays the already-saved Studio inputs through a single diagnostic model process.

```text
cache candidates + lease/descendant facts
                 ↓ diagnostic-only bounded events
saved Studio turns → trace completeness → T5 trigger reached?
                 ↓
restore original engine; report only (no policy change)
```

## File/module touchpoints

- `runtime/engine/Cache.cpp`: `preferredState` and the existing trace event call sites.
- `runtime/engine/Cache.hpp`: compile-time-only trace helper declarations if needed.
- `dev/tests/engine/engine_cache_test.cpp`: actual cache reclaim fixture and trace assertions.
- `spec/inkling-prefix-state-retention/`: T5 candidate behavior and failed live gate.
- `spec/inkling-prefix-state-diagnosis/evidence/t2/lifecycle.jsonl`: complete replay; lacks candidate lease/set data.
- `spec/inkling-studio-options-visuals/evidence/t1e-20261129/`: saved original four request bodies and token arrays.

## Interfaces and formats

Only the opt-in diagnostic JSONL format changes. Include a stable event name and explicit numeric fields for candidate block id, chain length, in-use flag, leased descendant id, unrelated eligible state flag, and selection reason. Maintain the current fixed record/byte cap and incomplete marker; never include tokens, prompts, tool calls, or message content. Production APIs and cache state formats remain unchanged.

## Sequencing

1. T1: Luna implements the event and real-cache fixture in an isolated Splash worktree; no model/service run.
2. T2: coordinator reviews, sabotages/restores, runs tests, builds diagnostic engine with verified parent Metal artifacts, and records build identity.
3. T3: coordinator runs one-process Studio replay, validates trace and UI, then restores the original engine and verifies configuration.

## Risks and fallbacks

- Candidate enumeration may exceed the trace cap if emitted for every reclaim decision. Keep event scope to state choices and preserve an incomplete marker; an incomplete live trace is not accepted.
- Trace instrumentation can accidentally throw or change default build identity. Use compile-time exclusion and the existing no-throw recorder path; compare default symbols and build identity.
- The saved sequence may not reproduce a lost-state miss. A complete trace still describes policy decisions in that replay, but cannot prove a trigger for an event that did not recur; report that limitation.
- The host lacks Apple's Metal compiler. Since this is C++-only, diagnostic engine build may reuse shader libraries only if all inputs match; otherwise stop before model launch.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–4 instrumentation and fixture | T1, T2 |
| 5 sabotage and regressions | T2 |
| 6 exact build/shader provenance | T2 |
| 7 live replay and restore | T3 |
| 8 attribution-only report | T3 |
