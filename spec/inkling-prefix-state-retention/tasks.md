# Tasks

- [x] T1 — Luna implemented a bounded branch-aware state-reclaim preference and a real `CacheFixture` regression in `runtime/engine/Cache.cpp` and `dev/tests/engine/engine_cache_test.cpp`. Preserves exact token/salt identity and fallback; regression asserts 3 entries / 300 bytes → 2 / 200 while retaining the shared state. Focused cache, cache property, persistent cache, and KV page cache tests passed. Sabotage made the regression fail (`shared 0`); restored code passed. Commit in Splash worktree: `40abd851255c5f32a92dba3ad3c37c0ab419f0f5`. C++ targets built with Command Line Tools; no Metal compiler available. No live deployment or speedup claim.

Implementation begins after the committed spec, plan, and task checklist exist. Coordinator reviews and commits one task only after tests pass and notes are complete.
