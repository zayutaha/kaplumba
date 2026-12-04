# Tasks

- [ ] T1 — Add a failing synthetic engine lifecycle regression and fake-model scratch-release control (`TestExecutor.hpp`, `engine_memory_test.cpp`). Test with the focused engine test binary; prove the new case fails before the runtime fix.
- [ ] T2 — Reclaim empty KV extents with one runway after successful prefill-scratch release (`runtime/engine/Engine.cpp`); run focused engine tests and the existing cache/elastic-pool suites. Commit separately.
- [ ] T3 — Compare post-fix deterministic output and decode speed with the recorded baseline; update `implementation_notes.md` and this checklist with results and commit hashes.
