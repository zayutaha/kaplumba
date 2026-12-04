# Tasks

- [x] T1 — Add the fake-model scratch-release control and engine lifecycle regression (`TestExecutor.hpp`, `engine_memory_test.cpp`), then reclaim empty KV extents with one runway after successful prefill-scratch release (`runtime/engine/Engine.cpp`). Temporarily disable the hook to prove the regression fails; restore it, run the engine/cache/pool suites, update notes and this checklist, then commit. Splash commit: `4956d35`.
- [ ] T2 — Compare post-fix deterministic output and decode speed with the recorded baseline; update `implementation_notes.md` and this checklist with results and commit hash.
