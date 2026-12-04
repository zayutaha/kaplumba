# Tasks

- [x] T1 — Add the fake-model scratch-release control and engine lifecycle regression (`TestExecutor.hpp`, `engine_memory_test.cpp`), then reclaim empty KV extents with one runway after successful prefill-scratch release (`runtime/engine/Engine.cpp`). Temporarily disable the hook to prove the regression fails; restore it, run the engine/cache/pool suites, update notes and this checklist, then commit. Splash commit: `4956d35`.
- [ ] T2 — Compare post-fix decode speed with the recorded baseline at 13k, verify exact output with verification-all mode, and measure active decode at 16k (engine physical footprint ≤11.9 GiB; live KV ≤0.65 GiB). Update `implementation_notes.md` and this checklist with measurements and commit hash.
