# Tasks

- [x] T1 — Luna and coordinator updated `runtime/engine/Cache.cpp` and `dev/tests/engine/engine_cache_test.cpp` in isolated Splash worktrees. The fixtures cover leased and idle same-branch descendants, exact identity, entry/byte cap, and fallback. Source commit: `668dc434eecb963ae4993d93e918b9bed532a227`.
- [x] T2 — Coordinator sabotaged/restored the exact predicate, passed `engine-cache`, `cache-property`, `persistent-cache`, and `kv-page-cache`, and built the trace-free candidate with unchanged verified Metal libraries. Candidate build: `src-d3da8e9a19bf9eb3ea80c4cada52382b0865ad7aafd344e1a5ec92941919049f`; details in `implementation_notes.md`.
- [ ] T3 — Coordinator interleaves the four saved Studio turns on original and candidate, compares cached tokens/lost-state/TTFT/output, entries/bytes and native-engine footprint; verifies streaming and follow-up; restores original if any gate fails. Test: one model process at a time and Studio HTTP/API health after restoration.
