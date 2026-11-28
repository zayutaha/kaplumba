# Tasks

- [x] T1 — Luna and coordinator updated `runtime/engine/Cache.cpp` and `dev/tests/engine/engine_cache_test.cpp` in isolated Splash worktrees. The fixtures cover leased and idle same-branch descendants, exact identity, entry/byte cap, and fallback. Source commit: `668dc434eecb963ae4993d93e918b9bed532a227`.
- [ ] T2 — Coordinator reviews, sabotages/restores the exact predicate, runs `engine-cache`, `cache-property`, `persistent-cache`, and `kv-page-cache`; builds exact C++ candidate with verified unchanged Metal inputs and records build ID. Test: clear sabotage failure followed by pass, no trace symbols/default hot-path work, no model.
- [ ] T3 — Coordinator interleaves the four saved Studio turns on original and candidate, compares cached tokens/lost-state/TTFT/output, entries/bytes and native-engine footprint; verifies streaming and follow-up; restores original if any gate fails. Test: one model process at a time and Studio HTTP/API health after restoration.
