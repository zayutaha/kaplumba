# Tasks: `multi-tab-kv`

- [x] **T1:** Engine `Cache::purge` segmented keep list with per-segment salt (`runtime/engine/Cache.cpp`, doc in `runtime/engine/Protocol.hpp`) in worktree `~/.kaplumba/work/multi-tab-kv` (branch `multi-tab-kv` from `7fd28e5`). Test: new `testPurgeKeepsEverySegmentChain` in `dev/tests/engine/engine_cache_test.cpp` (two chains kept, others erased; per-segment salts; single-chain form unchanged; truncated header ignored; busy refused); sabotage = keep first segment only. Done: engine commit `18c25d0` (branch `multi-tab-kv`).
- [x] **T2:** Build `build/splash` + `engine-cache`, `protocol`, `engine` test binaries; run them. No deploy yet. Done: engine-cache, cache-property, persistent-cache, protocol (golden), engine 498/498 pass; `build/splash` = `src-68c3ba9f50da…`.
- [ ] **T3:** Gateway policy module `server/studio_kv_leases.py` (LeaseBook, policy, salt hash, token join, Purger with retry/debounce/idle tick). Test: `spec/multi-tab-kv/test_kv_leases.py` with fake clock/backend; sabotage checks.
- [ ] **T4:** Gateway routes in `studio_gateway.py` (`GET /studio/kv/lease` SSE, `POST /studio/kv/keep`, `POST /studio/kv/release`, completion tracking). Test: HTTP test against a gateway on a spare port with a fake backend.
- [ ] **T5:** `studio.html`: lease EventSource, `reportKeep`, replace `purgeSharedPrefix` calls, report after replies, `pagehide` beacon. Test: syntax check + browser run against T4 test gateway.
- [ ] **T6:** Deploy: back up, install engine binary into `~/.kaplumba/studio-runtime/engine/splash`, gateway/page into `stack-s93` (+ mirror), restart the Studio service once; verify `/status` build id and purge counters.
- [ ] **T7:** Live acceptance (spec scenarios 1–5) with isolated headless browser tabs; record numbers.
