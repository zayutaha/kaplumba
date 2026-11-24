# Spec 107 Task Checklist — Lookahead Prefetch Row Discounting

- [ ] **T01: Create isolated worktree `~/.kaplumba/dev/wt-107-row-discount`**
  - Branch from `agent/101-lock` (`ffc3a09`).
  - Set up isolated build directory `build-107/`.
  - Verify clean baseline build.

- [ ] **T02: Implement `lookaheadRowDiscount()` & table in `ExpertLookahead.hpp`**
  - Files: `runtime/model/ExpertLookahead.hpp`.
  - Parse `SPLASH_LOOKAHEAD_ROW_DISCOUNT` (default `1.0f`, valid range `(0.0f, 1.0f]`).
  - Precompute 8-element static array for `rowWeights` and `weightScales`.

- [ ] **T03: Integrate row discounting in `ExpertStore::rankedExperts`**
  - File: `runtime/model/ExpertStore.cpp`.
  - Replace flat `100.0f` with `rowWeights[row % SPLASH_TARGET_VERIFY_ROWS]` and scale routing weights by `weightScales[row % SPLASH_TARGET_VERIFY_ROWS]`.

- [ ] **T04: Unit tests and AGENTS.md §3.4 sabotage verification**
  - File: `dev/tests/engine/expert_lookahead_test.cpp` (or `dev/tests/engine/expert_store_test.mm`).
  - Test discount table computation and ranking ordering.
  - Sabotage test: deliberately corrupt discount factor or invert order, verify failure with diagnostic message, revert.
  - Full `test-engine-cpu` test suite pass.

- [ ] **T05: Build release binary `build-107/splash`**
  - Compile release binary with `-j8`.
  - Commit changes to branch `agent/107-row-discount`.

- [ ] **T06: Create verification & benchmark harness `bench/run107.py`**
  - File: `spec/ideas-25tps/107-lookahead-row-discount/bench/run107.py`.
  - Phase 1: 4-scenario greedy identity check (`short`, `chat4`, `mid`, `paste5k`) with sabotage assertion.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` comparing BASE (`gamma=1.0`) vs DISCOUNTED (`gamma=0.65`).

- [ ] **T07: Execute evaluation suite via `gpujob.py`**
  - Run `gpujob.py` job `s107-eval`.
  - Document results in `evidence/run107_results.json`.

- [ ] **T08: Complete documentation & commit**
  - Update `implementation_notes.md` with numbers, analysis, and verdict.
  - Mark `tasks.md` completed with commit hashes.
  - Commit spec folder to main repo.
