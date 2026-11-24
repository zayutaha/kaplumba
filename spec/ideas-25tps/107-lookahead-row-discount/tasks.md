# Spec 107 Task Checklist — Lookahead Prefetch Row Discounting

- [x] **T01: Create isolated worktree `~/.kaplumba/dev/wt-107-row-discount`**
  - Branch from `agent/101-lock` (`ffc3a09`).
  - Set up isolated build directory `build-107/`.
  - Verify clean baseline build.
  - Commit: `0101dbd`

- [x] **T02: Implement `lookaheadRowDiscount()` & table in `ExpertLookahead.hpp`**
  - Files: `runtime/model/ExpertLookahead.hpp`.
  - Parse `SPLASH_LOOKAHEAD_ROW_DISCOUNT` (default `1.0f`, valid range `(0.0f, 1.0f]`).
  - Precompute 8-element static array for `rowWeights` and `weightScales`.
  - Commit: `0101dbd`

- [x] **T03: Integrate row discounting in `ExpertStore::rankedExperts`**
  - File: `runtime/model/ExpertStore.cpp`.
  - Replace flat `100.0f` with `rowWeights[row % SPLASH_TARGET_VERIFY_ROWS]` and scale routing weights by `weightScales[row % SPLASH_TARGET_VERIFY_ROWS]`.
  - Commit: `0101dbd`

- [x] **T04: Unit tests and AGENTS.md §3.4 sabotage verification**
  - File: `dev/tests/engine/lookahead_row_discount_test.cpp`.
  - Sabotaged test assertion `require(discA < discB)`; verified diagnostic failure: `FAIL: SABOTAGE PROOF: row 0 must beat row 7 (discA=100.5 > discB=4.9)`.
  - Reverted sabotage: `lookahead_row_discount_test: PASS`.
  - Commit: `0101dbd`

- [x] **T05: Build release binary `build-107/splash`**
  - Compiled release binary with `-j8` (0 errors, 0 warnings).
  - Binary: `~/.kaplumba/dev/wt-107-row-discount/build-107/splash`.
  - Commit: `0101dbd`

- [x] **T06: Create verification & benchmark harness `bench/run107.py`**
  - File: `spec/ideas-25tps/107-lookahead-row-discount/bench/run107.py`.
  - Phase 1: 4-scenario greedy identity check (`short`, `chat4`, `mid`, `paste5k`) with sabotage assertion.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` comparing BASE (`gamma=1.0`) vs DISC65 vs DISC60.

- [x] **T07: Execute evaluation suite via `gpujob.py`**
  - Ran `gpujob.py` job `s107-eval` (`task-1826`, exit code 0).
  - Exact match verified: 4/4 MD5 matches (100% bit-for-bit identical across all arms).
  - Harness sabotage check passed: Deliberate corruption caught by assertion.
  - Benchmark result: BASE 12.66 tok/s vs DISC65 12.27 tok/s (-3.08%) vs DISC60 12.18 tok/s (-3.79%). Unused prefetch traffic increased by ~4.0 GB (+16.5%).
  - Full evidence recorded in `evidence/run107_results.json`.

- [x] **T08: Complete documentation & commit**
  - Updated `implementation_notes.md` with complete numbers, technical analysis, and negative verdict.
  - Marked all tasks in `tasks.md` completed.
  - Commit spec folder to main repo.
