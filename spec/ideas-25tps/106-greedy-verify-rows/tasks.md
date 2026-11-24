# Spec 106 Task Checklist — Greedy Verify Rows Cap & Dynamic Optimization

- [x] **T01: Create worktree `~/.kaplumba/dev/wt-106-greedy-rows`**
  - Branch from `agent/101-lock` (`ffc3a09`).
  - Set up isolated build directory `build-106/`.
  - Verify clean baseline build.
  - Status: Done.

- [x] **T02: Extend `VerifyRows` enum & CLI parser**
  - Files: `runtime/model/ModelFactory.hpp`, `runtime/engine/NativeArguments.cpp`.
  - Add `Fixed4`, `Fixed5`, `Fixed6` to `VerifyRows`.
  - Accept `"fixed4"`, `"fixed5"`, `"fixed6"` in `parseVerifyRows`.
  - Reject invalid entries (e.g. `"fixed7"`, `"fixed0"`).
  - Status: Done (`cc8b236`).

- [x] **T03: Add `SPLASH_VERIFY_GREEDY_MAX_ROWS` to `VerifyBudget`**
  - Files: `runtime/model/VerifyBudget.hpp`, `runtime/model/VerifyBudget.cpp`.
  - Parse `SPLASH_VERIFY_GREEDY_MAX_ROWS` (default 8, bounds 1..8).
  - Add getter `greedyMaxRows()`.
  - Status: Done (`cc8b236`).

- [x] **T04: Integrate greedy row clamping in `Runtime.cpp`**
  - File: `runtime/model/Runtime.cpp`.
  - Handle `Fixed4`, `Fixed5`, `Fixed6` in `switch (verifyRowsConfig)`.
  - In greedy mode (`!sampledBatch`), clamp `selectorMaximumRows[lane] = std::min(selectorMaximumRows[lane], verifyBudget->greedyMaxRows())`.
  - Status: Done (`cc8b236`).

- [x] **T05: Unit tests and AGENTS.md §3.4 sabotage verification**
  - File: `dev/tests/engine/native_arguments_test.cpp`.
  - Test valid parsing of `fixed4`, `fixed5`, `fixed6`.
  - Sabotage test: deliberately break parser expectation, run test, verify diagnostic assertion failure, revert.
  - Run full `test-engine-cpu` suite to ensure no regressions.
  - Status: Done (`cc8b236`). Sabotage confirmed failure: `native arguments tests failed: --verify-rows fixed4 was not parsed`.

- [x] **T06: Build release binary `build-106/splash`**
  - Compile optimized binary with `-j8`.
  - Commit changes to branch `agent/106-greedy-rows` (`cc8b236`).
  - Status: Done (`cc8b236`).

- [x] **T07: Create verification & benchmark harness `bench/run106.py`**
  - File: `spec/ideas-25tps/106-greedy-verify-rows/bench/run106.py`.
  - Phase 1: 4-scenario greedy identity check (`short`, `chat4`, `mid`, `paste5k`) with sabotage assertion.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` comparing BASE (`auto`) vs `fixed4`, `fixed5`, and `greedy_cap4`.
  - Status: Done.

- [x] **T08: Execute evaluation suite via `gpujob.py`**
  - Run `gpujob.py` job `s106-eval`.
  - Document results in `evidence/` and update `implementation_notes.md`.
  - Status: Done. Evidence recorded in `evidence/run106_results.json`. Capping/fixing greedy rows yields a negative result (-4.56% to -6.92% slowdown).
