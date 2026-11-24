# Spec 108 Task Checklist — Reader Worker Polling & Low-Latency Wake

- [ ] **T01: Create isolated worktree `~/.kaplumba/dev/wt-108-reader-spin`**
  - Branch from `agent/101-lock` (`ffc3a09`).
  - Set up isolated build directory `build-108/`.
  - Verify baseline clean build.

- [ ] **T02: Implement `workSerial_` and bounded spin-wait in `SsdReaders`**
  - Files: `runtime/model/SsdReaders.hpp`, `runtime/model/SsdReaders.cpp`.
  - Add `workSerial_` counter advanced on every work addition/completion.
  - Parse `SPLASH_READER_SPIN_US` (default 0).
  - In `readerLoop()`, add spin-wait loop with `mutex_` unlocked before `wake_.wait(lock)`.

- [ ] **T03: Unit tests and AGENTS.md §3.4 sabotage verification**
  - File: `dev/tests/engine/ssd_readers_test.cpp`.
  - Test spin-wait dispatch, termination, and rapid wakeup.
  - Sabotage test assertion, observe runner failure with diagnosable message, revert sabotage, and confirm pass.

- [ ] **T04: Build release binary `build-108/splash`**
  - Compile with `-j8` in worktree.
  - Commit changes to branch `agent/108-reader-spin`.

- [ ] **T05: Create verification & benchmark harness `bench/run108.py`**
  - File: `spec/ideas-25tps/108-reader-spin-poll/bench/run108.py`.
  - Phase 1: 4-scenario greedy exactness verification (`short`, `chat4`, `mid`, `paste5k`) + sabotage proof.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` comparing BASE (`spin=0`) vs SPIN500 (`spin=500`) vs SPIN1000 (`spin=1000`).

- [ ] **T06: Execute evaluation suite via `gpujob.py`**
  - Run `gpujob.py` job `s108-eval`.
  - Record results in `evidence/run108_results.json`.

- [ ] **T07: Analyze results and document verdict**
  - Update `implementation_notes.md` with numbers, latency findings, and verdict.
  - Mark `tasks.md` completed.
  - Commit spec folder in main repo.
