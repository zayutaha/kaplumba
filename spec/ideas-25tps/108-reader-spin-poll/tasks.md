# Spec 108 Task Checklist — Reader Worker Polling & Low-Latency Wake

- [x] **T01: Create isolated worktree `~/.kaplumba/dev/wt-108-reader-spin`**
  - Branch from `agent/101-lock` (`ffc3a09`).
  - Set up isolated build directory `build-108/`.
  - Verified baseline clean build.

- [x] **T02: Implement `workSerial_` and bounded spin-wait in `SsdReaders`**
  - Files: `runtime/model/SsdReaders.hpp`, `runtime/model/SsdReaders.cpp`.
  - Added atomic `workSerial_` counter advanced on every work addition/completion.
  - Implemented `SPLASH_READER_SPIN_US` environment parser (default 0).
  - Added bounded spin-wait loop with `mutex_` unlocked and `__builtin_arm_isb(15)` CPU pause instruction before falling back to `wake_.wait(lock)`.

- [x] **T03: Unit tests and AGENTS.md §3.4 sabotage verification**
  - File: `dev/tests/engine/ssd_readers_test.cpp`.
  - Added `readerSpinWaitWakesPromptlyOnWorkArrival()` covering configuration, work serial advancement, multi-task dispatch, and pool destruction.
  - Sabotaged test assertion; confirmed diagnostic failure (`FAIL: SABOTAGE: forced failure checking workSerial invariant`). Reverted sabotage and confirmed clean pass (`ssd_readers_test: PASS`).

- [x] **T04: Build release binary `build-108/splash`**
  - Compiled release binary with `-j8` to `build-108/splash`.
  - Committed changes to branch `agent/108-reader-spin` (`2bbf4ae`).

- [x] **T05: Create verification & benchmark harness `bench/run108.py`**
  - File: `spec/ideas-25tps/108-reader-spin-poll/bench/run108.py`.
  - Phase 1: 4-scenario greedy exactness verification (`short`, `chat4`, `mid`, `paste5k`) + sabotage proof.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` comparing BASE (`spin=0`) vs SPIN500 (`spin=500`) vs SPIN1000 (`spin=1000`).

- [x] **T06: Execute evaluation suite via `gpujob.py`**
  - Ran `gpujob.py` job `s108-eval`.
  - Verified 100% bit-for-bit greedy output match across 4 scenarios.
  - Measured 12.82 tok/s on SPIN500 (+2.40% vs BASE 12.52 tok/s) with spread collapsing to 0.03 tok/s.
  - Recorded results in `evidence/run108_results.json`.

- [x] **T07: Analyze results and document verdict**
  - Updated `implementation_notes.md` with numbers, latency findings, and ACCEPT verdict.
  - Marked `tasks.md` completed.
  - Committed spec folder in main repo.
