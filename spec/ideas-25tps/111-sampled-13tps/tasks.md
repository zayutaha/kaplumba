# Tasks 111: Ordered Checklist

Every task must be implemented, exhaustively unit-tested (including mandatory `AGENTS.md §3.4` sabotage verification where test breaks upon invariant violation), logged in `implementation_notes.md`, and committed before starting the next task.

- [ ] **T1 — `SlotRecycler` exact `O(log N)` LRFU indexed min-heap**
  - Files: `runtime/model/SlotRecycler.hpp`, `runtime/model/SlotRecycler.cpp`, `dev/tests/engine/slot_recycler_test.cpp`
  - Intent: Replace `O(N)` `recent_` linked-list + `scoreOf_.find` scan in `lowestScore()` with an exact indexed min-heap ordered by `(potential, slotSeq)` (`slotSeq` assigned monotonically on `append(slot, Recent)` to match `recent_` age tie-breaking bit-for-bit). Maintain heap invariants in `vote`, `touch`, `claim`, `evict`, `free`, `reset`, `resize` with zero allocation after construction.
  - Verification: Differential randomized fuzz parity against linear reference (`evict`, `touch`, `vote`, `pin`, `lease`, `free`, `reset`, `resize`), tie-breaking oldest-in-recent test, `claimsAllocateNothing` test, §3.4 sabotage proof (break tie-break or heap update, confirm failure, revert), CPU microbenchmark measurement.

- [ ] **T2 — `SsdReaders` 3-tier priority (`CriticalDemand > Demand > Speculative`)**
  - Files: `runtime/model/SsdReaders.hpp`, `runtime/model/SsdReaders.cpp`, `runtime/model/SsdReadRequests.hpp`, `dev/tests/engine/ssd_readers_test.cpp`, `dev/tests/engine/ssd_read_requests_test.cpp`
  - Intent: Add `Priority::CriticalDemand` ordered ahead of `Priority::Demand`, which stays ordered ahead of `Priority::Speculative`. Ensure `CriticalDemand` uses `kDemandReadTimeout`, passes demand quota/starvation checks (`!= Speculative`), and strictly dequeues ahead of both `Demand` and `Speculative`.
  - Verification: Unit tests for `CriticalDemand` preemption over `Demand` and `Speculative`, timeout handling in `makeSsdReadTask`, quota interaction, ASan/TSan `ssd-readers` + `ssd-read-requests`, §3.4 sabotage proof.

- [ ] **T3 — `ExpertStore` unblocked `SPLASH_PROJ_OVERLAP` critical path (`stage` + `stageDown`)**
  - Files: `runtime/model/ExpertStore.cpp`, `dev/tests/engine/expert_store_test.mm`
  - Intent: Submit `guReads` + `againGu` with `Priority::CriticalDemand` and `downReads` + `againDown` with `Priority::Demand`. Move `resolveDeferredDown()` and `launchEarly()` cleanly from `stage()` into `stageDown()` (storing `deferredDown` and `deferredBatch` on `ProjSplit`, clearing in `drainProj()`), so GPU `load(gu) + gate_up` starts immediately once `guBatch` + `againGu` complete while `resolveDeferredDown()` + `launchEarly()` execute inside `stageDown()` overlapped with GPU `gate_up` and SSD `downBatch`.
  - Verification: Run `expert-store --proj-overlap` and `expert-store --proj-overlap-lookahead`, add unit test covering deferred `z==2` retry + `launchEarly` sequencing + `CriticalDemand` gu priority + `drainProj()` cleanup, §3.4 sabotage proof.

- [ ] **T4 — Build Release `-Werror`, GPU measure `T1+T2+T3`, close any remaining gap to `>= 13.0 tok/s` median**
  - Files: TBD only if measured `tg4` median < `13.2 tok/s` (must update `spec.md`/`plan.md` first if any new mechanism is added)
  - Intent: Build `wt-111` Release (`BUILD=build-111`), run `gpujob.py` `tg4` sampled benchmark combining `T1+T2+T3` + lossless config (`MAX_ROWS=8`, `TEMP_SCALE=1.2`, `MATCH_PENALTIES=2`, `TOK1`, `AHEAD6`, `SPIN200`, `LRFU=2048`, `PACKED_MERGE=spec`, `4650M`), verify telemetry (`work_ms`, `gpu_ms`, `host_spin_gpu_ms`). If `< 13.2 tok/s` median, isolate and eliminate next critical-path bottleneck (commit separately after test + sabotage).

- [ ] **T5 — Full CPU & Metal regression suite**
  - Files: verified across all CPU and Metal unit test targets in `wt-111` (`-Werror`, `MTL_SHADER_VALIDATION=1`)
  - Intent: Run `slot-recycler`, `ssd-readers`, `ssd-read-requests`, `token-expert-table`, `packed-merge`, `expert-read-schedule`, `expert-store-capacity-plan`, `expert-store` (`--proj-overlap`, `--proj-overlap-lookahead`), `draft-selector`, `target-sampling`, `metal-backend` with `MTL_SHADER_VALIDATION=1` and check zero warnings/failures.

- [ ] **T6 — Final acceptance benchmark (`Phase 1` correctness + `Phase 2` interleaved `>= 3`-rep A/B)**
  - Files: package `~/.kaplumba/bin/stack-s111/` + `PROVENANCE.txt`
  - Intent: Run `gpujob.py` verifying: (1) `4/4` greedy MD5 bit-identity vs `stack-s110` (`short`, `chat4`, `mid`, `paste5k`) + sabotage MD5 diff proof + greedy throughput spot check; (2) interleaved `>= 3`-rep `tg4` A/B (`stack-s110` current `splash-chat` vs `stack-s111`) proving **`>= 13.0 tok/s` sampled median**, `cur_fp <= 9.720 GiB`, `peak_fp <= 10.620 GiB`, `0.0 MB` swap growth.

- [ ] **T7 — Deploy [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat), clean worktrees/scratch, finalize spec commit**
  - Files: `/Users/zayaantaha/.kaplumba/bin/splash-chat`, `spec/ideas-25tps/111-sampled-13tps/{tasks.md,implementation_notes.md}`
  - Intent: Update [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat) to use `~/.kaplumba/bin/stack-s111` + winning lossless flags, verify live CLI invocation, remove temporary `wt-111` and scratch scripts cleanly, update `implementation_notes.md` and `tasks.md`, commit in `kaplumba`.
