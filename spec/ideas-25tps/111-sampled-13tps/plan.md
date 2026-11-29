# Plan 111: Technical Design

## 1. Architecture & Data Flow

In sampled multi-turn `splash-chat` decode (`nothink`, `D3` telemetry on `stack-s110`), total GPU cycles average `~199 ms/cyc`, of which GPU compute kernels take only `~19 ms/cyc` while `HostStepRunner` + `ExpertStore::decode.host_steps` block the GPU for `~180 ms/cyc` (`work_ms = 29.67s`, `gpu_ms = 41.40s` across `207` cycles). The optimization combines two complementary paths:

1. **Runtime Lossless Config (`R1`):**
   Screening in `screen_s111_rows` (`R3`) and `screen_s111_draft` (`D3`) established that combining `SPLASH_VERIFY_SAMPLED_MAX_ROWS=8`, `SPLASH_DRAFT_TEMP_SCALE=1.2`, `SPLASH_DRAFT_MATCH_PENALTIES=2`, `SPLASH_EXPERT_TOKEN_TABLE=1`, `SPLASH_AHEAD_READERS=6`, `SPLASH_READER_SPIN_US=200`, `SPLASH_EXPERT_LRFU_HALF_LIFE=2048`, `SPLASH_PACKED_MERGE=spec` (without `SPLASH_SPLIT_INVARIANT=1`) lifted `med_tgs` from `10.61 -> 12.34 tok/s` (`eng=12.55`), raising acceptance from `66% -> 78.9%` and reducing demand SSD reads from `115k -> 102.8k`. Both `TEMP_SCALE` and `MATCH_PENALTIES=2` preserve target sampling distribution identically because `DraftSelector` records the exact proposal `q_probs` read by target rejection sampling.

2. **Engine Critical-Path Elimination (`R2`–`R5`):**
   ```text
   Current wt-111 (Spec 110):
     stage(): [submit gu+down @ EQUAL Demand] -> [!aheadDownBusy: resolveDeferredDown + launchEarly(retireAhead/lookahead/planAhead/startAhead)]
              -> wait(guBatch) -> [if aheadDownBusy: resolveDeferredDown + launchEarly] -> return
     GPU:     load(gu) + gate_up
     stageDown(): wait(downBatch) -> retry(againDown) -> return

   Target wt-111 (T1+T2+T3):
     stage(): [submit gu @ CriticalDemand, down @ Demand] -> resolve deferred gu -> wait(guBatch + againGu) -> return IMMEDIATELY
     GPU:     load(gu) + gate_up                                ||  Host CPU + SSD:
                                                                    stageDown(): if !aheadDownBusy -> resolveDeferredDown + launchEarly (startAhead @ Speculative)
                                                                                 -> wait(downBatch) -> if deferred remains -> resolveDeferredDown + launchEarly
                                                                                 -> wait(againDown) -> return
     GPU:     load(down) + down
   ```
   Wait-free eviction via `SlotRecycler` exact indexed min-heap (`T1`) further cuts `~1.30 ms/cycle` (`270 ms` per 4 turns) spent inside `ExpertStore::mutex` during demand and `planAhead` evictions.

---

## 2. File / Module Touchpoints

| Module | Current Behavior | Intended Change | Task |
|--------|------------------|-----------------|------|
| [`runtime/model/SlotRecycler.hpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/SlotRecycler.hpp) & [`.cpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/SlotRecycler.cpp) | `lowestScore()` traverses `recent_` doubly-linked list (`606` slots) + `scoreOf_.find(key)` per eviction (`1.301 ms/cyc` measured). | Exact `O(log N)` indexed min-heap over live `recent_` slots keyed by `(potential, slotSeq)` `<` tie-break (`heap_`, `heapPos_`, `slotSeq_`, pre-reserved `skipped_`). Maintain `heap_` on `vote`, `touch`, `claim`, `evict`, `free`, `reset`, `resize`. Zero hot-path heap allocations. | T1 |
| [`runtime/model/SsdReaders.hpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/SsdReaders.hpp), [`.cpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/SsdReaders.cpp), [`SsdReadRequests.hpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/SsdReadRequests.hpp) | `Priority { Demand, Speculative }`; `gu` and `down` contend equally in `scheduledQueue_`. | Add `Priority::CriticalDemand` (`CriticalDemand < Demand < Speculative`). Update `ScheduledPriorityOrder`, `makeSsdReadTask`, `SsdReaders::startScheduled`, and `scheduledDispatchStreak_` / `demandBlocked` checks so both `CriticalDemand` and `Demand` enforce demand timeout & preempt `Speculative`, while `CriticalDemand` strictly preempts `Demand`. | T2 |
| [`runtime/model/ExpertStore.cpp`](file:///Users/zayaantaha/.kaplumba/dev/wt-111/runtime/model/ExpertStore.cpp) | `stage()` runs `resolveDeferredDown()` and `launchEarly()` before returning to GPU; submits `gu` + `down` at equal `Demand` priority. | Submit `guReads` + `againGu` at `CriticalDemand`, `downReads` + `againDown` at `Demand`. Store `deferredDown`, `deferredBatch` (`ahead.batch`), and `early.want` in `ProjSplit`; return from `stage()` immediately after `guBatch` + `againGu`. Execute `resolveDeferredDown()` -> `launchEarly()` inside `stageDown()` overlapped with `downBatch` (if `!aheadDownBusy` upfront, else after `downBatch` finishes so `std::this_thread::yield` never stalls ahead of `downBatch`). Cleanly reset deferred state in `drainProj()`. | T3 |
| Unit Tests | Existing suites cover LRU/LRFU, 2-tier SSD priority, and projOverlap basics. | Add randomized differential parity (`Lrfu` heap vs linear), zero-alloc proof, 3-tier `CriticalDemand > Demand > Speculative` preemption tests, and `ExpertStore` projOverlap deferred/early/drain tests + §3.4 sabotage verification. | T1–T3 |
| [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat) & `~/.kaplumba/bin/stack-s111/` | `stack-s110`, includes `SPLASH_SPLIT_INVARIANT=1`, lacks lossless sampled wins (`MAX_ROWS=8`, `TEMP_SCALE=1.2`, `MATCH_PENALTIES=2`, `TOK1`, `AHEAD6`, `SPIN200`, `LRFU=2048`, `PACKED_MERGE=spec`, `4650M`). | Deploy Release `stack-s111` binaries + `PROVENANCE.txt`, update [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat) after full A/B + greedy MD5 + memory proof. | T7 |

---

## 3. Sequencing & Dependencies

```text
T1 (SlotRecycler heap) ─┐
                        ├─> T3 (ExpertStore unblocked projOverlap stage/stageDown) ─> T4 (GPU benchmark + gap closure if < 13.2)
T2 (SsdReaders 3-tier) ─┘                                                            └─> T5 (Full CPU+Metal test suite)
                                                                                         └─> T6 (gpujob Phase 1 + Phase 2 A/B)
                                                                                             └─> T7 (Deploy stack-s111 & splash-chat)
```

- `T1` and `T2` are independent and cleanly unit-tested individually with §3.4 sabotage checks.
- `T3` depends on `T2` (`Priority::CriticalDemand`) and benefits from `T1` inside `planAhead`/`stage`.
- `T4` runs only after measuring `T1 + T2 + T3` on real `tg4` GPU inference to diagnose any remaining critical-path gap before writing unnecessary complexity.

---

## 4. Risks & Fallbacks

1. **Invariant risk in `T3` (`aheadPieces` / `ahead.batch` lifetime between `stage` and `stageDown`):**
   - Mitigation: `HostStepRunner` executes `load(index)` -> `loadDown(index)` strictly within one layer before advancing to `index + 1`; capture `projSplit.deferredBatch = ahead.batch` in `stage()`, run `resolveDeferredDown()` strictly BEFORE `launchEarly()` (`retireAhead()`), and clear `projSplit.deferred` / `projSplit.deferredBatch` in `drainProj()` on error.
2. **Deadlock / yield spin if queued `Speculative` ahead `z==2` sits behind `Demand` `downBatch`:**
   - Mitigation: in `stageDown()`, only resolve `deferredDown` BEFORE `readers->finish(*projSplit.downBatch)` when `!aheadDownBusy` (no `z==2` ahead piece is still `reading()`). If `aheadDownBusy`, finish `projSplit.downBatch` FIRST (`Demand` clears queued work cleanly), then run `resolveDeferredDown()` + `launchEarly()` + `againDown`.
3. **Host wakeup / spin jitter in sampled `tg4`:**
   - Mitigation: run interleaved `>= 3`-rep A/B comparisons in `T6` and report medians + spread across all turns & reps.
4. **If `T1 + T2 + T3` falls short of `13.0 tok/s` median:**
   - `T4` profiles exact `work_ms`, `host_spin_gpu_ms`, `read_batches`, and Metal kernel boundaries on the built `T3` binary (`op_profile` + `ExpertStoreStats`) and eliminates the top remaining critical-path stall (e.g., `lookahead_wait` overlap, `stageDown` ordering, or `SsdReaders` contention).

---

## 5. Requirement -> Task Mapping

- **R1** -> `T4`, `T6`, `T7` (already screened in `screen_s111_rows` + `screen_s111_draft`; locked in `T6`/`T7`)
- **R2** -> `T1`
- **R3** -> `T2`
- **R4** -> `T3`
- **R5** -> `T4`
- **R6** -> `T1`–`T5`, `T6`
- **R7** -> `T6`, `T7`
