# spec 99 pc-fast-lane notes (worktree wt-99-lane, uncommitted)
Status: T1 T2 T3 T4 done (not committed, per instructions).

## How the queue works today
- SsdReaders (runtime/model/SsdReaders.{hpp,cpp}): 32 reader threads, one shared scheduledQueue_ ordered (priority, deadline, sequence).
  scheduledTasks() (ExpertStore.cpp ~1952) stamps every piece of a round with the same submit time, so order = piece index (FIFO).
  No residency awareness: a 61 us page-cache copy waits in the same FIFO as ~0.9 ms SSD pieces.
- Demand round: ExpertStore::Impl::stage() builds now.groups/now.pieces (landed read-ahead groups first, then pending experts in router order),
  startScheduled(demand). Under SPLASH_DECODE_PIPELINE=1 (pipeRounds>1) the groups are cut into rounds by group order;
  round r compute waits only for round r's pieces (pipeWait, ~ExpertStore.cpp 2395) -> per-ROUND readiness exists (spec 92); NOT per-expert inside a round.
  Without the pipeline the whole round is waited (readers->finish).
## Changes
- runtime/model/WeightSource.{hpp,cpp}: pageCacheResident(offset, bytes, samples=0): lazy PROT_READ MAP_SHARED mmap (call_once, munmap in ~Impl, never touched
  -> no resident pages), mincore per 1024-page chunk; samples>0 probes only N evenly spaced pages.
- runtime/model/PageCacheLane.hpp (new): LaneClass {Landed, Resident, Ssd}, laneOrder() = stable permutation.
- runtime/model/ExpertStore.cpp: PcLaneStats (anon namespace), include; in stage() before "bool split": when SPLASH_EXPERT_PC_LANE=1 and the pipeline
  split gate holds (pipeRounds>1, no deferred, !carried.active, pieces, staged>=2): classify groups, permute now.groups, now.pieces (group index remapped),
  staged/jobGroup/jobSlots/jobSources consistently; readTask records per-class piece/bytes/wait (round start -> piece end);
  log line "pc-lane: ..." to stderr every SPLASH_EXPERT_PC_LANE_LOG_EVERY (default 200) rounds. SPLASH_EXPERT_PC_LANE_SAMPLES (default 4, 0=all pages).
- dev/native.mk: TEST_PC_LANE target `make BUILD=build-99 test-pc-lane`; dev/tests/engine/pc_lane_test.cpp.
## Flag off: `static const bool pcLane` false -> block skipped; only extra cost is a null shared_ptr test per piece in readTask.
## Tests (all pass): make BUILD=build-99 test-pc-lane (~1 s). Probe: sparse file, cold region false, pread region true, partial/edge ranges, sampled.
Probe cost measured: 2.9 us / 10 pages, 34 us / 128 pages (full), 1.9 us sampled(4) -> default sampled (full probe of ~400 pieces/cycle would cost ~13 ms).
Also ran: ssd-read-requests, weight-source, ssd-readers tests (see final).
## Sabotage (observed)
- laneOrder comparator -> no-op: "orderIsStableAndLandedFirst failed: the lane order is not landed, resident, ssd (stable)" AND
  "residentReadsEndBeforeSsdReads failed: an SSD-class read ended before a page-cache-resident one (lane order lost)".
- mincore check disabled: "probeFollowsTheCache failed: a never-read region was reported resident".
- Gotcha: F_NOCACHE-written file was NOT reliably cold (test failed intermittently); sparse ftruncate file is.
## Not covered by unit tests: the stage() permutation itself (needs model); acceptance = greedy identity 4/4 + ABAB by coordinator.
