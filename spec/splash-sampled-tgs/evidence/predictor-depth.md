# Splash expert read-ahead: predictor depth and late reads (read-only research)

Root: /Users/zayaantaha/.kaplumba/dev/wt-packed/runtime (paths below relative to it)

## 1. How prediction works (k = 1 layer, router-on-input)
- Signal: the NEXT layer's router applied to THIS layer's MoE input, on GPU in the same graph as the load (`ops::MoE::addRoutes`, model/ExpertStore.cpp:~2841, `predicted` = decode and block+1 streams). No hidden-state propagation, no frequency, no temporal signal in the default path.
- Ranking: `predictedExperts()` (model/ExpertStore.cpp:1686-1712) sums `weight + 100` per expert over the step's rows and routes (verify-masked rows skipped), stable-sorts descending. Each selected route adds weight+100, so the sort is effectively "how many rows and routes select it, then summed weight".
- Count: `SPLASH_EXPERT_PREFETCH_LIMIT` (default 6, cap 16; env=10) is applied per layer per step: the loop breaks at `experts.size() >= maxPrefetch` (ExpertStore.cpp:1624-1632 early path; 2509-2524 baseline path). Only experts whose slot in block L+1 is kNoSlot (not resident) count toward it.
- Timing, two modes:
  - Early (`SPLASH_EXPERT_EARLY_AHEAD=1`, set in env): flagged at ExpertStore.cpp:2457-2468 (decode, predicted, last round, not Off, no cold-score, no predictor admission). Issued inside `stage()` at 1622-1640, AFTER the demand batch for layer L's misses is submitted (`startScheduled`, ~1603) and BEFORE `readers->finish(*demand)`. So L+1 reads overlap L's demand reads and L's expert GPU work.
  - Baseline: planned at ExpertStore.cpp:2509-2530, started by `startAhead` (2858-2859) after the GPU resumes past the load (`graph.host(..., startAhead)`), i.e. overlapping L's expert compute only.
- Long prefill chunks use a different path (`readBlockAhead`, 2548-2557, 2890-2893); not relevant to decode.
- Only ONE ahead batch exists at a time (`ahead` struct; retireAhead at 2232). Staging places bound it: `stagingOf` = min(experts, stagingCycleRows*expertsPerToken), min 2 (ExpertStore.cpp:435-439). Early reads take only places left free by L's demand round (`taken[]`, 2139-2140), so depth is capped by staging size, not by the cache budget.
- Layer 0 of the next token is the only place previous-token routes (`recentRouted`) are used (2521-2526). The learned predictor (`SPLASH_EXPERT_PREDICTOR_*`) and cold-score are off in this path (early requires `!predictorAdmissionEnabled && !coldScore`).

## 2. "correct_but_late"
- Counted in `route()` (model/ExpertStore.cpp:1174-1183): a routed expert missing from the L cache whose `sourceAvailability()` says `predicted` (ahead batch covers it, `ahead.speculative`) but `!ready`.
- `ready` = `ahead.batch->allSucceeded(from,to)` over its pieces (1084-1099). So "late" means the speculative read had not ended successfully when routing ran; it is NOT a wrong prediction.
- Handling in `stage()` (1485-1560+): if routed and the batch is speculative, queued-not-admitted pieces are cancelled (`cancelScheduled`, ~1521), in-flight pieces are waited on with a spin (`while (routed && reading) yield`, ~1523) or, with `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`, demand-read first and waited after (1535-1560, 1640-1660). Pieces that did not succeed are re-read as Demand (retry path ~1648-1660).
- Note: 28% correct-but-late means the prediction was right but the read was issued too late (or queued behind demand). Whether "issued too late" or "queued" dominates is not in the stats I read; see question list.

## 3. Depth and scheduling facts
- Priority is queue-level only, one shared pool: `SsdReaders` (model/SsdReaders.cpp). `ScheduledPriorityOrder` puts Demand first (model/SsdReaders.hpp:258-264); `takeScheduledLocked` (575-610) blocks speculative admission once a demand task is byte-blocked. Speculative may use at most budget minus reserve (RuntimeResources.mm:726-732: 128 MiB in flight, 64 MiB demand reserve).
- Not preemptive: in-flight speculative pieces (1 MiB, `kAheadPieceBytes`, ExpertStore.cpp:247) hold threads until they end. Ahead batch concurrency = SPLASH_AHEAD_READERS (default 4, ExpertStore.cpp:2164, kAheadReaders=8 at 248); demand = all 8 readers (SPLASH_SSD_READERS=8, SsdReaders.cpp:12-22). Demand pieces are 4 MiB (`kLoadStepBytes`, WeightImages.hpp:19).
- Stale speculative cancel: `halt()` on the batch in `load()` (~2475) removes QUEUED speculative pieces only (SsdReaders.cpp:293-299). In-flight pieces run to completion; `CancelRequested` exists in `cancelScheduled` (246-291) but I did not confirm `readPiece` checks it mid-read (verify before relying on it).
- Speculative lifetime 100 ms, demand 30 s (model/SsdReadRequests.hpp:26-27). A speculative piece not admitted within 100 ms expires and is dropped (counts as unused, no bytes).
- No separate demand/ahead pools; no L+2 prediction exists anywhere.

## 4. Numbers (from the brief, per cycle) and what they imply
- Ahead 272 MB, unused 146 MB (54%); useful ~126 MB. Demand 198 MB. Total miss bytes ~324 MB, of which ahead covered ~39%.
- Per layer (47 steps): demand ~4.2 MB, ahead ~5.8 MB, ~2.6 ms wall per step.
- SSD time 72 ms / 470 MB = ~0.15 ms/MB, so the 146 MB waste is roughly 22 ms of SSD time per cycle (about 30% of SSD time), assuming a uniform rate. Estimate only.
- Inconsistency to resolve: 72/122 = 59%, not 82%. One of the two busy definitions is different (check which window "busy" measures).

## 5. Ranked proposals (cheapest and no memory increase first)
1. Env-only A/B (zero code, memory-neutral): SPLASH_EXPERT_PREFETCH_LIMIT in {4, 6, 10}, interleaved. Expect fewer unused bytes (up to ~22 ms SSD/cycle) at some cost in correct-but-late; the 10 setting is the one whose waste is measured. Decide by TTFT/tg, not by hit rate alone.
2. Env-only A/B: SPLASH_AHEAD_READERS in {2, 4}. Fewer threads held by in-flight speculative pieces should shorten demand queueing (`readQueuedNanoseconds`). Expect to move correct-but-late, not bytes.
3. Score-threshold instead of fixed count: keep a predicted expert only if its summed weight clears a threshold relative to the top score (ExpertStore.cpp:1624 and 2509 loops). Targets the 54% waste; code change is ~10 lines in predictedExperts callers. Expected: lower unused bytes at similar late count; uncertain until measured.
4. Measure the depth ceiling before building depth: oracle run (SPLASH_EXPERT_ORACLE_ROUTES + SPLASH_EXPERT_ORACLE_PREFETCH=1, ExpertStore.cpp:2569-2573) gives the best-case L+1 prediction. If the ceiling barely beats the current miss rate, L+2 is not worth it.
5. Union with previous-token routes for every layer (extend the recentRouted branch at 2521-2526 from block 0 to all decode layers, capped by the same limit). Cheap code; adds bytes, so only if trace shows high temporal overlap.
6. Cancel in-flight stale speculative pieces at halt (requires readPiece to honor CancelRequested). Recovers part of the 146 MB; medium effort; verify the cancel path first.
7. Depth k=2 (router_{L+2} on L's input, second predicted set). Needs a second ahead slot (breaks the one-batch invariant) and competes for the same few staging places. Highest effort and risk; do after 4 shows headroom. Expect the k=2 hit rate to be well below k=1.

## 6. Questions for the user (to confirm before choosing)
- Which per-cycle counts do you have for misses split into {ready-landed, correct_but_late, not predicted}? Needed to see how much 28% can recover.
- Is the 82% SSD busy figure from the readers' timing (`readServiceNanoseconds`) and the 72 ms from wall reads? Which should I trust?
- What is `stagingCycleRows` and therefore the staging place count in this config? It caps early-ahead depth.
- Was the 10-expert limit tested against 6 with the same binary? (env defaults differ.)
