verdict: KILL

killing fact (if KILL): The 8-demand+6-ahead two-partition structure I01 proposes to merge does not exist — there is already ONE shared priority pool. `SsdReaders.hpp:3` "The engine's one pool of SSD readers"; demand is submitted on `readers->readers()` = all threads (`ExpertStore.cpp:2124`); `splash-chat:31` SSD_READERS=8 → pool has 8 threads, ahead capped at 6 of those SAME 8 (`ExpertStore.cpp:2989,2996`), not 14. Demand-first + deadlines + "a read ahead never delays a step's reads" already shipped (`SsdReaders.hpp:9-12,63,214-216,258-263`). Physics half: P0 MEASURED physical rate while busy = 4.25 GB/s at mean concurrency 6.6 < 8 pool threads (FACTS.md:160) → pool is not thread-starved; the claimed 6.69 GB/s (FACTS.md:86) is a 2.2 MB-read ceiling, but real reads are 0.70 MB mean (FACTS.md:157) where 4.25 is measured — substituting 6.69 is invalid and I01 changes no read size.

recomputed gain (physics angle): Fantasy ceiling (grant R=6.69 unreachable at 0.70 MB): physical bytes/cycle B(1−f)=971×0.699=678.7 MB; wall=32.73+678.7/6.69=134.2 ms → 1000×2.055/134.2 = 15.31 tok/s (+3.1), 9.1 short of 24.4; 24.4 needs R=678.7/((1000·2.055/24.4)−32.73)=13.18 GB/s = 1.97× the ceiling. Realizable delta (ahead 6→8 of the same 8 threads) = AHEAD_READERS retune: measured 15.76→15.04, −4.6% (w1-L19-phys.md:31→w0-F8a-a.md:36), negative sign → ≤0 at 10.7 GB. Pool-idle bound: conc 6.6<8 so no thread deficit; even filling ALL fillable per-block idle ≤14.6 ms/cycle (FACTS.md:162) gives 168.2→153.6 ms → 13.38 tok/s (+1.2), and most idle is GPU dependency, not ordering. — DERIVED from FACTS.md:14-16,86,157,160,162,131-133.

what would prove it offline (if SURVIVES/UNSURE): n/a — killed. (Even a slot-trace proof of in-window idle cannot help: the mechanism is already shipped and the R=6.69 premise requires a read-size change I01 does not make; see I15/I26.)

notes:
- I01 is a verbatim re-proposal of L19's demand-priority + reader-count sub-mechanisms; w1b-GC1.md:9 already files it as "counter-evidence, not a kill" — this kill supplies the missing code line and number. WORKER-RULES §7: no changed condition exists (same config, flags already on).
- Reader count is on the dead list (ideas-25tps/README.md:28); D19 measured 6.69 < 6.875 gate (72 tasks.md:23-24). I01 adds no mechanism, only re-partitions an already-shared pool.
- 50.2% speculative reads (FACTS.md:157) still compete for the same 8 threads on an 87.3%-busy device; un-partitioning removes none of them (that is I15).
- Exactness is not the killer (bytes/order unchanged); the kill is "already shipped" + false physics premise (6.69 at 0.70 MB reads).
- Even the fantasy +3.1 tok/s is capped below the 2x need; I26 caps R credit at +3.1, never as a 2x driver.
