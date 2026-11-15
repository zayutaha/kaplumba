# plan — splash-ssd-fill-gaps
## Where
- Engine source: base `agent/stack` at `~/.kaplumba/dev/wt-stack` (HEAD f9a6381). Create worktree
  `~/.kaplumba/dev/wt-ssd-fill` on new branch `agent/ssd-fill` from that HEAD; build there (`make -j8`, own build/).
- Read path: `runtime/model/ExpertStore.cpp` (read planning ~1481, stage ~1602-1653, halt ~2538),
  `SsdReaders.cpp` (queue, submit/complete), `SsdReadRequests.hpp`. Line numbers are from 12 Nov; re-locate.
- Harness: `spec/splash-ssd-stall-rootcause/bench/ssd_run.py` + `summarize.py` (takes the disk lock itself;
  never wrap in another lockf — deadlocks). Retarget ROOT/BINARY to the new worktree.
## Steps
1. Trace (R1): ring buffer of fixed size (no growth), dumped at request end; script turns it into gap report.
2. One traced baseline run → decide which of R3 a/b/c addresses the measured idle time (R2). Record numbers.
3. Implement chosen fix behind `SPLASH_SSD_DEMAND_FIRST` / `SPLASH_SSD_EARLY_NEXT` (names may vary; document).
4. Token-identity (R4), then ABAB (R5). Traced run with fix on to confirm idle time actually fell.
## Risks
- Earlier submission may evict useful slots (memory fixed) → watch resident hit %.
- Priority queue may starve speculation → measure spec-useful bytes.
- Noise: single runs differ ~0.5 tok/s; only ABAB medians count.
## Requirement map
R1→T1, R2→T2, R3→T3/T4, R4→T5, R5→T6, acceptance→T7.
