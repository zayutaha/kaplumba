# implementation notes — splash-ssd-fill-gaps
- 2026-11-15 device sweep (coordinator): see spec/splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt. Ceiling ~4.8 GB/s, 6 GB/s not reachable. Disk 95% full.

## 2026-11-15 implementer session (Sonnet)
Env: worktree ~/.kaplumba/dev/wt-ssd-fill, branch agent/ssd-fill from agent/stack f9a6381, `make -j8` (own build/, ~26 s full).
Harness: `bench/ssd_run.py` (copy of ssd-stall one, WT=wt-ssd-fill; extra env as KEY=VAL args), `bench/abab.py`
(interleaved arms, footprint sampled with `footprint -p`), `bench/ident.py` (greedy token identity), `bench/gap_report.py`.
Commands: `python3 bench/ssd_run.py c 1 <outdir> SPLASH_SSD_TRACE=/tmp/x.csv`; `python3 bench/gap_report.py /tmp/x.csv <decode_wall_s>`.
- Existing code already has: demand-first priority queue in SsdReaders (demand sorts before speculative; spec 100 ms lifetime),
  SPLASH_EXPERT_EARLY_AHEAD=1 (in stack_ab BASE_ENV: next block's spec batch is started alongside the current demand reads),
  SPLASH_AHEAD_READERS (spec batch concurrency, default 8), SPLASH_EXPERT_PREFETCH_LIMIT (default 6 experts).
  So R3(a)/(b) as literally written were already present; only in-flight (not queued) spec reads can delay demand.
- T1 (7255791): `runtime/model/SsdTrace.hpp`: lock-free 2^18-record ring (8 MB, allocated only if SPLASH_SSD_TRACE=<path>), a detached
  drain thread appends CSV every 500 ms (no dump-at-exit needed; server is SIGTERMed). Off cost = one static-local pointer test per read.
  Hooks in ExpertStore.cpp: readPiece (R: start/end), demand + ahead startScheduled (B: submit, pieces/bytes), demand `finish` (W,D),
  stall on routed ahead pieces (W,A).
- T2 traced baseline (arm c, 1024 sampled tok, seed 42, one run, evidence/t2-base): 15.36 tg/s, 109.6 ms/cycle (608 cycles).
  Trace-derived (decode window = last 66.6 s): demand `finish` wait = 33 ms/cycle (30%), mean 0.69 ms/layer (~ideal for 3.2 MB at 4.4 GB/s).
  The status counter "reader batch elapsed" 62.8 ms/cycle is larger because it counts from batch creation and includes early-ahead planning
  between submit and finish; it is NOT time blocked in finish().
  Device INSIDE demand waits: idle 0.3% of wait; throughput 4.26 GB/s = at ceiling; of which 32% bytes are speculative.
  Depth during waits: >=4 for 94%, 9 for 50% (8 spec readers + demand).
  Idle is OUTSIDE waits: depth 0 for 22% of the decode window (~24 ms/cycle), ~0.5 ms of each 1.57 ms inter-wait gap per layer.
  Effective 3.25 GB/s over window (demand 1.34 + spec 1.92). Demand read service p50 1.08 ms, queue delay p50 0.22 / p90 2.6 ms;
  spec service p50 0.63 ms. Conclusion R2: the queue does NOT drain inside waits; it drains between layers during GPU compute.
  The loss during waits is demand sharing the saturated device with in-flight speculative reads (32% of bytes).
- T3 implemented as SPLASH_SSD_SPEC_DEPTH=N (SsdReaders.cpp takeScheduledLocked): speculative admitted only while total
  in-flight scheduled reads < N. Not demand preemption of in-flight reads (impossible with pread), but limits what is ahead of demand.
  Traced single runs: depth4 16.14 tg/s (spec share inside waits 22%, wait 32.1 ms/cycle), depth6 15.76; base 15.36. Single runs, noise ~±0.5.

### Results (all arm c stack config, sampled 1024 tok, seed 42, ABAB interleaved, 3 reps/arm)
Important config fact: stack_ab BASE_ENV already sets SPLASH_SSD_READERS=8, SPLASH_AHEAD_READERS=4, SPLASH_EXPERT_PREFETCH_LIMIT=10,
SPLASH_EXPERT_EARLY_AHEAD=1, SPLASH_EXPERT_DEFER_AHEAD_WAIT=1. So total in-flight is already <= 8 readers (+1 caller assist = depth 9),
speculative <= 4. The spec's candidates (a) demand-first and (b) early next-layer submit were already in the stack.
- T3 ABAB (evidence/t3-abab1.log): base median 15.76 (15.41-15.84); SPLASH_SSD_SPEC_DEPTH=3 15.80 (15.70-16.24, +0.3%); =4 15.84 (15.76-15.91, +0.5%). KILL (<8%, inside spread).
- T4 probes, env-only (evidence/t4-abab.log): base 15.76 (15.48-15.97); SPLASH_AHEAD_READERS=8 15.04 (14.40-15.37, -4.6%); SPLASH_EXPERT_PREFETCH_LIMIT=14 (stack 10) 16.07 (15.75-16.14, +2.0%, spread overlaps base). KILL both.
  No new code for (b): early next-layer submit exists (EARLY_AHEAD=1); trace shows the device is already saturated whenever the engine waits.
- T5 identity: base vs SPLASH_SSD_SPEC_DEPTH=4, greedy, prose+long x 256 tokens: token lists identical (evidence/t5-ident.log).
  Sabotage check: flipping one token at index 128 of the d4 list makes both prompts FAIL with first_diff=128 (evidence/t5-sabotage.txt, `REANALYZE=1 SABOTAGE=1`). The check can fail.
  NOTE the identity run is only meaningful for a kept flag; the flag was killed, so this documents that I/O scheduling does not change tokens.
- Memory: no allocation changed by T1/T3 (trace ring 8 MB only when SPLASH_SSD_TRACE set). abab.py footprint sampling in these logs is invalid
  (parsed rounded "14 GB" = 14336 MB for every run); script now reads phys_footprint_peak, but no run used the fixed version. Memory not measured; none added by design.
- Trace-on cost: traced base 15.36 vs untraced base 15.41-15.97, no visible slowdown. Trace-off cost inside the base arms (15.76 median vs 14.16 in the ssd-stall report, which predates the deep-lookahead default) not separately A/B'd against a trace-free binary.

### Verdict (kill)
The premise "queue drains during the wait, so keep the disk busy" is false on the current stack. Measured (traced base, 66.6 s decode, 608 cycles, 109.6 ms/cycle):
- time blocked in demand finish() = 33 ms/cycle (30% of the cycle), mean 0.69 ms/layer; device idle inside those waits 0.3%; device moves 4.26 GB/s there (= ceiling), 32% of bytes speculative.
- device idle 22% of the cycle (~24 ms) but it is during GPU compute between layers, when no read is wanted (predicted reads for the next layer are already done; further prefetch only adds waste: PREFETCH_LIMIT 14 gave +2%, AHEAD_READERS 8 -4.6%).
- The remaining demand wait is demand bytes / device ceiling. Only fewer demand bytes (residency, prediction accuracy: 43% of demand loads are correct-but-late) or a faster device layout (ideas-25tps/08) can shrink it.
- The 62.8 ms/cycle "reader batch elapsed" in the status counters over-states the blocked time by ~2x (it spans batch creation to completion incl. early-ahead planning).
Not redeployed: ~/.kaplumba/bin/stack/splash unchanged, no backup made. Engine branch agent/ssd-fill (7255791 trace, dfca9fb depth cap flag) not merged into agent/stack.
Ledger: SPLASH_SSD_SPEC_DEPTH 3/4 +0.3/+0.5% KILLED; SPLASH_AHEAD_READERS=8 -4.6% KILLED; PREFETCH_LIMIT 14 vs 10 +2.0% inside spread, not kept.
