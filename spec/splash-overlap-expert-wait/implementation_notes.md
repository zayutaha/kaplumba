# implementation notes — splash-overlap-expert-wait

## Phase A (research, Haiku, read-only, no model run, no build). Code: ~/.kaplumba/dev/wt-stack (agent/stack f9a6381)
Deviation: research/report.md was not written (research agents return findings as text). Content is here.

### Verdict
KILL as scoped. GPU-side headroom bound 2.7-4.2% tg/s (est.) < 5% gate (spec R2). Shipped overlap already realizes ~0% over full
(t7.3ae, single diagnostic). Only candidate that could clear 5%: D1 (host planning before the first demand read), needs
>= 6.2 ms/cycle movable (5% of 123.4 ms cycle). Reopen only after one timing run splits host staging into pre-read / post-read.

### A1 dependency map (R1)
Execution mode: default FullAfterLoad (runtime/model/ExpertExecution.hpp:49-53, default :52). Shipping splash-chat env sets
SPLASH_EXPERT_EXECUTION=overlap, SPLASH_LOOKAHEAD_PARTIAL=1, SPLASH_LOOKAHEAD_REUSE_DOWN=1 (~/.kaplumba/bin/splash-chat ENGINE_ENV, overlap at :26).
Per-layer decode/verify graph (runtime/model/Qwen4ExpTarget.cpp:~403-416, MoE::add at :411; lookahead lambda :406-409):
  norm -> mixer -> router (MoE::addRouting, MoE.cpp:404) -> addLoad (host step) -> resident gate/up (MoE.cpp:551-557)
  -> resident down + combine (MoE.cpp:559) -> missing gate/up + down, combine (MoE.cpp:440 addRouted) -> next layer front.
MoE::add = addRouting + addLoad + addRouted: MoE.cpp:346-352.
Blocking: readers->finish(*demand) at ExpertStore.cpp:1944 (batch-level, not per expert); retry 1946-1956; spin on in-flight
  read-ahead ~1907-1909. Only blocking wait.
Overlap window: CommandGraph.hpp:85-93: dispatches between hostDeferred() and resume() may run while the CPU is busy.
  ExpertStore.cpp:3593-3600 (round 0, Overlap -> hostDeferred + resident passes + resume); serial 3629; full 3558; lookahead cond 3530-3534.
Host load order (Impl::load at ExpertStore.cpp:3003):
  1. plan staging round (pending/places/addGroup/addJob): ExpertStore.cpp:1866-1886 — NO read in flight here (device idle)
  2. startScheduled(demand) : 1889-1896 — demand reads start
  3. early-ahead planning for next block (planAhead/startAheadLocked): 1918-1941 — inside read window
  4. finish(demand): 1944 — blocked
  5. retry 1946-1956; checks, job fill, addExpertLoad after: ~1960-1980 and addLoad round loop ~3600
Needs routed reads: missing gate/up, missing down, combine, next layer front (except provisional lookahead).
No reads needed: norm, mixer, router, resident gate/up/down, provisional lookahead front.
Per-expert partial progress: gate/up per expert IS exact (each expert writes own slot; ExpertStore.cpp:1265 owner check).
  Down must keep fixed route order (sum into combine). REUSE_DOWN already moves resident down earlier (exact).
  Caveat (older wt-packed tree, not re-verified): ops/MoE.cpp:200 moe_prepare_table16 rewrites groupedInput in place.
Shared expert: MoE.hpp:45-50 (slices visited after routed), MoE.hpp:98-103 (separate BlockExpertProjection::shared segment).
  Only routed experts stream (ExpertStore.hpp:20-26) -> shared is resident (est., not traced). Placement (resident pass vs post-wait): UNVERIFIED (B1).

### A2 headroom (R2)
Reference cycle, shipping config (rc29, nothink sampled, 15.2 tg/s): spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md
  read wait 65.80 (:15), host staging non-read 10.78 (:16), GPU kernels 41.03 inferred (:17), pickup 1.82 (:18), signal 1.66 (:19),
  engine gap 2.28 (:20), cycle 123.38 (:22). tau 1.882 (:37). Demand bytes 179 MB/cycle (:40). MoE kernels 17.35 op-timer (:93, inflated).
Read-wait cross-check (metric unsettled):
  traced finish() wait 33.1 ms/cycle, 0.69 ms/layer, 48 waits/cycle (spec/splash-ssd-fill-gaps/evidence/t2-base/gap_report.txt:1-3);
  status counter "reader batch elapsed" 62.8 (same run) over-states ~2x (ssd-fill notes :19, verdict :47-48).
  rc29 read_ms 65.8 matches the 62.8 counter, not 33.1 -> true blocked wait likely 33-66 ms/cycle.
  t2-base execution mode NOT recorded in its artifacts (c_1/status-*.json; overlap_* fields are constraint-mask counters).
Device floor: 4.26 GB/s during waits (ssd-fill notes :47), ceiling ~4.8 GB/s (ssd-fill notes :1).
  179 MB / 4.8 GB/s = 37 ms; / 4.26 GB/s = 42 ms (est.). Overlap cannot shorten device time.
Resident MoE in window (est.): resident_hit 81.4% (spec/splash-ssd-fill-gaps/evidence/t2-base/summary.txt:5) x 17.35 = ~14 ms/cycle, already hidden.
Missing-tile MoE after wait (est.): 18.6% x 17.35 = ~3.2 ms/cycle.
Lookahead chain: +25 ms/cycle GPU before REUSE_DOWN (spec/splash-overlap-audit/report.md Q1; not re-derived).
Measured value of shipped overlap:
  overlap 11.330 vs full 11.331 tok/s, ~0% (spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3ae-execution-mode-20261102/report.md:11-14; diagnostic, 9.2 GiB, 1 request each)
  overlap 17.09/16.97 vs serial 16.07, ~+6% (spec/splash-qfn-mtp-25tps/implementation_notes.md:318-319; different config, 2 runs)
Headroom bounds (est.):
  missing-tile tail <= 3.2 ms -> +2.7% tg/s
  shared slices in window (if post-wait) <= ~2 ms -> ~+1.6%
  GPU-side total <= 3-5 ms -> +2.7% to +4.2%   (<5% gate: KILL)
  pre-read host planning (D1) <= 10.8 ms ceiling -> up to +9.5%, realistic unknown
  5% gate = 6.2 ms/cycle movable at 123.4 ms.
  Ideal ceiling (all 41 ms GPU under reads): 82 ms cycle = +50%, unreachable (dependency; 73% demand loads unpredicted, overlap-audit Q2).
  Device-floor ceiling (wait -> 37-42 ms): ~+21%, needs earlier reads, not overlap.
Timeline (one layer, est.):
  today: [router][issue demand][resident gate/up+down ....... finish() wait ......][missing tiles][combine][L+1]
  device reads idle between layers ~22% (ssd-fill notes :23).

### A3 designs (R3)
D1 (top, conditional): move pre-read host planning (ExpertStore.cpp:1866-1886) under demand reads, or into previous layer window.
   Exact (host reorder). No memory. Headroom ceiling 10.8 ms (reconcile.md:16); realistic unknown. Measure split first (one env-gated run).
D2: per-expert arrival gating of missing tiles (replace finish() at :1944 per expert). Exact for gate/up; down order fixed.
   Headroom <= 3.2 ms (~2.7%). Each extra host step costs pickup+signal (rc29 1.8+1.7 ms/cycle). Below gate: do not build.
D3: shared slices into resident pass (MoE.cpp:551-557) if they are post-wait. <= ~2 ms (est.). Below gate; fold into D2.
Rejected (already measured): deeper lookahead (overlap-audit s4), early next-layer submit and spec depth (ssd-fill verdict), reader count, prefetch limit.

### Open / unverified
1. True blocked wait 33 vs 66 ms/cycle. 2. t2-base exec mode unrecorded. 3. Shared placement unverified.
4. Table16 in-place rewrite not re-checked in agent/stack. 5. rc29 GPU kernels inferred; spin > host window (reconcile.md:76), GPU idle during wait unmeasured.
6. D1 pre-read planning share unmeasured. 7. Lookahead +25 ms/cycle from overlap-audit, not re-derived. 8. All A2 bounds are measured totals x measured fractions, not timings.
No model run, no build, no engine edits, ~/.kaplumba/dev/wt-gpu-diet untouched.
