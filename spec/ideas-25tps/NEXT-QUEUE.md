# Model-run queue (start after drafter training finishes; one model run at a time)
Written 2026-11-14. Base: chat 17.7 tg/s sampled. Estimates are unmeasured.

| # | Idea | Est. | Spec / source | First step |
|---|---|---|---|---|
| 0 | RECONCILE: 17.7 tg/s x 100 ms cycle implies 1.77 tok/cycle, but tau quoted 2.5 (=> ~141 ms cycle). opencode redteam logs say ~147 ms cycle, 40-47 ms unexplained. Log per-cycle wall ms, committed tokens, bytes for a real chat run | decides everything | spec 20 evidence; opencode/oc-redteam.md | instrumented run, no code change if trace flags suffice |
| 1 | Demand-priority reads: urgent expert reads jump ahead of queued prefetch reads | +5-11% | ideas-25tps/10; evidence splash-ssd-stall-rootcause notes:14-24 (43% of 1.93 ms demand latency is queueing) | build SPLASH_SSD_TRACE per-read queue log, then ABAB demand-first vs FIFO, 1024 sampled tokens |
| 2 | Cache-aware candidate rescoring: drafter prefers near-tie words whose experts are resident | ~+7% | agy r40 d-drafter #2 | exactness: accept test must use the rescored q; write spec first |
| 3 | CPU/AMX computes straggler experts on arrival | ~+9% | ideas-25tps/15, agy r40 e-wild #1 | spec exists; build + ABAB |
| 4 | Hot-core co-located expert layout on SSD (sequential reads) | ~+9% | ideas-25tps/08, agy r40 e-wild #2 | spec exists |
| 5 | Per-layer slot counts (same total memory) | +2.2% (sim, held-out) | ideas-25tps/28 (83cd8de2) | stack on top of any winner |
| 5a | Direct-to-Metal preadv (MoEShift): read experts straight into the arena buffer, drop staging + GPU copy kernel; also frees staging memory | ? (removes copy kernel GPU ms) | agy r41 g1 (moeshift llama-moe-slot.cpp:1486-1549 vs ExpertStore.cpp:412-430) | spec; check IQ3_S repack need |
| 5b | GPU-side MTLSharedEvent waits instead of host-orchestrated completion; shared expert runs while routed reads land | ? (signal 3.5 ms + idle) | agy r41 g1 | spec |
| 5c | Gate/up start before down arrives (down = 1/3 of bytes) | ~3-5 ms/cycle (guess) | agy r41 g4 (ExpertStore.cpp:1886) | spec |
| 6 | ANE drafter | ? | ideas-25tps/18 | spec exists |
| 7 | Expert-aware candidates | ? | ideas-25tps/03 | spec exists |

Also pending: drafter reveal-and-refine training (spec/splash-drafter-refine), memory audit live map (ideas-25tps/24 T2/T4).
Open question for user: splash-chat runs --kv-format int8 (conflicts with "no KV quantization" rule).
Killed this round: see README "Sweep r40/26".
