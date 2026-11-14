# Model-run queue (start after drafter training finishes; one model run at a time)
Written 2026-11-14. Base: chat 17.7 tg/s sampled. Estimates are unmeasured.

| # | Idea | Est. | Spec / source | First step |
|---|---|---|---|---|
| 1 | Demand-priority reads: urgent expert reads jump ahead of queued prefetch reads | +5-11% | ideas-25tps/10; evidence splash-ssd-stall-rootcause notes:14-24 (43% of 1.93 ms demand latency is queueing) | build SPLASH_SSD_TRACE per-read queue log, then ABAB demand-first vs FIFO, 1024 sampled tokens |
| 2 | Cache-aware candidate rescoring: drafter prefers near-tie words whose experts are resident | ~+7% | agy r40 d-drafter #2 | exactness: accept test must use the rescored q; write spec first |
| 3 | CPU/AMX computes straggler experts on arrival | ~+9% | ideas-25tps/15, agy r40 e-wild #1 | spec exists; build + ABAB |
| 4 | Hot-core co-located expert layout on SSD (sequential reads) | ~+9% | ideas-25tps/08, agy r40 e-wild #2 | spec exists |
| 5 | Per-layer slot counts (same total memory) | +2.2% (sim, held-out) | ideas-25tps/28 (83cd8de2) | stack on top of any winner |
| 6 | ANE drafter | ? | ideas-25tps/18 | spec exists |
| 7 | Expert-aware candidates | ? | ideas-25tps/03 | spec exists |

Also pending: drafter reveal-and-refine training (spec/splash-drafter-refine), memory audit live map (ideas-25tps/24 T2/T4).
Open question for user: splash-chat runs --kv-format int8 (conflicts with "no KV quantization" rule).
Killed this round: see README "Sweep r40/26".
