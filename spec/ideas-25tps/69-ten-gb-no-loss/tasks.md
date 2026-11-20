# Tasks — 69 (none started)
- [ ] T1 Memory ledger at today's config and at arena≈4 GiB; per-buffer sizes from allocator logs + footprint. (R1)
- [ ] T2 Arena sweep 3–8.3 GiB, ABAB x3, multi-turn sampled: tg/s, TTFT, kept%, ready%, SSD B/token. (R2)
- [ ] T3a Release/alias prefill scratch during decode. T3b embeddings on demand. T3c F_NOCACHE / no double copy.
      T3d slot padding + heap slack. T3e draft model pays-for-itself check. Each: flag, ledger delta, ABAB. (R3,R6)
- [ ] T4 Next-use eviction + hot pinning at ≤10 GB; kept% vs T2 curve. (R4)
- [ ] T5 Router-lookahead prefetch at ≤10 GB; ready% and waste bytes. (R5)
- [ ] T1b Split SSD vs page-cache reads; GPU-busy vs wall; read-delay sabotage (C1, C2).
- [ ] T5b Zero-copy mmap experts + WILLNEED lookahead behind flag, ABAB (R7).
- [ ] T6 Combined gate A1–A4; sabotage checks recorded. 
- [ ] T7 (L1/R8) shared vs isolated at same arena ≥7.9 GiB: config diff + counters; root cause.
- [ ] T8 (L2/R9) fix shared mode OR small-arena isolation; ABAB vs 14.8 baseline.
- [ ] T9 Loop: re-run T6; if FAIL, log gap and go to the biggest lever (A3 rule). Never close as "unreachable".
