# Tasks — 69
- [x] T1 Memory ledger at today's config and at arena≈4 GiB; per-buffer sizes from allocator logs + footprint. (R1)
      Done: 10.43 GB idle at 4950M, arena 4.969 GB/2362 slots, non-arena 5.24 GB. See notes.
- [x] T2 Arena sweep 3–8.3 GiB, ABAB x3, multi-turn sampled: tg/s, TTFT, kept%, ready%, SSD B/token. (R2)
      Done: `evidence/t2/sweep`; smooth capacity curve, iso 15.3–15.6 / shared4950 9.5–9.9 tok/s.
- [~] T3a Release/alias prefill scratch during decode. T3b embeddings on demand. T3c F_NOCACHE / no double copy.
      T3d slot padding + heap slack. T3e draft model pays-for-itself check. Each: flag, ledger delta, ABAB. (R3,R6)
      T3c **result invalidated**: the tested binary ignores both cache flags (verified with `strings`). Re-run
      as `evidence/t4/cache` with wt-59-t4i binary; worker evidence says L2 is worth +1.7 tok/s. Others not started.
- [ ] T4 Next-use eviction + hot pinning at ≤10 GB; kept% vs T2 curve. (R4)
      Gated on route-trace LRU-vs-Belady simulation (`bench/analyze_routes.py`) to see if headroom exists.
- [ ] T5 Router-lookahead prefetch at ≤10 GB; ready% and waste bytes. (R5)
- [x] T1b Split SSD vs page-cache reads; GPU-busy vs wall; read-delay sabotage (C1, C2).
      Done via worker FINDINGS §7–8 and T2 counters; C1 remains circular, §8 locality conclusion stands.
- [ ] T5b Zero-copy mmap experts + WILLNEED lookahead behind flag, ABAB (R7).
      Feasibility confirmed: expert file is 16 KiB page-aligned; `MetalBackend.mm:2140-2175` already has
      `newBufferWithBytesNoCopy` for mmap'd weights. Metal max buffer 14.3 GB ⇒ map in ≤4 chunks.
- [ ] T6 Combined gate A1–A4; sabotage checks recorded.
- [x] T7 (L1/R8) shared vs isolated at same arena ≥7.9 GiB: config diff + counters; root cause.
      Done: shared 14.2–14.9 vs isolated 15.3–15.6 ⇒ isolation worth ~0.5 tok/s, not 5. A3 premise wrong.
- [x] T8 (L2/R9) fix shared mode OR small-arena isolation; ABAB vs 14.8 baseline.
      Done: use shared mode at the 10 GB point (no 7.9 GiB floor, costs only 0.5 tok/s).
- [ ] T9 Loop: re-run T6; if FAIL, log gap and go to the biggest lever (A3 rule). Never close as "unreachable".
