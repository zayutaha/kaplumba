# 08 hot-core-layout — put the parts that travel together next to each other on disk
## Goal
Effective read rate is 1.65 GB/s vs a 4.4 GB/s ceiling: we are latency-bound on many small reads (8 parts per
layer scattered across the layer's region). If hot parts are contiguous, one larger read fetches several. Target
66 ms wait → ~45 ms, ~+15%. Not the old "packed experts" (which only grouped by layer) and not reader-count.
## Restrictions
Exact (byte-identical weights, only reordered); no memory increase; microbenchmark gate before any engine change.
## Requirements
R1 Per-layer hot order from real routing logs. R2 Replay microbenchmark on both layouts, no model, 5 runs each.
R3 Loader flag for the remapped file. R4 ABAB tg/s.
## Acceptance
Microbench ≥20% faster, then tg/s ≥+8% ABAB; else written kill with numbers.
