# 22 cache-size-curve — what does each extra GB of part cache buy?
## Goal
Offline, no model run. Quantify hit rate and projected tg/s versus cache size so a memory decision can be made on
numbers. Today 93 slots/layer ≈ 9.2 GB, LRU 75% in sim, SSD wait 50 of 100 ms per cycle.
## Restrictions
Research only.
## Requirements
R1 Hit rate (LRU, Belady) at 6 sizes. R2 MB/token and projected tg/s per size using the spec-20 cycle model.
## Acceptance
Table committed with the GB→tg/s curve.
