# 20 missing-33ms — account for the ~33 ms per cycle that is neither kernel nor SSD
## Goal
Cycle ≈142 ms GPU window (idea 12). Kernels ≈43 ms/cycle (idea 01 profiler). SSD wait ≈66 ms (stall audit). The
remaining ≈33 ms (23%) has never been attributed. Find it: GPU idle between read-complete and GPU-start (signal
latency), per-block command-buffer scheduling, encode gaps, cross-block syncs. Research only; propose the fix.
## Restrictions
No behaviour change; env-gated instrumentation only; one model run; exact engine untouched otherwise.
## Requirements
R1 Per-block stamps. R2 Five-bucket classification table per cycle (median over ≥200 cycles). R3 Top removable
bucket named with code location and a concrete fix proposal with expected ms.
## Acceptance
Table committed; buckets sum to the measured cycle within 10%.
