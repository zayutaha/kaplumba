# Spec 104 Handover Notes

## Summary of Completed Work
- **Objective:** Measure exact SSD duty cycle, achieved read bandwidth, and idle gap breakdown during steady-state chat decode on `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (`--expert-memory 4540M`, 2,150 slots).
- **Core Result & Verdict:** **ROOM**. The NVMe SSD is busy only **19.4%** of the decode cycle (50.79 ms out of 300.96 ms). The decode bottleneck is NOT the NVMe SSD throughput; the SSD spends **219.28 ms/cycle** idle waiting on GPU compute for the next layer's router to emit expert IDs.
- **Feasibility of 20 tok/s:** Fully reachable on software alone by overlapping multi-layer speculative read-ahead with GPU attention compute.

## Artifacts in `out104/`
1. `report.md`: Full official report with 5-line executive summary, R1–R5 numbers, and derived ceilings.
2. `trace.jsonl`: Complete 82 MB event trace across 864 cycles, 23,687 routes, and 500,000 reads.
3. `iostat.log`: Concurrent OS-level `iostat -d -w 1 disk0` log (182 1-second samples, 2.06 GB/s average).
4. `analysis_summary.json`: Aggregated metrics parsed from `trace.jsonl` and `iostat.log`.
5. `analyze.py`: Python analysis script reproducing R1–R5 calculations.
6. `run_traced.py`: Benchmark launcher running concurrent `iostat` and `run69q93.py`.
7. `base/` and `traced/`: Raw benchmark output directories (`server.log`, `result.json`).

## Files Touched in Worktree `wt-98-split`
- `runtime/model/SsdBusyTracker.hpp`: Zero-allocation in-memory event buffer for cycles, routes, and reads.
- `runtime/model/WeightSource.cpp`: Extended mmap initialization to activate when `SPLASH_SSD_BUSY_TRACE` or `SPLASH_SSD_TRACE` is set.
- `runtime/model/ExpertStore.cpp`: Hooked `lastRouteStartNs`, `onLayerRoute`, and `onRead` in `readPiece`.
- `runtime/model/Runtime.cpp`: Hooked `onTurnStart`, `onCycleStart` in `decodeAsync`, and `onCycleEnd` in `finalizeDecode`.
- `dev/tests/engine/ssd_busy_test.cpp`: Unit test verifying flag-off zero-cost vs flag-on recording.
- All modifications are flag-gated and default-off. No git commits or stashes were made.
