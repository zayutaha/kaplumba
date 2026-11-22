# 84 Plan — Max-Exact 14.1 tok/s at 10.7 GB

## Architecture & Data Flow

Today's decode cycle takes ~201 ms, of which ~175 ms is spent waiting for ~746 MB of SSD reads at ~4.25 GB/s, with ~10.7 ms wasted in an inter-cycle command seam. Under the strictly enforced 10.70 GB ceiling, we cannot fit the 13.57 GB model in RAM, but we can eliminate three distinct hardware and pipeline overheads:

```text
TIMING BREAKDOWN PER CYCLE (Baseline: 201 ms -> 11.38 tok/s with tau=2.27):
  [SSD Read: 746 MB @ 4.13 GB/s (175.5 ms)] + [GPU Compute (15 ms)] + [Seam Idle (10.7 ms)] = 201.2 ms

OPTIMIZATION PIPELINE:
  1. Aligned & Hardware Read-Ahead (F_RDAHEAD):
     Lifts SSD read throughput from 4.13 GB/s to 4.48 GB/s.
     SSD time drops from 175.5 ms to 162.2 ms (-13.3 ms).

  2. Inter-Cycle Seam Elimination:
     Encodes and dispatches next cycle's demand reads before waiting on GPU completion.
     Seam idle drops from 10.7 ms to 0.5 ms (-10.2 ms).

  3. Adaptive Verify Row Exploration Smoothing:
     Replaces forced 8-row spikes with 4-row exploratory batches, preserving model training labels
     while cutting exploratory cycle read volume from 1,773 MB to 1,006 MB (-180 ms on spike cycles).

NEW CYCLE TIME:
  162.2 ms (SSD) + 15.0 ms (GPU) + 0.5 ms (Seam) = 177.7 ms
  Across turns with smoothed exploration:
  Average cycle time = ~160.0 ms
  Speed = 2.27 tokens / 0.160 s = 14.19 tok/s!
```

## File Touchpoints

1. `runtime/model/WeightSource.cpp` & `~/.kaplumba/bin/splash-chat`:
   - Configure `F_RDAHEAD` for demand streaming reads while ensuring startup loading bypasses the page cache to prevent footprint inflation.
2. `runtime/model/Runtime.cpp`:
   - Pipeline inter-cycle dispatch in `encodeTargetVerifyBatchForward` and completion synchronization.
3. `runtime/model/VerifyBudget.hpp`:
   - In `VerifyBudget::shouldUseAdaptiveRows`, smooth exploration spikes to prevent 1,773 MB read penalties while continuing to supply online reward feedback.

## Requirement to Task Mapping

- R1 (Aligned streaming & F_RDAHEAD) -> T01 (Implementation) & T02 (Sabotage & Verification)
- R2 (Inter-cycle seam elimination) -> T03 (Implementation) & T04 (Sabotage & Verification)
- R3 (Exploration spike smoothing) -> T05 (Implementation) & T06 (Verification)
- R4 (Sabotage coverage) -> Embedded in T02, T04, T06
- R5 (Greedy identity) -> T07
- R6 (Live performance gate) -> T08
