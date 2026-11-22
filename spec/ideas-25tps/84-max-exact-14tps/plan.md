# 84 Plan — Max-Exact 14 tok/s at 10.7 GB

## Architecture & Data Flow

Today's decode cycle takes ~189 ms, of which ~174 ms is spent waiting for ~740 MB of SSD reads at ~4.25 GB/s. Under the strict 10.70 GB ceiling, we cannot fit the 13.57 GB model in RAM, but we can eliminate three distinct sources of hardware inefficiency:

```text
1. Read Queue Interleaving:
   Today:   [Gate_0] [Gate_1] ... [Gate_9] [Up_0] [Up_1] ... [Up_9] [Down_0] ...
            (Projections of Expert 0 are separated by 10 requests -> 3 separate random SSD seeks)
   New:     [Gate_0][Up_0][Down_0]  [Gate_1][Up_1][Down_1] ...
            (All 3 projections are adjacent -> SSD controller merges into a single contiguous read!)

2. Sampled Verify Exploration Spikes:
   Today:   Every 32 cycles, force verifying all 8 rows -> 1,790 MB SSD read spike (421 ms stall!)
   New:     In sampled mode, clamp exploration to kSampledMaxRows (4 rows) -> eliminates 421 ms stalls!

3. Page Cache Tie-Breaking:
   Today:   Victim selection in GlobalSlotPool uses arbitrary slot index tie-break (i < victim).
   New:     Tie-break prefers slots resident in OS file cache -> eliminates cold SSD read on re-demand!
```

## File Touchpoints

1. `runtime/model/ExpertStore.cpp`:
   - Lines 1823–1831: Change `emitPacked` loop from $z$-major to $k$-major.
   - For each expert $k$, emit $z \in [0, 2]$ sequentially.
2. `runtime/model/VerifyBudget.hpp` & `VerifyBudget.cpp`:
   - In `VerifyBudget::shouldUseAdaptiveRows`, ensure sampled exploration cycles respect `kSampledMaxRows` rather than forcing all 8 query rows.
3. `runtime/model/GlobalSlotPool.hpp`:
   - In `findL2Victim()` (lines 306–316) and `findOwnL1Victim()` (lines 318–329): refine tie-breaking logic.

## Requirement to Task Mapping

- R1 (Expert-major emission) -> T01 (Implementation) & T02 (Sabotage & Unit test)
- R2 (Sampled exploration clamp) -> T03 (Implementation) & T04 (Sabotage & Unit test)
- R3 (Page-cache tie break) -> T05 (Implementation & Verification)
- R4 (Sabotage coverage) -> Embedded in T02, T04, T06
- R5 (Greedy identity) -> T07
- R6 (Live performance gate) -> T08
