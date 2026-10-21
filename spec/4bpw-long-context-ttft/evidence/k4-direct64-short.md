# K4 64x64 Direct-A short-batch result

The candidate matched the current 32x64/4SG route's raw FP32 and finalized
FP16 bits at Q=28 and Q=29 across all eight checkpoint projection shapes.
Dispatch identity was checked for both variants.

Ten GPU-stamped A/B/A samples per shape, weighted by layer multiplicity, gave:

| Q | 32x64 baseline | 64x64 Direct-A | Candidate gain | Max shape A/A spread |
|---:|---:|---:|---:|---:|
| 28 | 559.868 ms | 675.550 ms | -20.66% | 12.33% |
| 29 | 499.070 ms | 612.438 ms | -22.72% | 6.03% |

The candidate is slower and fails the `max(5%, A/A spread)` gate. Its separate
Q=33/34/39/43/51 result remains recorded in `k4-direct-a-results.md`; this
short-batch result does not change production routing. No model was loaded.
