# Cache-distinct Q36 Direct-A64 versus 32x64 result

At rendered query count 36, the existing 64x64/8SG Direct-A kernel was
compared with the 32x64/4SG route. Every timed A/B/A arm built a new packed
weight buffer. Eight projection shapes were weighted by checkpoint
multiplicity. No model was loaded.

| Route | Checkpoint-weighted GPU time |
|---|---:|
| 32x64/4SG | 3785.055 ms |
| 64x64/8SG Direct-A | 2877.353 ms |

Weighted gain was 23.98%; weighted shape A/A spread was 6.14%; maximum
per-shape A/A median was 12.94%. The gain exceeds `max(5%, weighted A/A
spread)`. All eight shapes had lower candidate medians.

The non-ignored Q36 exactness test passed on all eight shapes with actual
dispatch checks, identical raw FP32 bits and finalized FP16 bits. This is a
synthetic projection result only; it does not establish first-visible TTFT or
model output equivalence. The candidate remains off by default.
