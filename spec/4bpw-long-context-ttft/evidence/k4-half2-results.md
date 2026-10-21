# T5g9 paired half2 K4 conversion

The candidate decoded the two MCG half-word states already paired by the
32x64/4SG K4 loop and replaced two scalar FP16 additions with one elementwise
`half2` addition. The pipeline compiled on the M4 Pro. Its GPU test matched raw
FP32 and finalized FP16 outputs at 22 query boundaries, packed offsets, and all
eight model projection shapes at Q=33. Changing the second state's source shift
from `12 - 4*j` to `8 - 4*j` failed raw equality at Q=1; restoring it passed.

The weighted interleaved A/B/A probe ran production `encode_gemm` with GPU
timestamps, two rotating packed-weight buffers, warmed pipelines, and the eight
model projection shapes weighted by checkpoint multiplicity. It used 10 reps at
Q=28,29,33,51. Units are weighted milliseconds.

| Q | Baseline A median | half2 candidate median | A repeat median | Candidate change vs mean A | Paired A/A delta |
|---:|---:|---:|---:|---:|---:|
| 28 | 518.820 | 519.502 | 511.853 | +0.81% slower | 2.07% |
| 29 | 508.679 | 502.635 | 491.914 | +0.47% slower | 0.85% |
| 33 | 828.617 | 841.329 | 832.341 | +1.31% slower | 0.57% |
| 51 | 834.553 | 837.123 | 831.531 | +0.49% slower | 1.10% |

No result exceeds the 5% usefulness threshold. The candidate is retired and
removed. The best measured K4 tile remains about 0.5 s in the short Q=28/29
projection fixture, so this experiment does not meet the <300 ms first-visible
chat target. Raw samples are in `k4-half2-probe.csv`. This is a synthetic
projection measurement; no model was loaded and it does not establish end-to-end
TTFT or full-model logit/token identity.
