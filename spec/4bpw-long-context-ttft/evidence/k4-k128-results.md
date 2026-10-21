# T5g7 KCHUNK=128 on 32x64/4SG

The forced-only 32x64/4SG KCHUNK=128 pipeline compiled and was selected by the
actual dispatch. M4 reports a 32,768 B device threadgroup-memory limit; the
pipeline uses 26,624 B static memory and supports 1,024 threads (the route
launches 128). Raw FP32 and finalized FP16 bits matched across the 22-query
boundary suite, packed offsets, and all eight model projection shapes at Q=33.
Changing the MMA loop to execute only half the K chunk failed raw equality at
Q=1; restoring the full loop passed.

The interleaved 10-rep A/B/A measurement used GPU timestamps, production
`encode_gemm` including input transform and finalizer, preallocated shared
buffers, two rotating packed-weight buffers, and all eight model shapes
weighted by checkpoint multiplicity. Units are milliseconds.

| Q | K64 baseline A median | K128 candidate median | K64 baseline A repeat median | Candidate change vs mean A | Paired A/A delta |
|---:|---:|---:|---:|---:|---:|
| 28 | 505.238 | 868.478 | 511.184 | +70.89% slower | 1.48% |
| 29 | 499.766 | 866.404 | 503.785 | +72.67% slower | 0.41% |
| 33 | 826.985 | 1106.515 | 831.567 | +33.43% slower | 0.67% |
| 51 | 833.113 | 1235.605 | 839.008 | +47.79% slower | 0.82% |

The larger staging and sixteen MMA steps per K chunk do not pay off; retire the
candidate. No default or persistent kernel/dispatch change remains. Raw samples
are in `k4-k128-probe.csv`. This synthetic, shape-weighted probe does not prove
full chat TTFT, model logits/token identity, long-context behavior, or swap
acceptance. No model was loaded.
