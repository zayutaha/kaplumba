# T5g8 direct 32-bit K4 state extraction

The candidate replaced the 64-bit K4 window with 32-bit shifts/ORs. CPU
comparison against the generic EXL3 extractor matched all eight states for
every lane over 8,192 seeded word arrays (2,097,152 state comparisons). Actual
GPU raw FP32 and finalized FP16 bits matched across the 22-query boundary set,
packed offsets, and all eight model projection shapes at Q=33. Changing the
high-word condition from `shift > 16` to `shift > 20` failed the raw-bit test at
Q=1; restoring it passed.

The interleaved 10-rep A/B/A measurement used GPU timestamps, production
`encode_gemm`, preallocated shared buffers, two rotating packed-weight buffers,
and all eight model shapes weighted by checkpoint multiplicity. Units are
milliseconds.

| Q | Baseline A median | Direct32 candidate median | Baseline A repeat median | Candidate change vs mean A | Paired A/A delta |
|---:|---:|---:|---:|---:|---:|
| 28 | 539.652 | 534.691 | 536.831 | −0.66% faster | 3.54% |
| 29 | 497.614 | 493.621 | 491.445 | −0.18% faster | 1.64% |
| 33 | 829.677 | 833.216 | 829.232 | +0.45% slower | 0.80% |
| 51 | 833.856 | 843.599 | 833.025 | +1.22% slower | 0.79% |

The changes are within measurement noise and below the 5% gate. Retire the
candidate; no default or persistent code change remains. Raw samples are in
`k4-direct32-probe.csv`. This is synthetic projection evidence only; no model
was loaded.
