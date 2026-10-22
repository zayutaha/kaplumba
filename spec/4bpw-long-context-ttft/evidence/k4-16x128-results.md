# T5g27: 16x128/eight-group K4 tile rejected

The forced-only candidate was compared with the measured 16x64/4SG route at
Q14 and Q16 across the eight checkpoint projection shapes. An initial
exactness run caught an indexing error: eight K fragments were staged into a
64-wide chunk that has only four 16-wide K fragments. After correcting the
loop, raw FP32 and finalized FP16 outputs matched at Q14/Q16 across all shapes
with packed offset 32 and guard words. Q17 fell back to the 128x64 baseline.

The corrected candidate was consistently slower in two weighted hot-protocol
A/B/A runs:

| Q | Run | Baseline ms | Candidate ms | Gain | Weighted A/A |
|---:|---:|---:|---:|---:|---:|
| 14 | 1 | 457.348 | 473.798 | -3.597% | 3.808% |
| 16 | 1 | 347.815 | 359.370 | -3.322% | 5.502% |
| 14 | 2 | 417.039 | 431.258 | -3.410% | 7.130% |
| 16 | 2 | 342.264 | 352.967 | -3.127% | 4.877% |

Remove the candidate kernel, pipeline, selector and tests. No model was loaded
and no default changed. Raw logs: `k4-16x128-q14.log` and
`k4-16x128-q14-repeat.log`.
