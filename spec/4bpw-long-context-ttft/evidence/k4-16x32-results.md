# T5g25: 16x32 K4 tile rejected

The forced 16x32/two-SIMD-group candidate was compared with 32x64/4SG across
the eight checkpoint projection shapes at Q14 and Q16. All runs preserved raw
and finalized output bits and confirmed the selected kernel ID. The candidate
did not meet the speed gate in either complete run:

| Query rows | Run | Baseline weighted ms | Candidate weighted ms | Gain | A/A spread |
|---:|---:|---:|---:|---:|---:|
| 14 | 1 | 533.288 | 554.939 | -4.060% | 1.872% |
| 16 | 1 | 476.878 | 549.058 | -15.136% | 3.096% |
| 14 | 2 | 527.778 | 561.281 | -6.348% | 2.661% |
| 16 | 2 | 474.477 | 540.734 | -13.964% | 1.663% |

The candidate is slower beyond measurement spread. Its code and probe were
removed. Full sample data is in `k4-16x32-q14.log`; dispatch fail-first proof
is in `k4-16x32-fail-first.log` (expected variant 14, observed baseline 7).
No model was loaded for this experiment.
