# T5g30: register-resident K4 B fragments — rejected

The forced-only `linear_gemm_mma_k4_32x64_4sg_reg_b` candidate decoded packed
K4 words, used `simd_shuffle` to route each state to the lane holding its
matrix-fragment element, and populated the same FP16 fragment elements as the
staged baseline. It retained the activation stage and exact K4/MCG/MMA/finalize
ordering, but removed the decoded B threadgroup tile.

Raw FP32 and finalized FP16 outputs matched bit-for-bit at Q24/Q28/Q32 across
all eight checkpoint projection shapes, with packed offset and guard words.
Deliberately restricting the selector to Q≤16 made the dispatch assertion fail
with observed variant 1 versus expected 15.

Two weighted hot-protocol A/B/A runs used all eight shape multiplicities, two
rotating packed buffers, ten samples per shape and exact output checks on every
arm. The candidate lost at every Q:

| Q | Run 1 baseline ms | Run 1 candidate ms | Change | A/A spread | Run 2 baseline ms | Run 2 candidate ms | Change | A/A spread |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 569.534 | 618.834 | 8.656% slower | 5.935% | 575.247 | 614.051 | 6.746% slower | 4.533% |
| 28 | 536.855 | 568.236 | 5.845% slower | 5.716% | 536.631 | 572.632 | 6.709% slower | 5.835% |
| 32 | 568.279 | 621.012 | 9.279% slower | 6.444% | 555.827 | 607.034 | 9.213% slower | 6.913% |

The direct decode and shuffle instructions cost more than the removed shared
memory traffic. Kernel, pipeline, selector and test were removed. The tile
suite after cleanup passed 17 tests, with 9 ignored, in 28.63 s; formatting
passed. No model was loaded and no default route changed.

Raw logs: `k4-register-b-q24-q28-q32-run1.log`,
`k4-register-b-q24-q28-q32-run2.log`, and
`k4-register-b-q24-q28-q32-fail-first.log`.
