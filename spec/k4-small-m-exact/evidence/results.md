# T5g40 result: 8x32/4SG small-M K4 tile rejected

Candidate `linear_gemm_mma_k4_8x32_4sg` was bit-exact across all eight
checkpoint projection shapes at Q=1,7,8,9,14,16,24,25,31,32 with a 32-byte
packed offset and output canaries. Forced Q33 correctly fell back. A fail-first
mutation of the selected variant ID failed with observed 1, expected 22. The
full tile suite passed after candidate cleanup (18 passed, 12 ignored).

Two independent ten-sample weighted hot-protocol A/B/A runs compared with
32x64/4SG. Times are weighted projection-chain milliseconds; positive gain
means faster candidate.

| Rendered Q | Run 1 gain | Run 1 weighted A/A | Run 2 gain | Run 2 weighted A/A |
|---:|---:|---:|---:|---:|
| 14 | +15.782% | 3.590% | +17.960% | 3.447% |
| 16 | +13.876% | 3.188% | +15.883% | 2.831% |
| 24 | -12.757% | 2.439% | -10.343% | 3.673% |
| 26 | -43.049% | 3.885% | -44.933% | 4.245% |
| 28 | -41.157% | 4.800% | -40.977% | 4.201% |
| 29 | -35.274% | 6.146% | -39.346% | 5.691% |
| 32 | -29.994% | 4.255% | -42.010% | 4.220% |

The gain is confined to very short Q14/Q16 turns. Q24–32, which cover the
intended typical-chat rendered range, are decisively slower, so the candidate
cannot advance toward the <300 ms target. Removed the kernel, pipeline,
selector, exactness probe and timing probe. No default or model run occurred.

Raw logs: [`fail-first.log`](fail-first.log), [`exactness.log`](exactness.log),
[`run1.log`](run1.log), [`run2.log`](run2.log), and
[`cleanup-suite.log`](cleanup-suite.log).
