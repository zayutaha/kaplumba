# T5g31: Q24 tail-skip route — rejected

The existing forced-only 32x64/4SG tail-skip kernel was compared with the
standard 32x64/4SG route at Q24 across all eight checkpoint projection shapes.
Each run used two rotating packed-weight buffers and ten interleaved A/B/A
samples per shape, weighted by checkpoint multiplicity. Every sample checked
actual dispatch plus raw FP32 and finalized FP16 equality.

| Run | Baseline ms | Tail-skip ms | Gain | Weighted A/A spread |
|---:|---:|---:|---:|---:|
| 1 | 567.942 | 586.269 | -3.227% | 6.317% |
| 2 | 568.776 | 587.491 | -3.290% | 5.512% |

The candidate fails the `max(5%, weighted A/A)` gate. Deliberately making the
tail route ineligible caused the probe to fail dispatch identity (observed
variant 1, expected 9). The temporary probe was removed. The existing kernel
and default route were not changed. The full tile suite after cleanup passed
17 tests, 0 failed, 9 ignored in 27.66 s. No model was loaded.

Raw logs: `k4-tail-skip-q24-run1.log`, `k4-tail-skip-q24-run2.log`, and
`k4-tail-skip-q24-fail-first.log`.
