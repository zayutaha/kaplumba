# T5g26: 16x64/four-group K4 tile

The new tile covers 16 query rows and 64 output columns with four SIMD groups.
It preserves ascending K accumulation and uses the production K4/MCG transform
and finalizer. It is forced-only; automatic dispatch and chat defaults are
unchanged.

## Correctness

The candidate matched raw FP32 and finalized FP16 bits against 32x64/4SG for
Q14 and Q16 across all eight checkpoint projection shapes, with a nonzero
packed-buffer offset and guard words. Q17 correctly falls back to the existing
baseline. The full `tile_mma_variants` suite passed 17 tests with 9 ignored.

Fail-first changed the candidate selector to report the baseline variant. The
production-entry test failed at dispatch identity with observed 7 versus
expected 14. A separate output-column swap also made raw-bit comparison fail
at Q14. Both mutations were restored. Logs are in
`k4-16x64-fail-first.log`.

## Weighted synthetic A/B/A

Each run used all eight checkpoint projection shapes, checkpoint multiplicity,
the full encode/decode/finalize chain, two rotating identical packed buffers,
and ten interleaved A/B/A samples per shape. This is the hot model-like
synthetic protocol; it is not a cache-distinct full-model run or an end-to-end
TTFT result.

| Q | Run | Baseline ms | Candidate ms | Gain | Weighted A/A |
|---:|---:|---:|---:|---:|---:|
| 14 | 1 | 469.595 | 338.345 | 27.950% | 3.163% |
| 16 | 1 | 474.289 | 342.632 | 27.759% | 2.572% |
| 14 | 2 | 537.300 | 389.890 | 27.435% | 2.552% |
| 16 | 2 | 475.889 | 327.030 | 31.280% | 3.282% |

The candidate clears `max(5%, weighted A/A spread)` in both repetitions at
both query counts. Weighted candidate time is still 327–390 ms for projections
alone, so this result cannot establish sub-300 ms first-visible output. A
full-model A/B, exact-token comparison, memory-pressure capture and the T5h
multi-history measurements remain necessary before any default routing change.

Raw logs: `k4-16x64-q14.log` and `k4-16x64-q14-repeat.log`.
