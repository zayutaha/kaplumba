# T5g23: hot-protocol K4 short-query sweep

Command:

```sh
scripts/gpuq try -- cargo test -p kaplumba-kernels --test tile_mma_variants \
  k4_hot_model_like_short_query_sweep -- --exact --ignored --nocapture
```

The complete raw output is in [`k4-hot-q-sweep.log`](k4-hot-q-sweep.log).
No model was loaded. The probe used the complete production K4 decode,
transform, GEMM, and finalize chain, two rotating identical packed-weight
buffers, ten interleaved A/B/A samples, all eight checkpoint projection
shapes, and checkpoint multiplicities. Every timed comparison asserted actual
dispatch identity and exact raw FP32 and finalized FP16 outputs.

## Weighted totals

| Q | 128x64 → 32x64 gain | weighted A/A | max per-shape A/A | rows 128 → 32 |
|---:|---:|---:|---:|---:|
| 14 | 64.16% | 1.47% | 2.14% | 128 → 32 |
| 16 | 63.84% | 1.60% | 3.06% | 128 → 32 |
| 20 | 62.59% | 1.04% | 1.79% | 128 → 32 |
| 24 | 60.97% | 1.23% | 2.82% | 128 → 32 |
| 26 | 60.77% | 1.36% | 2.03% | 128 → 32 |
| 28 | 60.53% | 1.17% | 1.82% | 128 → 32 |
| 29 | 60.05% | 1.53% | 2.40% | 128 → 32 |
| 32 | 58.93% | 2.36% | 4.86% | 128 → 32 |
| 33 | 35.62% | 0.66% | 7.34% | 128 → 64 |
| 36 | 35.61% | 1.62% | 8.00% | 128 → 64 |
| 48 | 35.31% | 3.01% | 26.41% | 128 → 64 |
| 49 | 33.82% | 2.75% | 25.31% | 128 → 64 |
| 64 | 23.43% | 3.71% | 48.58% | 128 → 64 |

At Q≥33, the separate 32x64 versus 64x64 Direct-A gains were 24.27%, 22.69%,
13.53%, 13.77%, and 20.56% at Q=33,36,48,49,64. Weighted A/A was 3.42%,
3.60%, 4.72%, 6.14%, and 17.73%. A prior run varied substantially at Q64
(7.28% gain, 14.22% A/A), so larger-query results are noisy and do not qualify
a long-query default. The short Q14–32 results stayed consistent between runs.

The actual `--chat` first turn for `hi` had Q=14 (14 prefill + 9 generated
tokens). At Q14, the weighted synthetic projection total fell from 1355.286 ms
to 485.697 ms. This is not a full-model latency prediction. The hot Q28
baseline/candidate totals (1315.095/519.026 ms) are about 3.8x/4.4x faster than
the corresponding cache-distinct Q28 totals (5027.025/2281.570 ms) in
[`k4-32x64-vs-128x64-cache-distinct.md`](k4-32x64-vs-128x64-cache-distinct.md);
the two protocols must not be combined arithmetically.

## Chat smoke and failure injection

Before the CLI default was wired, one baseline `--chat` turn returned
“Hello! How can I help you today?” at 1807 ms TTFT. Three candidate turns with
`KAPLUMBA_K4_32X64_4SG=1`, each reset to the same first-turn prompt, returned
the same text at 850, 1008, and 810 ms (median 850 ms). This sample is
diagnostic and does not meet the formal ten-run/history-bucket acceptance.
Decode samples varied and this prefill route does not target single-token
decode throughput.

Fail-first changed the candidate call to dispatch the baseline variant. The
probe failed immediately at the dispatch assertion with `left: 5, right: 7`.
The mutation was reverted. The clean full sweep passed: 1 test passed in
48.53 s after restoration.
