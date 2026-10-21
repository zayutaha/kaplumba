# Q36 48x64/6SG Direct-A vs 64x64/8SG Direct-A

## Scope

Synthetic K4/MCG/column-major `encode_gemm` comparison at rendered Q=36. The
candidate is forced only in the probe; default dispatch is unchanged. No model
was loaded. Every timed A, B, and A arm creates a fresh packed-weight buffer.
GPU timestamps cover the encode work and exclude CPU fixture generation.

Projection shapes and checkpoint multiplicities:

| K | N | Multiplicity |
|---:|---:|---:|
| 5,376 | 2,048 | 10 |
| 5,376 | 4,096 | 100 |
| 8,192 | 5,376 | 50 |
| 16,384 | 5,376 | 10 |
| 21,504 | 5,376 | 60 |
| 5,376 | 8,192 | 50 |
| 5,376 | 16,384 | 10 |
| 5,376 | 21,504 | 120 |

## Exactness and dispatch

`k4_direct_a64_matches_k4_32x64_at_q36` now runs three routes for every shape:
32x64/4SG, 64x64/8SG Direct-A, and 48x64/6SG Direct-A. It asserts the actual
dispatched variant, raw FP32 bits, and finalized FP16 bits. The candidate
matched both fields on all eight shapes.

Fail-first check changed each candidate activation row stride from
`in_features` to `in_features + 1`. The test failed with a raw-bit mismatch at
Q=36, K=5,376, N=2,048. Restoring the row stride made it pass again.

The 48-row route is eligible only for Q=33–48 and requires transformed input
storage rounded up to the next 8-row load boundary. Its selector checks both
the query range and byte length before choosing the route. The existing
ineligible-route test covers the low-Q/K3/layout fallback; an added Q=49 case
proves high-Q requests fall back to the baseline. Automatic dispatch remains
unchanged.

## Cache-distinct timing

Three preliminary ten-pair probes measured 5.53% gain / 2.47% A/A spread,
4.63% / 1.78%, and 5.87% / 4.45% (with a 20.83% maximum per-shape A/A
median). Since those results straddled the 5% usefulness floor, the probe was
expanded to 30 interleaved A/B/A pairs per shape. Two full 30-pair confirmation
runs measured:

| Run | 64x64 baseline | 48x64 candidate | Gain | Weighted A/A spread | Max shape spread |
|---|---:|---:|---:|---:|---:|
| 30-pair run 1 | 2,918.417 ms | 2,770.695 ms | **5.06%** | 1.59% | 2.63% |
| 30-pair run 2 | 2,911.322 ms | 2,744.141 ms | **5.74%** | 1.89% | 3.71% |

Across the two confirmation runs, weighted baseline/candidate time was
5,829.739/5,514.836 ms (5.40% gain). Each individual run clears
`max(5%, weighted A/A spread)`; the first clears by only 0.06 percentage points.

## Verification

- Targeted exactness test: 1 passed.
- Row-stride sabotage: failed at raw FP32 equality; restored test: 1 passed.
- Full `tile_mma_variants` test binary: 16 passed, 7 ignored.
- Targeted Q36 test under Apple Metal Shader Validation: 1 passed, no reported
  invalid access.
- Full `kaplumba-kernels` crate: 52 unit tests, 5 argmax device tests, 1 fused
  QKV test, 1 MRHS test, 4 packed-offset tests, 2 shared-event tests, and 1
  sliding-attention test passed; tile suite 16 passed / 7 ignored.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- GPU tests ran through `scripts/gpuq try --`; no model load or force-load.

This is projection-only synthetic evidence, not a full-model TTFT result. The
candidate remains off by default pending the production-chat measurement task.
