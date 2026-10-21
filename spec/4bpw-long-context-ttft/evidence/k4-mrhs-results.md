# K4 MRHS scalar-FMA feasibility probe

Date: 2026-10-21. Forced-only candidate; never enabled by automatic routing.
No model was loaded.

## Exactness gate

The candidate computed one output column per thread and reused each K4 MCG
weight across 32 prompt rows. Through `encode_gemm`'s forced variant hook, raw
FP32 and finalized FP16 outputs matched the production K4 MMA route bit-for-bit
for:

- Q = 1, 7, 31, 32, 33 at K=128, N=128, with 16-byte packed offset and prefix/
  suffix guards.
- Q = 1, 4 at K=5,376, N=2,048, also with guarded packed offsets.

The fail-first mutation added `1.0f` to every decoded weight. The production-
entry test failed at Q=1 on raw FP32 equality; after reverting the mutation,
the exactness test passed. This establishes that the comparison observes the
candidate route and is sensitive to its arithmetic.

## Performance gate

Ten interleaved GPU-timestamped A/B/A samples at Q=28, K=5,376, N=4,096:

| sample | A before (ms) | candidate (ms) | A after (ms) | paired gain |
|---:|---:|---:|---:|---:|
| 1 | 5.597 | 7.606 | 5.599 | −35.8% |
| 2 | 5.588 | 7.599 | 5.607 | −35.8% |
| 3 | 5.627 | 7.566 | 5.579 | −35.0% |
| 4 | 5.607 | 7.584 | 5.590 | −35.5% |
| 5 | 5.591 | 4.150 | 2.412 | −3.7% |
| 6 | 2.105 | 2.801 | 2.211 | −34.8% |
| 7 | 2.395 | 2.999 | 1.816 | −42.4% |
| 8 | 1.796 | 2.458 | 1.480 | −50.1% |
| 9 | 1.623 | 2.023 | 1.386 | −34.5% |
| 10 | 1.330 | 1.701 | 1.237 | −29.8% |

Median paired gain was **−35.0%**. Median A/A absolute delta was **7.2%**.
Even allowing for the measured A/A spread, the candidate is substantially
slower. Retire it without a shape-weighted or model benchmark.

## Decision

The exactness gate passed, but the speed gate failed decisively. The
implementation and forced dispatch were removed; no production default or
checkpoint behavior changed. No model-load test was run.
