# T7.4d width screen (interim)

Date: 2026-11-02. Source/binary: `/private/tmp/splash-s2-integrated`, Splash `87713df` + `d760147`, rebuilt `build/splash`. Model: pinned IQ3_S; 9,200M expert cache, INT8 KV, FP32 state, 8,192 max context; `F_NOCACHE=1`, 8 ahead readers, staged MoE tile, ARC/overlap, bounded:1 read ahead, DFlash prior/refit 8. Same 83-token prompt, 128 outputs, seed 42, native `/status` request deltas, no device-counter sampling. Each row is an isolated server process and one model process at a time.

## Sampled T=1, top-p=.95, top-k=2

Alternating order: auto, fixed2, auto, fixed2, fixed3, auto, fixed3.

| Row policy | Native tok/s | Median | Range | Completion text SHA-256 |
|---|---:|---:|---:|---|
| auto safe pre-draw maximum | 7.868, 7.873, 7.789, 7.744 | 7.829 | 7.744–7.873 | `8af09215841e299d4ab7cb1645c2594d2abc46f8c90d5abd43a4411e46b5b871` (all repeats) |
| fixed2 | 10.426, 10.501 | 10.464 | 10.426–10.501 | `4db84667ad61db621e48d96beaddb3fa93b98c7c9d93b3cbccf0adb657e93059` (both repeats) |
| fixed3 | 10.693, 10.667 | 10.680 | 10.667–10.693 | `27a6332bf8ae228b5a3c4e8b9ffbfde1d79a015010fd2a61144d539a71a417aa` (both repeats) |

The static width policies improved this sampled workload over safe auto: fixed2 +33.6% and fixed3 +36.4% relative to the auto median. Fixed3 was +2.1% over fixed2, a smaller difference that needs more repetitions. Each setting reproduced its own text exactly at the same seed; output text differs between width settings. Same-seed cross-setting identity is not a sampling-distribution proof, and no statistical exactness claim is made here. The pre-draw fixed width removes the known proposal-conditioned stopping decision; retain a distribution proof for the acceptance/residual sampler before promotion.

## Greedy T=0 control

One 128-token request per arm: auto 11.230 tok/s, fixed2 11.258, fixed3 11.176. All three have the same output SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`. The differences are below the established run spread. No greedy speed gain is demonstrated; need interleaved repeats before closing the greedy sub-screen.

## Resource observations and limits

All runs logged the native memory-pressure warning. Point-in-time native process footprints sampled after requests ranged from 17,150,431,600 to 17,151,185,312 B, below the 18 GiB guard. System swap went from 2,927.56M to 2,903.56M over the overall sequence (no increase). These are point samples, not lifetime peaks. Per-arm `metrics.drafted_tokens` / `accepted_draft_tokens` were not captured, so accepted/emitted tokens per cycle still need a trace-off status bracket or separate trace run. Request receipts and raw SSE bodies are saved beside this report.

## Decision so far

Fixed3 is a promising sampled-only width arm, not a path to the 50 tok/s target by itself: its best measured native rate here is 10.693 tok/s. Greedy, which matches the original 11 tok/s workload, shows no width gain. T7.4d remains open for repeated greedy interleaving, accepted/emitted counters, and exactness/resource review. Continue to the demand-readiness path; do not promote fixed3 globally from this screen.
