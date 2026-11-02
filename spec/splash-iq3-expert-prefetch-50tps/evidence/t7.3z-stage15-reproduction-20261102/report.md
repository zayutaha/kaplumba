# T7.3z — reproduce the Stage 15 wide-prior receipt

Date: 2026-11-02 local. This reruns the user's 128-token Stage 15 profile on rebuilt source, including a cold first request and warm second request. Primary rate uses isolated native `/status` decode token/wall deltas; SSE endpoint timing is a cross-check only.

## Matched profile and identity

- Splash source `d760147da3b13ded672b3a1bf82b166e837b51a0`; rebuilt binary SHA-256 `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- Pinned IQ3_S Qwen3.8 Flash Next model; 9,200M expert memory, INT8 KV / FP32 state, DFlash/refit-8, `SPLASH_VERIFY_PRIOR=wide`, `SPLASH_VERIFY_ROWS=auto`, ARC/block-isolated overlap, staged MoE tile, bounded:1/prefetch limit 1, 8 ahead readers, `SPLASH_WEIGHT_NOCACHE=0`, forced load.
- Same 83-token prompt, greedy temperature 0, seed 42, 128 output cap. One server process handled both requests; r1 reused a 64-token prompt prefix, matching the original Stage 15 warm receipt. No profiler, decode trace or device-counter sampler.

## Results

| Receipt | Prompt cache | SSE interval | SSE endpoint estimate | Native decode wall | Native rate (primary) |
|---|---:|---:|---:|---:|---:|
| Original Stage 15 r0 | 0 | 16.165 s | 7.918 tok/s | not captured | — |
| Reproduction r0 | 0 | 15.881 s | 8.060 tok/s | 15.850 s | 8.076 tok/s |
| Original Stage 15 r1 | 64 | 12.705 s | 10.075 tok/s | not captured | — |
| Reproduction r1 | 64 | 12.553 s | 10.197 tok/s | 12.519 s | 10.224 tok/s |

The old receipts calculate to 7.918/10.075 tok/s by the SSE endpoint formula, but contain no native `/status` counters; their native rates therefore remain unknown. The rebuilt process measured 8.076 tok/s cold and 10.224 tok/s warm natively. All four original/reproduction responses contain 128 nonempty SSE deltas and have the same visible-text SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 bytes). SSE endpoint estimates happen to be close in this workload, but this does not make event timing a token clock.

## Interpretation

The reproduced warm native output rate is 10.224 tok/s (97.8 ms/output); 50 tok/s requires 20 ms/output, or 4.89x more throughput. The historical 56.5 ms `last_gpu_ms` is a single command span and excludes the complete request's host/storage gaps; it cannot substitute for the 12.519 s native decode wall. The original and current binary identities differ. This run measures the current rebuilt operating point; it cannot prove the historical receipt's native rate because those native counters were not saved.

The earlier reader screen used `dflash` and `SPLASH_WEIGHT_NOCACHE=1`, so it was a different profile. Stage 15 used `wide` and `SPLASH_WEIGHT_NOCACHE=0`; do not compare those arms as a single-variable test. This reproduction validates the benchmark and current Stage 15 operating point, not a speedup. Detailed receipts/raw bodies are adjacent.
