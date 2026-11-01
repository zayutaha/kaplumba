# T7.3ae — full-after-load versus resident/missing overlap

Date: 2026-11-02 local. Screened the existing `SPLASH_EXPERT_EXECUTION=full|overlap` modes on the same d760147 binary and 9,200 MiB IQ3_S profile. Primary rate uses native `/status` token-ID and decode-wall deltas; TTFT is excluded.

## Fixed configuration

Qwen3.8 Flash Next IQ3_S; 9,200 MiB expert memory; INT8 KV/FP32 state; DFlash/refit8/auto rows; ARC and isolated blocks; bounded:1/prefetch1; 8 ahead readers; `F_NOCACHE=1`; staged tile; same 83-token prompt, greedy seed42, 128 output cap. No profiler, trace, or storage sampler. Binary SHA-256 `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.

## Results

| Execution mode | Request | Cached prompt tokens | Native decode wall | Native rate |
|---|---|---:|---:|---:|
| overlap | staged-control A1 | 0 | 11.298 s | 11.330 tok/s |
| full | B1 | 0 | 11.510 s | 11.121 tok/s |
| full | B2 | 64 | 11.081 s | 11.551 tok/s |

Full's ratio-of-sums across its two requests is 256 / 22.591404 s = 11.331 tok/s, effectively identical to the single overlap control (11.330). All three response text hashes match: `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 characters). This is a small diagnostic, not a replicated significance claim; the warm/cold states differ.

Raw captures/receipts: `/tmp/execution-full-a1.*`, `/tmp/execution-full-a2.*`, `/tmp/tile-staged-a1.*`. The full server exited after teardown; swap ended at 2,919.19 MB, down 8 MB from 2,927.19 MB.

## Decision

Switching from resident/missing overlap to full-after-load did not improve this request rate. Keep overlap for the best profile. Both measured rates remain near 11.3 tok/s; this dispatch policy does not address the dominant expert-source wait and is not the path to 50.
