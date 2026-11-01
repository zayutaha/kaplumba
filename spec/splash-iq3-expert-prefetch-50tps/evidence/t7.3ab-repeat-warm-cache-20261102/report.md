# T7.3ab — repeated identical request with warm prompt and expert cache

Date: 2026-11-02 local. Three sequential requests ran in one production-native server process with the exact same 83-token prompt, greedy seed 42, 128-output cap, model and runtime configuration. Throughput uses the native per-request `/status` deltas: completion token IDs divided by decode wall time, excluding TTFT. SSE timestamps are retained only as transport diagnostics.

## Configuration

- Splash binary: `/private/tmp/splash-s2-integrated-build/splash`, source `d760147da3b13ded672b3a1bf82b166e837b51a0`.
- IQ3_S Qwen3.8 Flash Next; 9,200 MiB expert memory; INT8 KV / FP32 state; DFlash/refit 8; `SPLASH_WEIGHT_NOCACHE=1`; ARC/block-isolated overlap/staged; bounded:1 and prefetch limit 1; 8 ahead readers.
- Same process and prompt across all three requests; native status confirmed exactly 128 new output tokens per request and one completed request per delta.

## Results

| Request | Cached prompt tokens | Native decode wall | Native throughput | SSE first-to-last diagnostic |
|---|---:|---:|---:|---:|
| r1 | 0 | 11.063 s | 11.570 tok/s | 11.532 tok/s |
| r2 | 64 | 10.664 s | 12.003 tok/s | 11.957 tok/s |
| r3 | 64 | 11.201 s | 11.428 tok/s | 11.386 tok/s |

The native median is 11.570 tok/s (range 11.428–12.003); ratio of total emitted IDs to total decode wall is 11.661 tok/s. All responses emitted 128 tokens and completed at the configured length cap. Output raw-body hashes differ because server response framing/metadata differs; text equality was not evaluated in this diagnostic.

Receipts and raw bodies: `/tmp/repeat-same-r{1,2,3}.{receipt,raw}.json`. The second request's warm prompt prefix did not produce a repeatable 12 tok/s plateau: r3 returned to 11.43. Swap remained 2,927.19 MB after the sequence; the server was stopped cleanly.

## Interpretation

This tests repeated-request reuse, not a fully resident decode cycle: request prefill still runs and expert-cache reuse was not independently proven. Warm prompt caching reduced TTFT from 10.903 s to about 2.1 s, but TTFT is excluded from decode throughput. These results therefore do not support a 50 tok/s claim and do not falsify the separately measured resident-cycle compute ceiling. They do rule out prompt-prefix reuse alone as the missing ~4.3x sustained decode improvement.

The previously recorded T7.3aa whole-device read sample is not causal attribution and had synchronous sampling overhead. Do not infer that a 72.1% source-byte reduction is required from that one system-wide request window; use a matched unsampled throughput run plus source/service attribution or the preregistered resident-cycle diagnostic.
