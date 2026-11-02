# T7.3y — ahead-reader concurrency 1 versus 8

Date: 2026-11-02 local. This rechecks one remaining reader setting using the same 83-token prompt, greedy 128-token cap and seed 42. Primary throughput is the isolated native `/status` request delta; SSE endpoint timing is only a cross-check.

## Method and identity

- Splash source: `d760147da3b13ded672b3a1bf82b166e837b51a0`.
- Rebuilt production binary SHA-256: `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- Model: pinned IQ3_S Qwen3.8 Flash Next layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.
- Fixed profile: 9,200M expert memory; INT8 KV / FP32 state; DFlash prior/refit 8; auto rows; ARC/block-isolated overlap; staged MoE tile; bounded:1 read-ahead and prefetch limit 1; `SPLASH_WEIGHT_NOCACHE=1`; forced load.
- Only changed variable: `SPLASH_AHEAD_READERS=8` versus `1`. Each replicate used a fresh server process and zero cached prompt tokens.
- Order: 8, 1, 8, 1. One model process at a time. No profiler, trace, or synchronous device-counter sampling.
- Primary clock: native `/status` `decode_output_tokens / decode_wall_ms`, bracketed around each isolated request with zero active requests. Each native delta matched 128 completion tokens. TTFT is excluded. The SSE endpoint is retained as a diagnostic only; text-event boundaries are not token IDs.

## Results

| Ahead readers | Replicate 1 native (SSE) tok/s | Replicate 2 native (SSE) tok/s | Native median | Native range |
|---:|---:|---:|---:|---:|
| 8 | 11.481 (11.444) | 11.453 (11.413) | 11.467 | 11.453–11.481 |
| 1 | 11.292 (11.255) | 11.232 (11.196) | 11.262 | 11.232–11.292 |

The 8-reader native median is 1.82% higher than the 1-reader median. This is a small diagnostic effect, not a path to 50 tok/s. All four generated texts have SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 characters). The SSE endpoint estimates happen to be close, within 0.04 tok/s in every run, but are not the throughput clock.

For comparison only, the original Stage 13/15 SSE receipts calculate to 11.118/10.075 tok/s. They lack native `/status` deltas, so these are approximate endpoints and cannot be treated as native throughput. The present `d760147` captures are independent native measurements, not a direct reproduction of the old binaries/configurations.

## Resource limits and decision

The host showed severe memory pressure while the model was resident (193 MB unused in one sample). System swap was 2,895.56M before the sequence and 2,951.19M after it (+55.63M); after clean teardown, `top` showed 16G unused. Receipts recorded zero cached prompt tokens. The experiment did not sample physical device bytes.

Keep the existing 8-reader profile. The result does not establish a stable gain under the memory acceptance gate, and reader tuning cannot supply the roughly 4.4x increase still required. Continue on expert-byte reduction and useful-byte readiness; do not promote this setting screen as a speed milestone.

Receipts and raw SSE bodies are stored beside this report. The capture tool's exact fields are `first_to_last_generated_output_ns` and `native_throughput`; both clocks are retained per replicate.
