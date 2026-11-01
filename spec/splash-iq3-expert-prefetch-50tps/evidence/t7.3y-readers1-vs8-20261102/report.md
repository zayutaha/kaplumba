# T7.3y — ahead-reader concurrency 1 versus 8

Date: 2026-11-02 local. This rechecks one remaining reader setting using the same 83-token prompt, greedy 128-token cap, seed 42 and receipt clock as the user's Stage 13/15 captures.

## Method and identity

- Splash source: `d760147da3b13ded672b3a1bf82b166e837b51a0`.
- Rebuilt production binary SHA-256: `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- Model: pinned IQ3_S Qwen3.8 Flash Next layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.
- Fixed profile: 9,200M expert memory; INT8 KV / FP32 state; DFlash prior/refit 8; auto rows; ARC/block-isolated overlap; staged MoE tile; bounded:1 read-ahead and prefetch limit 1; `SPLASH_WEIGHT_NOCACHE=1`; forced load.
- Only changed variable: `SPLASH_AHEAD_READERS=8` versus `1`. Each replicate used a fresh server process and zero cached prompt tokens.
- Order: 8, 1, 8, 1. One model process at a time. No profiler, trace, or synchronous device-counter sampling.
- Primary clock: completion tokens divided by first-to-last nonempty reasoning/content SSE event interval; TTFT excluded, matching the user's receipt calculation. Each response had 128 completion tokens and exactly 128 nonempty text events. Native `/status` request deltas were captured alongside it.

## Results

| Ahead readers | Replicate 1 SSE / native tok/s | Replicate 2 SSE / native tok/s | SSE median | SSE range |
|---:|---:|---:|---:|---:|
| 8 | 11.444 / 11.481 | 11.413 / 11.453 | 11.428 | 11.413–11.444 |
| 1 | 11.255 / 11.292 | 11.196 / 11.232 | 11.225 | 11.196–11.255 |

The 8-reader median is 1.81% higher than the 1-reader median. This is a small diagnostic effect, not a path to 50 tok/s. All four generated texts have SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 characters). The native and SSE clocks agree within 0.04 tok/s in every run.

For comparison, the user's original receipts compute to 11.118 tok/s for Stage 13 and 10.075 tok/s for Stage 15 from the same formula. Those receipts therefore use a different binary/configuration or system state than this rebuilt d760147 test; the present result is not a direct reproduction of their Stage 15 setup.

## Resource limits and decision

The host showed severe memory pressure while the model was resident (193 MB unused in one sample). System swap was 2,895.56M before the sequence and 2,951.19M after it (+55.63M); after clean teardown, `top` showed 16G unused. Receipts recorded zero cached prompt tokens. The experiment did not sample physical device bytes.

Keep the existing 8-reader profile. The result does not establish a stable gain under the memory acceptance gate, and reader tuning cannot supply the roughly 4.4x increase still required. Continue on expert-byte reduction and useful-byte readiness; do not promote this setting screen as a speed milestone.

Receipts and raw SSE bodies are stored beside this report. The capture tool's exact fields are `first_to_last_generated_output_ns` and `native_throughput`; both clocks are retained per replicate.
