# T3 — Profile interpretation and next candidate

## Valid whole-request baseline

The controlled Studio baseline in `spec/inkling-performance-100tps/evidence/` remains the valid acceptance evidence:

- Sampled decode: prose 58.9–62.6 tok/s (median 60.7), code 54.8–61.5 (median 56.5), 8K cached follow-up 54.3–57.8 (median 55.3). The current 100 tok/s target fails across all cases; code and 8K medians are below 60.
- Cold prefill: 1K median 603.2, 2K 623.9, 8K 616.4, 16K 587.9 tok/s. The 1,000 tok/s target fails at all four lengths.
- Expert cache: 7 GiB and 6 GiB screens reduced speed, so keep the 8 GiB cap. See `spec/inkling-expert-offload-sweep/evidence/cap-screen-2026-11-28.md`.

## Kernel attribution

The source-matched C++/Metal `decode-profile` output identifies the same MoE expert projection family as the largest cost for both paths:

- 8K prefill: M32 gate/up is 37.8%; M32 down is 17.8%. Together 55.6% of attributed GPU time. Q6K projection is 11.3%; the two largest relative-attention dispatches total about 10.8%.
- Sampled B1 decode: M8 gate/up is 31.4%; M8 down is 18.9%. Together 50.3% of attributed GPU time. Expert load is 7%.

The direct harness uses top-k 20 / top-p .95 when sampling; it is not the acceptance sampler. Its fused decode cycle spread was 27.54–129.97 ms across only eight cycles. Therefore this attribution selects an experiment but makes no throughput claim. Exact output and speed must be rechecked on Studio with top-k 50 / top-p 1.

## Recommended implementation boundary

Create a separate spec to investigate one schedule/occupancy change in the existing MoE gate/up and down projection path at M8 (decode) and M32 (prefill), starting with the dominant M32 prefill tile. Relevant source is `runtime/metal/kernels/common/moe_gguf_expert_tile.h`, instantiated by `runtime/metal/kernels/shared/moe_gguf.metal`.

Keep every output row's K-step reduction and rounding order unchanged; require bitwise output equality against the current kernels for supported expert formats and M8/M32 shapes. Add no scratch or memory growth. A candidate only advances if the direct source-matched profile shows a repeatable kernel win and the full Studio benchmark improves without any sampled output/quality change. Otherwise retain the baseline.
