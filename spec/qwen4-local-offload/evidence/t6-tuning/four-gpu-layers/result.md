# Four GPU-resident MoE layers, no draft (2026-12-05)

Two alternating A/B pairs used the established 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, `--no-repack`, and the 12 GB process-footprint guard. A uses `--cpu-moe`; B uses `--n-cpu-moe 36` (four GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, all CPU | 4.92 (4.65–5.20) pp/s | 12.55 (12.06–13.05) tg/s | 11.42 (10.79–12.06) s | 491.0–491.8 MB |
| B, four GPU layers | 4.98 (4.60–5.37) pp/s | 14.52 (14.34–14.70) tg/s | 11.31 (10.44–12.18) s | 492.2–492.5 MB |

All four 256-token outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). Four layers improved decode by 15.7% within the paired medians, with prompt speed and TTFT effectively tied. Keep as a decode-focused candidate; all-CPU remains the balanced reference. Studio was restored and ready.
