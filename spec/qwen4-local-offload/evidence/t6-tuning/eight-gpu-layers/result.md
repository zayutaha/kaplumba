# Eight GPU-resident MoE layers, no draft (2026-12-05)

Two alternating A/B pairs used the established 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, `--no-repack`, and the 12 GB process-footprint guard. A uses `--cpu-moe`; B uses `--n-cpu-moe 32` (eight GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, all CPU | 4.40 (4.26–4.55) pp/s | 11.95 (11.85–12.05) tg/s | 12.74 (12.31–13.17) s | 491.1–493.1 MB |
| B, eight GPU layers | 5.49 (5.48–5.49) pp/s | 15.11 (15.01–15.21) tg/s | 10.22 (10.20–10.23) s | 479.0–481.7 MB |

All four 256-token outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). Eight layers improved decode 26.5%, prompt speed 24.6%, and TTFT 19.8% within paired medians. Keep as the best exact semantic-prompt candidate; 16 layers was faster still but diverged at token 61. Studio was restored and ready.
