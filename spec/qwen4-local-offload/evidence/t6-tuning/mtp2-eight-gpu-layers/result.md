# MTP2 with eight GPU-resident MoE layers (2026-12-05)

Two alternating A/B pairs used the 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, MTP2 (`draft-mtp`, max 2), and the 12 GB process-footprint guard. A uses all-CPU experts; B uses `--n-cpu-moe 32` (eight GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, MTP2 all CPU | 4.08 (3.73–4.44) pp/s | 15.84 (15.76–15.92) tg/s | 13.83 (12.63–15.03) s | 664.6–665.3 MB |
| B, MTP2 + eight GPU layers | 5.20 (5.17–5.24) pp/s | 17.37 (17.22–17.52) tg/s | 10.77 (10.70–10.84) s | 591.1–591.2 MB |

All four 256-token outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). The combined profile improved decode 9.6%, prompt speed 27.5%, and TTFT 22.1% within paired medians. Keep as best semantic-prompt candidate pending long-prompt validation. Studio was restored and ready.
