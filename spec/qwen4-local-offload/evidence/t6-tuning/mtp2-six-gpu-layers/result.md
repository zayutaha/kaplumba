# MTP2 with six versus eight GPU-resident MoE layers (2026-12-05)

Two alternating A/B pairs used the 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, MTP2 max 2 and the 12 GB process-footprint guard. A uses `--n-cpu-moe 32` (eight GPU layers); B uses `--n-cpu-moe 34` (six GPU layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, eight GPU layers | 5.09 (4.92–5.26) pp/s | 16.48 (16.30–16.67) tg/s | 11.03 (10.66–11.40) s | 586.4–590.9 MB |
| B, six GPU layers | 5.24 (5.19–5.29) pp/s | 16.22 (16.17–16.27) tg/s | 10.70 (10.60–10.80) s | 579.8–581.0 MB |

All outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). Six layers were effectively tied on decode (−1.6%) and slightly lower on prompt speed; keep eight layers as the best measured balanced profile. Studio was restored and ready.
