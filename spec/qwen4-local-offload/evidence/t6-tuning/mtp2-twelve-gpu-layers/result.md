# MTP2 with twelve versus eight GPU-resident MoE layers (2026-12-05)

Two alternating A/B pairs used the 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, MTP2 max 2, and the 12 GB process-footprint guard. A uses `--n-cpu-moe 32` (eight GPU layers); B uses `--n-cpu-moe 28` (twelve GPU layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, eight GPU layers | 5.35 (5.31–5.38) pp/s | 16.75 (16.34–17.17) tg/s | 10.48 (10.42–10.55) s | 587.1–587.2 MB |
| B, twelve GPU layers | 6.26 (6.19–6.33) pp/s | 14.26 (14.09–14.43) tg/s | 8.95 (8.85–9.06) s | 595.2–596.0 MB |

All four outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). Twelve layers raised prompt throughput 17% and lowered TTFT 15%, but reduced decode 15%. Keep eight layers as the better balanced profile. Studio was restored and ready.
