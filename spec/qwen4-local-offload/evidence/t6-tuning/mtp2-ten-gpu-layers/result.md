# MTP2 with ten versus eight GPU-resident MoE layers (2026-12-05)

Two alternating A/B pairs used the 56-token semantic prompt and 256 greedy output tokens, cache disabled, BF16 KV, 2K context, MTP2 max 2, and the 12 GB process-footprint guard. A uses `--n-cpu-moe 32` (eight GPU layers); B uses `--n-cpu-moe 30` (ten GPU layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, eight GPU layers | 5.29 (5.23–5.35) pp/s | 16.29 (16.15–16.43) tg/s | 10.59 (10.47–10.71) s | 587.2–589.5 MB |
| B, ten GPU layers | 5.67 (5.64–5.69) pp/s | 15.68 (15.51–15.85) tg/s | 9.89 (9.85–9.93) s | 597.1–598.4 MB |

All four outputs matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). Ten layers raised PP 7% and lowered TTFT 7%, but reduced decode 4%; keep eight layers for the balanced speed target. Studio was restored and ready.
