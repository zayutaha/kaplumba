# MTP2 with two GPU-resident MoE layers (2026-12-05)

Four alternating runs used the same 56-token semantic prompt, 256 greedy output tokens, MTP2 (`draft-mtp`, max 2), no expert cache, BF16 KV, 2K context and the 12 GB guard. A keeps all MoE layers on CPU; B uses `--n-cpu-moe 38` (two GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak |
| --- | --- | --- | --- | --- |
| A, all CPU | 4.51 (4.49–4.53) pp/s | 14.59 (14.34–14.83) tg/s | 12.43 (12.37–12.49) s | 664–668 MB |
| B, two GPU layers | 4.42 (3.98–4.85) pp/s | 14.54 (14.51–14.58) tg/s | 12.82 (11.54–14.09) s | 596 MB |

Every 256-token output matched (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). The candidate decode difference is negligible and prefill/TTFT are unstable; retain MTP2 all-CPU. Studio was restored and `/status` returned ready.
