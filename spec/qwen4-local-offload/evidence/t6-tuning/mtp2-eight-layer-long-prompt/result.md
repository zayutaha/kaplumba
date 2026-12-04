# MTP2 plus eight GPU-resident MoE layers on the 13K prompt (2026-12-05)

Two alternating A/B pairs used the same 13,825-token repeated prompt and 256 greedy output tokens, cache disabled, BF16 KV, 16K context, batch2048/ubatch1024, MTP2 (`draft-mtp`, max 2), and the 12 GB process-footprint guard. A uses MTP2 with all-CPU experts; B adds `--n-cpu-moe 32` (eight GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, MTP2 all CPU | 226.2 (213.5–239.0) pp/s | 20.96 (20.42–21.49) tg/s | 61.32 (57.86–64.78) s | 1.294–1.302 GB |
| B, MTP2 + eight GPU layers | 230.1 (226.1–234.0) pp/s | 22.58 (21.89–23.26) tg/s | 60.12 (59.08–61.17) s | 1.169–1.172 GB |

All four 256-token outputs matched (SHA-256 `dacd1be9c76ef60e141bf69da300579a662edbd14ca8087e84876ca4f3455b11`), and MTP accepted the same 164/180 draft tokens in each run. The paired medians improved PP 1.7%, TG 7.7%, and TTFT 2.0%; the TG improvement was positive in both pairs. Keep as best exact profile so far, though it remains far below 800 pp/s / 90 tg/s. Studio was restored and ready.
