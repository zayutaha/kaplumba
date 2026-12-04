# Eight GPU-resident MoE layers on the 13K prompt (2026-12-05)

Two alternating A/B pairs used the same 13,825-token repeated prompt and 256 greedy output tokens, cache disabled, BF16 KV, 16K context, batch2048/ubatch1024, `--no-repack`, and the 12 GB process-footprint guard. A uses `--cpu-moe`; B uses `--n-cpu-moe 32` (eight GPU-resident MoE layers).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak range |
| --- | --- | --- | --- | --- |
| A, all CPU | 264.4 (263.1–265.7) pp/s | 16.72 (16.02–17.42) tg/s | 52.30 (52.04–52.56) s | 1.002 GB |
| B, eight GPU layers | 272.9 (266.1–279.7) pp/s | 17.76 (17.20–18.32) tg/s | 50.70 (49.44–51.96) s | 1.007–1.009 GB |

All four 256-token outputs matched (SHA-256 `dacd1be9c76ef60e141bf69da300579a662edbd14ca8087e84876ca4f3455b11`). The paired medians show +3.2% prompt throughput, +6.2% decode throughput, and 3.1% lower TTFT. This is a modest but repeatable long-prompt gain, below the 800 pp/s / 90 tg/s goals. Retain eight-layer placement as the best exact profile so far. Studio was restored and ready.
