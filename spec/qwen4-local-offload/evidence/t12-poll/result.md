# T6y: CPU polling 50 vs 100

Same 13,815-token repeated-archive prompt, MTP2 (`n_max=2`), eight GPU-resident MoE layers (`--n-cpu-moe 32`), cache off, BF16 KV, batch/ubatch 2048/1024, 16K context and 256 greedy output tokens. Alternating order: 50, 100, 50, 100. The prompt text is preserved in `prompt.txt`; raw probes and server logs are alongside this report.

| Poll | PP median (tok/s) | TG median (tok/s) | TTFT median (s) | Guarded peak (bytes) |
|---|---:|---:|---:|---:|
| 50 | 227.64 | 48.29 | 60.70 | 1,167,109,432 |
| 100 | 233.34 | 47.13 | 59.26 | 1,168,534,864 |

All four 256-token ID arrays were identical (including across poll levels); MTP accepted 165 draft tokens in each run. Poll 100 changed paired medians by +2.5% PP, -2.4% TG and -2.4% TTFT. These shifts are within ordinary run variation and trade generation speed for a small prompt/first-token improvement, so keep the default poll level 50. This does not materially close the 90 TG / 800 PP targets.
