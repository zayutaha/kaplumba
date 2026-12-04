# MTP2 eight versus nine GPU-resident MoE layers (2026-12-05)

Four alternating runs used the same 13,825-token prompt and 256 greedy outputs, MTP2, cache disabled, BF16 KV, 16,384 context, batch 2,048 / ubatch 1,024, `--no-repack`, and the 12,000,000,000-byte process-footprint guard. A uses eight GPU-resident MoE layers (`--n-cpu-moe 32`); B uses nine (`--n-cpu-moe 31`).

| Placement | PP average (range) | TG average (range) | TTFT average (range) | Guard peak |
| --- | ---: | ---: | ---: | ---: |
| A, eight layers | 223.36 (220.79–225.93) pp/s | 21.00 (20.40–21.60) tg/s | 61.92 (61.20–62.63) s | 1.170–1.171 GB |
| B, nine layers | 219.45 (217.09–221.80) pp/s | 21.75 (21.45–22.05) tg/s | 63.02 (62.35–63.69) s | 1.159–1.160 GB |

All four generated token-ID arrays match (SHA-256 of compact JSON token arrays: `c81353ab2310c4ec87136774496a14c3f75d0f1c958abda364527ff57568ae4f`). MTP acceptance stayed 164/180 in every run. Each nine-layer run decoded faster (+5.1% and +2.1%), but prompt speed fell 1.7–1.8% and TTFT rose 1.7–1.9%. Keep eight layers as the balanced profile; nine is only a decode-focused option and does not materially close either target gap. Host swap was unchanged at 3,450 MiB. Studio was restored and `/status` returned ready; `/v1/models` listed `local/inkling-2-mini`.
