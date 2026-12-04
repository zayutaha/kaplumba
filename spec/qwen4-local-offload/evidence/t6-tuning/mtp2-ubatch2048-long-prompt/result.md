# MTP2 ubatch 1,024 versus 2,048 on the 13K prompt (2026-12-05)

Four alternating runs used MTP2, eight GPU-resident MoE layers (`--n-cpu-moe 32`), cache disabled, BF16 KV, 16,384 context, `--no-repack`, and the 12,000,000,000-byte process-footprint guard. A uses batch/ubatch 2,048/1,024; B uses 4,096/2,048.

| Setting | PP average (range) | TG average (range) | TTFT average (range) | Guard peak |
| --- | ---: | ---: | ---: | ---: |
| A, 2048/1024 | 225.63 (224.42–226.84) pp/s | 20.07 (19.46–20.68) tg/s | 61.29 (60.96–61.62) s | 1.168 GB |
| B, 4096/2048 | 207.91 (205.82–209.99) pp/s | 18.95 (18.61–19.28) tg/s | 66.52 (65.85–67.19) s | 1.302 GB |

All token-ID arrays match (SHA-256 of compact JSON arrays: `c81353ab2310c4ec87136774496a14c3f75d0f1c958abda364527ff57568ae4f`); MTP acceptance stayed 164/180. The larger ubatch reduced prompt speed 7.9%, decode speed 5.6%, and raised TTFT 8.5%; guarded footprint rose 11.4%. Reject 4096/2048 and retain 2048/1024. Host swap remained 3,442 MiB. Studio was restored and ready with `local/inkling-2-mini` selected.
