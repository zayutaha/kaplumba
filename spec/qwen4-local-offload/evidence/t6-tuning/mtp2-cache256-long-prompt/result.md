# MTP2 cache-off versus 256 MiB expert cache on the 13K prompt (2026-12-05)

Four alternating runs used MTP2, eight GPU-resident MoE layers (`--n-cpu-moe 32`), BF16 KV, 16,384 context, batch/ubatch 2,048/1,024, `--no-repack`, and the 12,000,000,000-byte process-footprint guard. A disables the expert cache; B sets `--moe-cache-mib 256`.

| Cache | PP average (range) | TG average (range) | TTFT average (range) | Guard peak |
| --- | ---: | ---: | ---: | ---: |
| A, 0 MiB | 223.85 (223.16–224.55) pp/s | 20.32 (19.85–20.79) tg/s | 61.77 (61.58–61.96) s | 1.167–1.169 GB |
| B, 256 MiB | 220.24 (219.44–221.05) pp/s | 9.36 (9.35–9.37) tg/s | 62.78 (62.56–63.01) s | 1.444–1.447 GB |

All four token-ID arrays match (SHA-256 of compact JSON arrays: `c81353ab2310c4ec87136774496a14c3f75d0f1c958abda364527ff57568ae4f`); MTP acceptance stayed 164/180. The small cache lowered decode speed 54.0%, prompt speed 1.6%, raised TTFT 1.6%, and raised guarded footprint 23.7%. Reject cache use; retain cache-off. Host swap remained 3,418 MiB. Studio was restored and ready with `local/inkling-2-mini` selected.
