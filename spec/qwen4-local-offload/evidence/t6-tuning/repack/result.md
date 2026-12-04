# CPU weight repacking screen (2026-12-05)

Compared `--no-repack` to default `--repack` with MTP2, cache disabled, BF16 KV, the established 56-token semantic prompt and 256 greedy output tokens. A/B/A/B alternated the flags.

Both default-repack attempts crossed the 12,000,000,000-byte process-footprint guard during model loading (12,009,679,320 B and 12,006,353,344 B), before a server became ready. They were stopped without inference. The two `--no-repack` controls completed at 4.35/15.74 and 5.06/16.93 pp/s/tg/s; their 256-token outputs matched the established MTP2 sequence (SHA-256 `441b7dbf090c1f521204f7d8e7d20bfecbc0139ed37574e4e6718fc9c43ee3e5`). The control spread is large, so it is not a performance comparison. Default repacking is rejected under the memory cap. Studio was restored and ready.
