# T5 cache screen

Same 13,825-token repeated archive prompt, 256 greedy output tokens, BF16 KV, 16,384 context, batch 2,048 / ubatch 1,024, `--cpu-moe`, mmap/lazy, no MTP draft, and same llama.cpp build. Cache is the only changed setting. Every run used the 12,000,000,000-byte process-footprint guard and the wrapper restored Inkling Studio afterward.

| Expert cache | Runs | Median prefill tok/s | Median decode tok/s | Median guarded peak | Output IDs |
|---:|---:|---:|---:|---:|---|
| 0 MiB | 2 | 250.27 | 15.01 | 1,135,528,972 B | Exact match |
| 2,048 MiB | 3 | 240.44 | 8.32 | 3,294,769,736 B | Exact match |
| 8,192 MiB | 1 | 68.66 | 6.91 | 9,717,466,160 B | Exact match |

All six output arrays hash to `c81353ab2310c4ec87136774496a14c3f75d0f1c958abda364527ff57568ae4f`. The no-cache decode median is 80.3% faster than the 2 GiB median; prefill is 4.1% faster. The 8 GiB profile is a clear regression and approaches the cap.

No-cache peak sampled RSS was 14.63–14.75 GiB while guarded physical footprint was about 1.14 GB; with 2 GiB cache, RSS was 15.16 GiB and guarded footprint 3.29 GB. These metrics are different and must not be conflated. Swap stayed at 2,502.56 MiB before/after both no-cache runs; the 8 GiB run changed from 2,510.56 to 2,502.56 MiB. The noisy pre-existing swap occupancy did not grow during the no-cache tests.

Run artifacts retain the response JSON, full server log, and before/after swap snapshots in each subdirectory. Raw temporary directories: `/tmp/kaplumba-qwen4-alone.gQsXUW`, `z5Cy7a`, `MUZJ9J` (2 GiB); `MliLY2`, `n4xjSY` (0 MiB); `D4VfG2` (8 GiB). These measurements establish parity for this synthetic repetitive prompt, not general answer quality.
