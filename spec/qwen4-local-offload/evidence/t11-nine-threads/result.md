# T11: 9 versus 10 decode threads (2026-12-05)

A/B/A/B used the same reconstructed 13,815-token archive prompt, 256 greedy output tokens, MTP2, eight GPU-resident MoE layers (`--n-cpu-moe 32`), BF16 KV, 16K context, batch/ubatch 2048/1024, cache off, mmap/lazy, no repack, and the 12 GB process guard. Batch threads stayed at 10; A uses `-t 10`, B uses `-t 9`.

| Run | PP tok/s | TG tok/s | TTFT | Guard peak |
| --- | ---: | ---: | ---: | ---: |
| 10 threads A1 | 218.83 | 47.66 | 63.14 s | 1,167,453,496 B |
| 9 threads B1 | 226.01 | 47.13 | 61.14 s | 1,165,618,488 B |
| 10 threads A2 | 221.49 | 47.88 | 62.38 s | 1,166,732,528 B |
| 9 threads B2 | 219.44 | 48.04 | 62.97 s | 1,167,224,168 B |

Two-run medians: 10 threads = 220.16 PP / 47.77 TG / 62.76 s TTFT; 9 threads = 222.73 PP / 47.59 TG / 62.05 s. The 0.4% decode difference, 1.2% prefill gain and 1.1% TTFT change are within run spread; no meaningful win. Keep 10 threads. All four 256-token ID arrays match exactly. Guard peaks stayed below 1.17 GB; swap remained 3.20 GiB used. Raw probes and server logs are saved here.
