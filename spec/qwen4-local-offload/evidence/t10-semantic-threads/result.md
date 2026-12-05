# T10: 8 versus 10 decode threads on semantic prompt (2026-12-05)

A/B/A/B used the same fixed 56-token seasons prompt, 256 greedy output tokens, MTP2, eight GPU-resident MoE layers (`--n-cpu-moe 32`), BF16 KV, 2K context, batch/ubatch 2048/1024, cache off, mmap/lazy, no repack, and the 12 GB process guard. A uses `-t 10 -tb 10`; B uses `-t 8 -tb 10`, isolating generation threads.

| Run | PP tok/s | TG tok/s | TTFT | Draft accepted/proposed | Guard peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 threads A1 | 5.70 | 15.87 | 9.84 s | 146/216 | 589,588,712 B |
| 8 threads B1 | 4.47 | 14.74 | 12.54 s | 146/216 | 589,883,696 B |
| 10 threads A2 | 4.70 | 16.18 | 11.91 s | 146/216 | 585,296,152 B |
| 8 threads B2 | 5.60 | 15.60 | 10.01 s | 146/216 | 589,261,104 B |

Two-run medians: 10 threads = 5.20 PP / 16.03 TG / 10.88 s TTFT; 8 threads = 5.03 PP / 15.17 TG / 11.28 s. Eight threads lost about 5.3% decode, 3.2% prefill and 3.7% TTFT; keep 10. All four output arrays match each other, the prior MTP2 run, and the no-draft greedy control exactly. Guard peaks remained below 0.60 GB. Swap stayed at 3.20 GiB used. Raw probes and logs are saved here.
