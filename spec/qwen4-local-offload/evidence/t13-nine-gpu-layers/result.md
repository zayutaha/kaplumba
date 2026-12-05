# T6z: MTP2 eight vs nine GPU-resident MoE layers

Same 13,815-token archive prompt, MTP2 (`n_max=2`), cache off, BF16 KV, batch/ubatch 2048/1024, 16K context, 10 generation threads and 256 greedy output tokens. Alternating order: eight, nine, eight, nine (`--n-cpu-moe 32` vs `31`). Raw streamed-completion probes are included.

| Run | GPU MoE layers | PP (tok/s) | TG (tok/s) | TTFT (s) | MTP accepted | Guard sampled peak (bytes) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 225.56 | 46.29 | 61.260 | 165 | not captured (first server was interrupted with the terminal signal) |
| 2 | 9 | 210.64 | 49.03 | 65.598 | 165 | 1,156,033,800 |
| 3 | 8 | 219.76 | 45.64 | 62.876 | 165 | 1,149,119,752 |
| 4 | 9 | 212.89 | 48.16 | 64.904 | 165 | 1,136,340,184 |

All four 256-token arrays matched exactly, including across layer placements. Paired medians: eight layers 222.66 PP / 45.96 TG / 62.07 s TTFT; nine layers 211.77 PP / 48.60 TG / 65.25 s. Nine layers gained 5.7% TG while losing 4.9% PP and worsening TTFT 5.1%; keep eight layers for the balanced profile. The live guard used the 12,000,000,000-byte ceiling throughout; the sampled peaks above are guard samples and are not presented as a complete system memory-footprint measurement.
