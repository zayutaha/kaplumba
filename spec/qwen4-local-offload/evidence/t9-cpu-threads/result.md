# T9: 10 versus 14 CPU threads (2026-12-05)

A/B/A/B used the same reconstructed 13,815-token archive prompt (the previous prompt source was unavailable; Qwen4's tokenizer confirms 13,815 tokens), 256 greedy output tokens, MTP2, eight GPU-resident MoE layers (`--n-cpu-moe 32`), BF16 KV, 16K context, batch/ubatch 2048/1024, cache off, mmap/lazy, no repack, and the 12 GB process guard. A uses `-t 10 -tb 10`; B uses `-t 14 -tb 14`.

| Run | PP tok/s | TG tok/s | TTFT | Draft accepted/proposed | Guard peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 threads A1 | 225.11 | 47.75 | 61.38 s | 165/178 | 1,165,651,256 B |
| 14 threads B1 | 235.01 | 24.79 | 58.80 s | 165/178 | 1,164,635,376 B |
| 10 threads A2 | 218.15 | 48.67 | 63.34 s | 165/178 | 1,165,946,096 B |
| 14 threads B2 | 222.94 | 23.55 | 61.98 s | 165/178 | 1,168,321,800 B |

Two-run medians: 10 threads = 221.63 PP / 48.21 TG / 62.36 s TTFT; 14 threads = 228.97 PP / 24.17 TG / 60.39 s. Fourteen threads raised PP 3.3% and lowered TTFT 3.2%, but cut decode speed 49.9%; reject it and keep 10 threads for the combined speed target. All four 256-token ID arrays matched exactly, including the prior eight-GPU-layer archive baseline. The matched prompt/outputs are intentionally repetitive and exercise a warm expert set, so TG is not representative of semantic chat; semantic thread follow-up is T10. Guard peaks stayed well below 12 GB. System swap was 3.20 GiB used at the first-run and final-run snapshots, unchanged. Raw prompt, probes and server logs are saved here.
