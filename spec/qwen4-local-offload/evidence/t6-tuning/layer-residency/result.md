# Partial GPU expert-layer screen (2026-12-05)

Four alternating A/B runs per placement set used the same local UD-Q4_K_XL checkpoint, 56-token semantic prompt, 256 greedy output tokens, 2K context, BF16 KV, mmap/lazy loading, no repacking, no expert cache and the 12,000,000,000-byte guarded-command limit. A is all MoE experts on CPU. `--n-cpu-moe N` keeps the first N MoE layers on CPU and the remaining layers on GPU.

| GPU-resident expert layers | A CPU baseline median (range) | Candidate median (range) | Change |
| --- | --- | --- | --- |
| 1 (`n-cpu-moe=39`) | 4.56 pp/s, 11.54 tg/s, 12.33 s TTFT | 4.45 pp/s (4.41–4.49), 12.92 tg/s (12.73–13.10), 12.59 s TTFT (12.48–12.70) | −2.3% pp/s, +11.9% tg/s, +2.1% TTFT |
| 2 (`n-cpu-moe=38`) | 4.83 pp/s, 11.68 tg/s, 11.60 s TTFT | 4.46 pp/s (4.43–4.49), 13.57 tg/s (13.50–13.64), 12.56 s TTFT (12.48–12.64) | −7.7% pp/s, +16.1% tg/s, +8.3% TTFT |

All eight 256-token arrays were greedy-identical within their A/B set. The 1-layer set's sampled physical-footprint peaks were 488.9–493.1 MB. The two-layer set stayed active under the same 12 GB guard without a limit event, but its supervisor was interrupted before it printed a sampled peak, so no precise peak is claimed.

This is a decode-focused tradeoff, not a balanced speed win: even the faster placement remains far below the 90 tg/s and 800 pp/s goals. Retain the one-layer profile only as a candidate for generation-heavy use pending a combined MTP2 check; keep all-CPU as the balanced reference for now.

Run logs and raw probe JSON files (`a1/a2` all-CPU, `b1/b2` two GPU layers, `a3/a4` all-CPU, `c1/c2` one GPU layer) are stored beside this file.
