# MTP2 with one GPU-resident MoE layer (2026-12-05)

Four alternating runs used the same 56-token prompt, 256 greedy output tokens, MTP2 (`draft-mtp`, max 2), no cache, BF16 KV, 2K context, and the 12 GB guard. A keeps all MoE layers on CPU; B uses `--n-cpu-moe 39` (one GPU-resident MoE layer).

| Placement | PP median (range) | TG median (range) | TTFT median (range) | Guard peak |
| --- | --- | --- | --- | --- |
| A, all CPU | 4.57 (4.51–4.62) pp/s | 14.62 (14.44–14.79) tg/s | 12.27 (12.12–12.42) s | 669 MB |
| B, one GPU layer | 4.27 (3.89–4.65) pp/s | 14.88 (14.78–14.99) tg/s | 13.24 (12.06–14.42) s | 598 MB |

Every 256-token output matched across all four runs. The 1.8% TG difference is inside run variation; prompt speed fell 6.6% and median TTFT rose 7.9%. Reject this combined placement and keep MTP2 all-CPU as the reference.
